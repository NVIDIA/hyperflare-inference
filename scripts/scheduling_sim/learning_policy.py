# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Observed-cost graph selection with explicit foreground exploration accounting."""

from dataclasses import dataclass, replace
from math import exp, isfinite, sqrt
from random import Random
from statistics import median

from .model import Action, Graph, Lane, Value, View, expected_output
from .scheduler import candidates
from .timing import GraphSpec, TimingEstimate, TimingObservation
from .utility import UtilityConfig, UtilityScheduler


POLICIES = ("known", "ttl", "jitter", "ema", "greedy", "epsilon", "softmax",
            "optimism", "thompson", "predictive", "targeted", "retained-refresh")
EXPLORATORY = frozenset(("epsilon", "softmax", "optimism", "thompson", "predictive", "targeted",
                         "retained-refresh"))
HARM_CAP_MS = 1.0
MAX_COLD_SEED_MISSES = 2
_UNSET = object()


@dataclass(frozen=True)
class PolicyConfig:
    policy: str = "thompson"
    funded: bool = True
    epsilon: float = 0.05
    temperature: float = 0.1
    quantile: float = 0.05
    alpha: float = 0.02
    credit_cap_ms: float = 5.0
    refresh_every: int = 16
    block_size: int = 8
    estimator: str = "cumulative"
    anneal: bool = False
    ttl_ms: float = 30_000.0
    probe_loss_ms: float = 5.0
    probe_extra_ms: float = 0.0
    refresh_busy_ms: float = 5_000.0
    audit_every: int = 0
    probe_harm_ms: float | None = None
    harm_alpha: float | None = None
    initial_discovery: str = "productive"
    mean_estimator: str = "arithmetic"
    partial_blocks: bool = False
    retain_idle_credit: bool = _UNSET

    def __post_init__(self):
        if self.retain_idle_credit is _UNSET:
            object.__setattr__(self, "retain_idle_credit", self.policy == "retained-refresh")
        if self.policy not in POLICIES or self.estimator not in ("cumulative", "regime", "log-regime"):
            raise ValueError("unknown learning policy or estimator")
        if not isfinite(self.epsilon) or not 0 <= self.epsilon <= 1:
            raise ValueError("epsilon must be in [0, 1]")
        if not isfinite(self.quantile) or not 0 < self.quantile < 1:
            raise ValueError("optimistic quantile must be in (0, 1)")
        if not isfinite(self.alpha) or not 0 <= self.alpha < 1:
            raise ValueError("exploration fraction must be in [0, 1)")
        if any(not isfinite(x) or x <= 0 for x in (self.temperature, self.credit_cap_ms, self.ttl_ms)):
            raise ValueError("temperature, credit cap, and timing lifetime must be positive")
        if not isinstance(self.block_size, int) or self.block_size < 1:
            raise ValueError("timing blocks must contain a positive integer number of samples")
        if not isinstance(self.refresh_every, int) or self.refresh_every < 0:
            raise ValueError("refresh period must be a nonnegative integer")
        if any(not isfinite(x) or x < 0 for x in (
                self.probe_loss_ms, self.probe_extra_ms, self.refresh_busy_ms)):
            raise ValueError("probe limits and occupied refresh period must be finite and nonnegative")
        if type(self.audit_every) is not int or self.audit_every < 0 or self.audit_every == 1:
            raise ValueError("audit period must be zero or an integer of at least two")
        if self.probe_harm_ms is not None and (isinstance(self.probe_harm_ms, bool)
                or not isfinite(self.probe_harm_ms) or self.probe_harm_ms < 0):
            raise ValueError("peer service-delay limit must be finite and nonnegative")
        if self.harm_alpha is not None and (isinstance(self.harm_alpha, bool)
                or not isfinite(self.harm_alpha) or not 0 <= self.harm_alpha < 1):
            raise ValueError("peer service-delay fraction must be in [0, 1)")
        if self.harm_alpha is not None and self.probe_harm_ms is not None:
            raise ValueError("hard and funded peer service-delay controls are mutually exclusive")
        if self.initial_discovery not in ("productive", "native", "interpolated"):
            raise ValueError("initial discovery must be productive, native, or interpolated")
        if self.mean_estimator not in ("arithmetic", "ema"):
            raise ValueError("operational mean must be arithmetic or ema")
        if type(self.partial_blocks) is not bool:
            raise ValueError("partial timing blocks must be a boolean")
        if type(self.retain_idle_credit) is not bool:
            raise ValueError("retain_idle_credit must be a boolean")
        if self.policy == "retained-refresh" and (not self.funded or self.estimator != "cumulative"):
            raise ValueError("retained-refresh requires funding and the cumulative timing estimator")
        if self.policy == "retained-refresh" and (self.probe_harm_ms is not None or self.harm_alpha is not None):
            raise ValueError("retained-refresh does not use peer service-delay controls")


@dataclass(frozen=True)
class Decision:
    action: Action
    category: str
    reason: str
    estimate_ms: float | None
    score: float
    metadata: dict


class LearningScheduler:
    def __init__(self, value: Value, utility_config: UtilityConfig, catalog: tuple[GraphSpec, ...],
                 config: PolicyConfig, seed: int = 0):
        if not catalog or len({g.name for g in catalog}) != len(catalog):
            raise ValueError("learning requires a nonempty catalog of unique physical graph names")
        self.value = value
        self.config = config
        self.catalog = tuple(sorted(catalog, key=lambda g: g.name))
        self._graph_specs = {g.name: g for g in self.catalog}
        self._has_context_variants = any(g.context_variant_thresholds for g in self.catalog)
        self._cold_seed_backoff = False
        self._cold_seed_misses = 0
        self._planned_cold_seed = False
        self._inflight_cold_seed = False
        self.utility = UtilityScheduler(value, utility_config)
        self.estimates: dict[str, TimingEstimate] = {}
        self._ema: dict[str, float] = {}
        self._observed_at: dict[str, float] = {}
        self._expires: dict[str, float] = {}
        self._attempted: dict[str, float] = {}
        self._variant_estimates: dict[tuple[str, int], TimingEstimate] = {}
        self._variant_ema: dict[tuple[str, int], float] = {}
        self._variant_observed_at: dict[tuple[str, int], float] = {}
        self._variant_expires: dict[tuple[str, int], float] = {}
        self._variant_attempted: dict[tuple[str, int], float] = {}
        self._variant_observed_busy: dict[tuple[str, int], float] = {}
        self._variant_attempted_busy: dict[tuple[str, int], float] = {}
        self._variant_failed_confirmations: set[tuple[str, int]] = set()
        self._variant_references: dict[tuple[str, int], float] = {}
        self._min_measured_variant_threshold: int | None = None
        self._occupied_ms = 0.0
        self._observed_busy: dict[str, float] = {}
        self._attempted_busy: dict[str, float] = {}
        self._failed_confirmations: set[str] = set()
        self._contended_opportunities = 0
        self._references: dict[str, float] = {}
        self._rng = Random(f"{seed}:learning-policy")
        self._expiry_rng = Random(f"{seed}:timing-expiry")
        self._planned: Decision | None = None
        self._planned_reference: tuple[Action, int] | None = None
        self._plan_signature = None
        self._inflight: tuple[object, Decision] | None = None
        self._inflight_reference: tuple[Action, int] | None = None
        self._operation_ids: set[object] = set()
        self._now_ms = float("-inf")
        self.credit_ms = 0.0
        self.opportunities = 0
        self.probe_count = self.bootstrap_count = 0
        self.ordinary_ms = self.probe_ms = self.bootstrap_ms = 0.0
        self.ordinary_elapsed_ms = 0.0
        self.invalid_observations = 0
        self.harm_credit_ms = {"prefill": 0.0, "decode": 0.0}
        self.harm_ordinary_ms = {"prefill": 0.0, "decode": 0.0}
        self.harm_charged_ms = {"prefill": 0.0, "decode": 0.0}

    def set_reference_means(
        self,
        mapping: dict[str, float],
        *,
        variant_mapping: dict[tuple[str, int], float] | None = None,
    ):
        if self.config.policy != "known":
            raise ValueError("only the known-mean reference accepts hidden conditional means")
        if self._planned is not None or self._inflight is not None:
            raise ValueError("reference means cannot change during a decision or execution")
        if set(mapping) != {g.name for g in self.catalog} or any(
                not isfinite(x) or x <= 0 for x in mapping.values()):
            raise ValueError("reference costs must cover the catalog with positive finite means")
        self._references = dict(mapping)
        if variant_mapping is not None:
            expected = {
                (g.name, regime)
                for g in self.catalog
                for regime in range(1, len(g.context_variant_thresholds) + 1)
            }
            if set(variant_mapping) != expected or any(
                    not isfinite(x) or x <= 0 for x in variant_mapping.values()):
                raise ValueError("reference variant costs must cover declared regimes with positive finite means")
            self._variant_references = dict(variant_mapping)
        else:
            self._variant_references.clear()

    def _action_start_position(self, action: Action, consumed: dict[str, int]) -> int:
        if (self._has_context_variants
                and len(action.lanes) == 1
                and action.lanes[0].prefill > 0
                and action.graph.decode_capacity == 0
                and action.graph.prefill_batch_capacity == 1):
            return consumed.get(action.lanes[0].name, 0)
        return 0

    def _action_regime(self, action: Action, consumed: dict[str, int]) -> int:
        if not self._has_context_variants:
            return 0
        if (len(action.lanes) == 1
                and action.lanes[0].prefill > 0
                and action.graph.decode_capacity == 0
                and action.graph.prefill_batch_capacity == 1):
            pos = consumed.get(action.lanes[0].name, 0)
            return self._graph_specs[action.graph.name].variant_regime(pos)
        return 0

    def _variant_cost(
        self,
        name: str,
        regime: int,
        now_ms: float,
        means: dict[str, float | None],
        *,
        variant_costs: dict[tuple[str, int], float | None] | None = None,
    ) -> float | None:
        if regime == 0:
            return means[name]
        if variant_costs is not None and (name, regime) in variant_costs:
            return variant_costs[(name, regime)]
        if self.config.policy == "known":
            return self._variant_references.get((name, regime), means[name])
        if self.config.policy in ("ttl", "jitter"):
            if (name, regime) in self._variant_ema and now_ms < self._variant_expires.get((name, regime), float("-inf")):
                return self._variant_ema[(name, regime)]
            return None
        if self.config.policy in ("ema", "retained-refresh"):
            for r in range(regime, 0, -1):
                if (name, r) in self._variant_ema:
                    return self._variant_ema[(name, r)]
            return means[name]
        for r in range(regime, 0, -1):
            estimate = self._variant_estimates.get((name, r))
            if estimate is not None and estimate.mean_ms is not None:
                return estimate.mean_ms
        return means[name]

    def _is_regime_fresh(self, name: str, regime: int, now_ms: float) -> bool:
        if regime == 0:
            return name in self._observed_at and now_ms < self._observed_at[name] + self.config.ttl_ms
        return (
            (name, regime) in self._variant_observed_at
            and now_ms < self._variant_observed_at[(name, regime)] + self.config.ttl_ms
        )

    def _regime_refresh_order(self, name: str, regime: int) -> float:
        if regime == 0:
            return max(
                self._observed_at.get(name, float("-inf")),
                self._attempted.get(name, float("-inf")),
            )
        return max(
            self._variant_observed_at.get((name, regime), float("-inf")),
            self._variant_attempted.get((name, regime), float("-inf")),
        )

    def _graph_with_variants(
        self,
        spec: GraphSpec,
        duration: float | None,
        now_ms: float,
        means: dict[str, float | None],
        *,
        variant_costs: dict[tuple[str, int], float | None] | None = None,
    ) -> Graph:
        variants = ()
        if spec.context_variant_thresholds:
            pairs = []
            for regime, threshold in enumerate(spec.context_variant_thresholds, start=1):
                cost = self._variant_cost(
                    spec.name, regime, now_ms, means, variant_costs=variant_costs
                )
                if cost is not None:
                    pairs.append((threshold, cost))
            variants = tuple(pairs)
        return Graph(spec.name, duration if duration is not None else 1.0,
                     spec.prefill_capacity, spec.decode_capacity, spec.width,
                     spec.prefill_batch_capacity, spec.packed_token_capacity,
                     context_variants=variants)

    def _means(self, now_ms: float) -> dict[str, float | None]:
        if self.config.policy == "known":
            if not self._references:
                raise ValueError("known-mean policy requires conditional reference means")
            return dict(self._references)
        if self.config.policy in ("ttl", "jitter", "ema", "retained-refresh"):
            return {g.name: self._ema.get(g.name) if self.config.policy in ("ema", "retained-refresh")
                    or now_ms < self._expires.get(g.name, float("-inf")) else None
                    for g in self.catalog}
        return {g.name: self.estimates[g.name].mean_ms if g.name in self.estimates else None
                for g in self.catalog}

    def _graph(self, spec: GraphSpec, duration: float | None) -> Graph:
        # Unknown descriptors carry geometry only; their placeholder never enters a rate.
        return Graph(spec.name, duration if duration is not None else 1.0,
                     spec.prefill_capacity, spec.decode_capacity, spec.width,
                     spec.prefill_batch_capacity, spec.packed_token_capacity)

    def _unknown_lane_value(self, lane: Lane) -> float:
        value = self.utility.lane_value(lane)
        if lane.expected_output > 0 and lane.name in self.utility.ages:
            age, reference, weight = self.utility.ages[lane.name]
            value += exp(-self.utility.log_scale) * self.utility.config.age_price * weight * reference * age
        return value

    def _actions(self, views: list[View], costs: dict[str, float | None],
                 *, filter_unknown_padding: bool = True, now_ms: float | None = None,
                 variant_costs: dict[tuple[str, int], float | None] | None = None) -> list[Action]:
        if not self._has_context_variants or now_ms is None:
            graphs = tuple(self._graph(g, costs[g.name]) for g in self.catalog)
            actions = candidates(views, graphs, self.value, lane_value=lambda lane, graph:
                                 self._unknown_lane_value(lane) if costs[graph.name] is None
                                 else self.utility.action_lane_value(lane, graph))
            def action_is_unknown(action: Action) -> bool:
                return costs[action.graph.name] is None
        else:
            consumed = {v.name: v.consumed_prefill for v in views}
            graphs = tuple(
                self._graph_with_variants(
                    g, costs[g.name], now_ms, costs, variant_costs=variant_costs
                )
                for g in self.catalog
            )
            raw_actions = candidates(views, graphs, self.value, lane_value=lambda lane, graph:
                                     self._unknown_lane_value(lane) if costs[graph.name] is None
                                     else self.utility.action_lane_value(lane, graph))
            actions = []
            unknown_flags: list[bool] = []
            for action in raw_actions:
                regime = self._action_regime(action, consumed)
                if regime:
                    cost = self._variant_cost(
                        action.graph.name, regime, now_ms, costs, variant_costs=variant_costs
                    )
                    action = replace(action, graph=replace(action.graph, duration_ms=cost if cost is not None else 1.0))
                    unknown_flags.append(cost is None)
                else:
                    unknown_flags.append(costs[action.graph.name] is None)
                actions.append(action)
            if not filter_unknown_padding:
                return actions
            result = []
            for action, is_unknown in zip(actions, unknown_flags):
                graph = action.graph
                if is_unknown and graph.prefill_capacity and graph.prefill_batch_capacity == 1:
                    prompt = next((lane for lane in action.lanes if lane.prefill), None)
                    remaining = next((v.remaining_prefill for v in views if prompt and v.name == prompt.name), 0)
                    if any(g.prefill_capacity and g.prefill_batch_capacity == 1
                           and g.prefill_capacity < graph.prefill_capacity
                           and g.decode_capacity == graph.decode_capacity and g.width == graph.width
                           and (prompt is None or min(remaining, g.prefill_capacity) == prompt.prefill)
                           for g in self.catalog):
                        continue
                result.append(action)
            return result
        if not filter_unknown_padding:
            return actions
        result = []
        for action in actions:
            graph = action.graph
            if action_is_unknown(action) and graph.prefill_capacity and graph.prefill_batch_capacity == 1:
                prompt = next((lane for lane in action.lanes if lane.prefill), None)
                remaining = next((v.remaining_prefill for v in views if prompt and v.name == prompt.name), 0)
                if any(g.prefill_capacity and g.prefill_batch_capacity == 1
                       and g.prefill_capacity < graph.prefill_capacity
                       and g.decode_capacity == graph.decode_capacity and g.width == graph.width
                       and (prompt is None or min(remaining, g.prefill_capacity) == prompt.prefill)
                       for g in self.catalog):
                    continue
            result.append(action)
        return result

    def _natural_fit_prefill_capacity(self, remaining: int) -> int | None:
        best = None
        for graph in self.catalog:
            if graph.prefill_capacity and not graph.decode_capacity and graph.prefill_batch_capacity == 1:
                work = min(remaining, graph.prefill_capacity)
                if work and (best is None or work > best[0] or (work == best[0] and graph.prefill_capacity < best[1])):
                    best = (work, graph.prefill_capacity)
        return best[1] if best is not None else None

    @staticmethod
    def _is_pure_prefill(graph) -> bool:
        return bool(graph.prefill_capacity and not graph.decode_capacity)

    @staticmethod
    def _prefill_token_capacity(graph) -> int:
        return graph.packed_token_capacity if graph.prefill_batch_capacity >= 2 else graph.prefill_capacity

    def _interpolated_prefill_duration(self, target: GraphSpec, means: dict[str, float | None]) -> float | None:
        if not self._is_pure_prefill(target):
            return None
        target_cap = self._prefill_token_capacity(target)
        target_packed = target.prefill_batch_capacity >= 2
        exact = lo = lo_prev = hi = decode_floor = None

        def better(same: bool, duration: float, cur_same: bool, cur_duration: float) -> bool:
            return (same and not cur_same) or (same == cur_same and duration < cur_duration)

        for graph in self.catalog:
            duration = means[graph.name]
            if duration is None or duration <= 0:
                continue
            if graph.decode_capacity and not graph.prefill_capacity:
                decode_floor = duration if decode_floor is None else min(decode_floor, duration)
                continue
            if not self._is_pure_prefill(graph):
                continue
            cap = self._prefill_token_capacity(graph)
            same_class = (graph.prefill_batch_capacity >= 2) == target_packed
            if cap == target_cap:
                if exact is None or better(same_class, duration, exact[0], exact[1]):
                    exact = (same_class, duration)
            elif cap > target_cap:
                if (hi is None or cap < hi[0]
                        or (cap == hi[0] and better(same_class, duration, hi[1], hi[2]))):
                    hi = (cap, same_class, duration)
            elif lo is None or cap > lo[0]:
                if lo is not None:
                    lo_prev = lo
                lo = (cap, same_class, duration)
            elif cap == lo[0]:
                if better(same_class, duration, lo[1], lo[2]):
                    lo = (cap, same_class, duration)
            elif (lo_prev is None or cap > lo_prev[0]
                    or (cap == lo_prev[0] and better(same_class, duration, lo_prev[1], lo_prev[2]))):
                lo_prev = (cap, same_class, duration)
        if exact is not None:
            return exact[1]
        if hi is not None:
            c_hi, _, t_hi = hi
            if lo is not None:
                c_lo, _, t_lo = lo
            elif decode_floor is not None:
                c_lo, t_lo = 0, min(decode_floor, t_hi)
            else:
                return None
            if t_hi <= t_lo:
                return t_hi
            return t_lo + (t_hi - t_lo) * (target_cap - c_lo) / (c_hi - c_lo)
        if lo is None:
            return None
        c_lo, _, t_lo = lo
        if lo_prev is not None and t_lo > lo_prev[2]:
            c_0, t_0 = lo_prev[0], lo_prev[2]
        elif decode_floor is not None and t_lo > decode_floor:
            c_0, t_0 = 0, decode_floor
        else:
            return None
        return t_lo + (t_lo - t_0) * (target_cap - c_lo) / (c_lo - c_0)

    def _rank_key(self, action: Action, clocks: dict[str, float]):
        return (-self.utility.score(action), action.graph.duration_ms,
                min(clocks[lane.name] for lane in action.lanes),
                (action.graph.packed_token_capacity or action.graph.prefill_capacity)
                + action.graph.decode_capacity * action.graph.width,
                action.graph.name, tuple(lane.name for lane in action.lanes))

    def _bootstrap_key(self, action: Action, clocks: dict[str, float]):
        return (-sum(self._unknown_lane_value(lane) for lane in action.lanes),
                min(clocks[lane.name] for lane in action.lanes),
                (action.graph.packed_token_capacity or action.graph.prefill_capacity)
                + action.graph.decode_capacity * action.graph.width,
                action.graph.name, tuple(lane.name for lane in action.lanes))

    def _arm_labels(self, arms: set[tuple[str, int]]) -> dict[tuple[str, int], str]:
        counts: dict[str, int] = {}
        for name, _ in arms:
            counts[name] = counts.get(name, 0) + 1
        labels: dict[tuple[str, int], str] = {}
        for arm in sorted(arms):
            name, regime = arm
            if regime == 0 or counts[name] == 1:
                labels[arm] = name
            else:
                threshold = self._graph_specs[name].context_variant_thresholds[regime - 1]
                candidate = f"{name}-split-ctx{threshold}"
                if candidate in self._graph_specs:
                    candidate = f"{name}@ctx{threshold}"
                labels[arm] = candidate
        return labels

    def _incumbent_prior_location(self, means: dict[str, float | None], incumbent: Action | None) -> float:
        if incumbent is None:
            return 1.0
        base_mean = means[incumbent.graph.name]
        return base_mean if base_mean is not None else incumbent.graph.duration_ms

    def _ensure_estimates(self, names: set[str], means: dict[str, float | None],
                          incumbent: Action | None):
        incumbent_location = self._incumbent_prior_location(means, incumbent)
        for graph in self.catalog:
            if graph.name not in names or graph.name in self.estimates:
                continue
            family = [means[g.name] for g in self.catalog if g.family == graph.family
                      and means[g.name] is not None]
            location = median(family) if family else incumbent_location
            self.estimates[graph.name] = TimingEstimate(
                prior_location_ms=location, block_size=self.config.block_size, mode=self.config.estimator,
                mean_estimator=self.config.mean_estimator, partial_blocks=self.config.partial_blocks)

    def _ensure_variant_estimate(
        self,
        name: str,
        regime: int,
        means: dict[str, float | None],
        incumbent: Action | None,
        now_ms: float,
    ) -> TimingEstimate:
        key = (name, regime)
        if key in self._variant_estimates:
            return self._variant_estimates[key]
        location: float | None = None
        if self.config.policy != "known":
            for r in range(regime - 1, 0, -1):
                cost = self._variant_cost(name, r, now_ms, means)
                if cost is not None:
                    location = cost
                    break
        if location is None:
            location = means[name]
        if location is None:
            spec = self._graph_specs[name]
            family = [means[g.name] for g in self.catalog if g.family == spec.family
                      and means[g.name] is not None]
            location = median(family) if family else self._incumbent_prior_location(means, incumbent)
        estimate = TimingEstimate(
            prior_location_ms=location, block_size=self.config.block_size, mode=self.config.estimator,
            mean_estimator=self.config.mean_estimator, partial_blocks=self.config.partial_blocks)
        self._variant_estimates[key] = estimate
        return estimate

    def choose(self, views: list[View], now_ms: float) -> Decision:
        signature = (tuple(views), now_ms)
        if self._planned is not None:
            if signature != self._plan_signature:
                raise ValueError("an uncommitted decision must be committed before replanning")
            return self._planned
        if self._inflight is not None:
            raise ValueError("completion feedback is required before another decision")
        if not isfinite(now_ms) or now_ms < self._now_ms:
            raise ValueError("learning scheduler clock must be finite and monotonic")
        means = self._means(now_ms)
        consumed = {v.name: v.consumed_prefill for v in views} if self._has_context_variants else {}
        def action_cost(action: Action) -> float | None:
            if not self._has_context_variants:
                return means[action.graph.name]
            regime = self._action_regime(action, consumed)
            return self._variant_cost(action.graph.name, regime, now_ms, means)
        def action_has_observed(action: Action) -> bool:
            if not self._has_context_variants:
                return bool(self.estimates[action.graph.name].count)
            regime = self._action_regime(action, consumed)
            if regime:
                return (action.graph.name, regime) in self._variant_observed_at
            return bool(self.estimates[action.graph.name].count)
        interpolated_discovery = self.config.initial_discovery == "interpolated"
        native_discovery = (self.config.initial_discovery in ("native", "interpolated")
                            or self.config.policy == "retained-refresh")
        graphs = tuple(
            self._graph_with_variants(g, means[g.name], now_ms, means)
            if self._has_context_variants else self._graph(g, means[g.name])
            for g in self.catalog
        )
        known_graph_names = {name for name, mean in means.items() if mean is not None}
        known_variant_costs = (
            {
                g.name: tuple(
                    (threshold, self._variant_cost(g.name, regime, now_ms, means))
                    for regime, threshold in enumerate(g.context_variant_thresholds, start=1)
                )
                for g in self.catalog
                if g.context_variant_thresholds
            }
            if self._has_context_variants
            else None
        )
        self.utility.prepare(views, graphs, now_ms,
                             known_graphs=known_graph_names,
                             known_variant_costs=known_variant_costs,
                             mask_unknown_prices=(self.config.policy in ("ttl", "jitter")
                                                  or native_discovery))
        actions = self._actions(views, means, filter_unknown_padding=self.config.policy in (
            "ttl", "jitter", "retained-refresh"), now_ms=now_ms)
        if not actions:
            raise ValueError("the prepared catalog cannot advance a live request")
        clocks = {v.name: v.last_service_ms for v in views}
        measured = [a for a in actions if action_cost(a) is not None]
        incumbent = min(measured, key=lambda a: self._rank_key(a, clocks)) if measured else None
        self._ensure_estimates({a.graph.name for a in actions}, means, incumbent)
        if self._has_context_variants:
            for action in actions:
                regime = self._action_regime(action, consumed)
                if regime:
                    self._ensure_variant_estimate(action.graph.name, regime, means, incumbent, now_ms)
        category, reason, opportunity = "ordinary", "mean", False
        sampled: dict[str, float] = {}
        targeted = {}
        unknown = [a for a in actions if action_cost(a) is None]
        native_unknown = []
        interpolated: dict[str, float] = {}
        interpolated_actions: list[Action] = []
        self._planned_cold_seed = False
        cold_seed: int | None = None
        cold_seed_family = False
        yield_backed_off_cold_seed = False
        active_age_price = (interpolated_discovery
                            and self.utility.config.age_price > 0.0
                            and bool(self.utility.ages))
        if native_discovery:
            raw_native = [a for a in self._actions(views, means, now_ms=now_ms)
                          if action_cost(a) is None and not action_has_observed(a)]
            if active_age_price:
                nat_fit = {v.name: self._natural_fit_prefill_capacity(v.remaining_prefill)
                           for v in views if v.remaining_prefill}
                has_measured_decode = any(
                    means[g.name] is not None and means[g.name] > 0
                    for g in self.catalog if g.decode_capacity and not g.prefill_capacity
                )
                has_measured_prefill = any(
                    means[g.name] is not None and means[g.name] > 0
                    for g in self.catalog if self._is_pure_prefill(g)
                )
                def has_peer_for_action(action: Action) -> bool:
                    if has_measured_prefill:
                        return True
                    if (self._min_measured_variant_threshold is not None
                            and action.graph.prefill_batch_capacity == 1
                            and len(action.lanes) == 1
                            and action.lanes[0].prefill > 0):
                        pos = consumed.get(action.lanes[0].name, 0)
                        return pos >= self._min_measured_variant_threshold
                    return False
                cold_seed_family = has_measured_decode and not has_measured_prefill
                yield_backed_off_cold_seed = (
                    cold_seed_family
                    and self._cold_seed_backoff
                    and incumbent is not None
                    and incumbent.graph.decode_capacity > 0
                )
                eligible_pure_caps = [
                    self._prefill_token_capacity(a.graph)
                    for a in raw_native if self._is_pure_prefill(a.graph) and not has_peer_for_action(a)
                ]
                cold_seed = (
                    min(eligible_pure_caps)
                    if cold_seed_family and self._cold_seed_misses < MAX_COLD_SEED_MISSES and eligible_pure_caps
                    else None
                )
                has_solo_cold_seed = (
                    cold_seed is not None
                    and any(
                        self._is_pure_prefill(a.graph)
                        and not has_peer_for_action(a)
                        and a.graph.prefill_batch_capacity == 1
                        and a.graph.prefill_capacity == cold_seed
                        for a in raw_native
                    )
                )
                raw_native_base_names = {
                    a.graph.name for a in raw_native
                    if not self._has_context_variants or self._action_regime(a, consumed) == 0
                }
                if not cold_seed_family:
                    for graph in self.catalog:
                        if graph.name in raw_native_base_names and self._is_pure_prefill(graph):
                            estimate = self._interpolated_prefill_duration(graph, means)
                            if estimate is not None:
                                interpolated[graph.name] = estimate
                for action in raw_native:
                    graph = action.graph
                    if self._is_pure_prefill(graph):
                        action_regime = self._action_regime(action, consumed) if self._has_context_variants else 0
                        if action_regime == 0 and graph.name in interpolated:
                            continue
                        action_cold_seed_family = has_measured_decode and not has_peer_for_action(action)
                        if action_cold_seed_family and yield_backed_off_cold_seed:
                            continue
                        if graph.prefill_batch_capacity == 1:
                            target_cap = (cold_seed if action_cold_seed_family and cold_seed is not None
                                          else nat_fit.get(action.lanes[0].name))
                            if graph.prefill_capacity != target_cap:
                                continue
                        elif action_cold_seed_family and cold_seed is not None and (
                            has_solo_cold_seed or graph.packed_token_capacity != cold_seed
                        ):
                            continue
                    native_unknown.append(action)
                if interpolated:
                    interp_graphs = tuple(self._graph(g, interpolated[g.name])
                                          for g in self.catalog if g.name in interpolated)
                    interpolated_actions = [
                        action for action in candidates(views, interp_graphs, self.value,
                                                        lane_value=self.utility.action_lane_value)
                        if (action.graph.prefill_batch_capacity >= 2
                            or (action.graph.prefill_capacity <= (nat_fit.get(action.lanes[0].name) or 0)
                                and (not self._has_context_variants
                                     or self._action_regime(action, consumed) == 0)))
                    ]
            else:
                native_unknown = raw_native
        best_scored = (min(measured + interpolated_actions, key=lambda a: self._rank_key(a, clocks))
                       if (measured or interpolated_actions) else None)
        soft_harm = self.config.policy == "targeted" and self.config.harm_alpha is not None
        phases = {"prefill" if lane.prefill else "decode" for lane in incumbent.lanes} if incumbent else set()
        unfunded_phases = sorted(phase for phase in phases if self.harm_credit_ms[phase] < HARM_CAP_MS)
        explore_arms: set[tuple[str, int]] = set()
        if incumbent is None:
            bootstrap = self._actions(views, means, now_ms=now_ms)
            selected = min(bootstrap, key=lambda a: self._bootstrap_key(a, clocks))
            category, reason = "bootstrap", "no_measured_productive_choice"
            if self.config.policy in ("ttl", "jitter") and action_has_observed(selected):
                category, reason = "probe", "expired_or_unobserved"
        elif self.config.policy in ("ttl", "jitter") and (
                ttl_unknown := ([
                    a for a in unknown
                    if action_has_observed(a)
                    and not (yield_backed_off_cold_seed and self._is_pure_prefill(a.graph))
                ] if native_discovery else unknown)):
            selected = min(ttl_unknown, key=lambda a: self._bootstrap_key(a, clocks))
            category, reason = "probe", "expired_or_unobserved"
        elif native_unknown:
            selected = min(native_unknown, key=lambda a: self._bootstrap_key(a, clocks))
            category, reason = "bootstrap", "initial_unknown_graph"
        elif (best_scored is not None
              and best_scored.graph.name in interpolated
              and (not self._has_context_variants or self._action_regime(best_scored, consumed) == 0)):
            selected = best_scored
            category, reason = "bootstrap", "interpolated_prefill_discovery"
        elif self.config.policy == "retained-refresh":
            selected = incumbent
            incumbent_regime = self._action_regime(incumbent, consumed)
            stale = []
            for action in measured:
                regime = self._action_regime(action, consumed)
                if (action.graph.name, regime) == (incumbent.graph.name, incumbent_regime):
                    continue
                if not self._is_regime_fresh(action.graph.name, regime, now_ms):
                    stale.append((action, regime))
            opportunity = bool(stale) and self.credit_ms >= self.config.credit_cap_ms
            if opportunity:
                selected, _ = min(stale, key=lambda item: (
                    self._regime_refresh_order(item[0].graph.name, item[1]),
                    self._rank_key(item[0], clocks)))
                category, reason = "probe", "stale_refresh"
        else:
            selected = incumbent
            explore_actions = actions
            if active_age_price and (yield_backed_off_cold_seed or cold_seed_family):
                explore_actions = [
                    a for a in actions
                    if not (
                        action_cost(a) is None
                        and self._is_pure_prefill(a.graph)
                        and (
                            yield_backed_off_cold_seed
                            or (cold_seed is not None and self._prefill_token_capacity(a.graph) != cold_seed)
                        )
                    )
                ]
            incumbent_arm = (
                incumbent.graph.name,
                self._action_regime(incumbent, consumed) if self._has_context_variants else 0,
            )
            explore_arms = {
                (a.graph.name, self._action_regime(a, consumed) if self._has_context_variants else 0)
                for a in explore_actions
            }
            alternatives = explore_arms - {incumbent_arm}
            opportunity = bool(alternatives) and self.config.policy in EXPLORATORY and (
                not self.config.funded or self.credit_ms >= self.config.credit_cap_ms) and (
                not soft_harm or not unfunded_phases)
            if opportunity:
                if self.config.policy == "targeted":
                    selected, reason, sampled, targeted = self._nominate_targeted(
                        views, means, explore_actions, incumbent, clocks, now_ms)
                else:
                    selected, reason, sampled = self._nominate(
                        views, means, explore_actions, incumbent, clocks, now_ms)
                selected_arm = (
                    selected.graph.name,
                    self._action_regime(selected, consumed) if self._has_context_variants else 0,
                )
                if selected_arm == incumbent_arm:
                    selected, reason = incumbent, "incumbent"
                else:
                    category = "probe"
        selected_cost = action_cost(selected)
        selected_regime = self._action_regime(selected, consumed)
        selected_label = (
            self._arm_labels(explore_arms).get((selected.graph.name, selected_regime), selected.graph.name)
            if self._has_context_variants and explore_arms else selected.graph.name
        )
        priced = (selected_cost is not None
                  or selected_label in sampled
                  or (selected_regime == 0 and selected.graph.name in interpolated))
        score = (self.utility.score(selected) if priced
                 else sum(self._unknown_lane_value(lane) for lane in selected.lanes))
        metadata = {"now_ms": now_ms, "opportunity": opportunity,
                    "opportunity_index": self.opportunities + int(opportunity),
                    "balance_before_ms": self.credit_ms, "mean_costs_ms": means,
                    "sampled_costs_ms": sampled, "log_scale": self.utility.log_scale,
                    "incumbent_graph": incumbent.graph.name if incumbent else None,
                    "incumbent_score": self.utility.score(incumbent) if incumbent else None,
                    "score_kind": "value_rate" if priced else "unknown_value"}
        if self._has_context_variants:
            metadata["variant_regime"] = selected_regime
            metadata["start_position"] = self._action_start_position(selected, consumed)
        if interpolated:
            metadata["interpolated_costs_ms"] = interpolated
        if self.config.policy == "targeted":
            metadata["targeted"] = {"occupied_ms": self._occupied_ms,
                                    "refresh_busy_ms": self.config.refresh_busy_ms, **targeted}
        if soft_harm:
            metadata["harm_budget"] = {
                "alpha": self.config.harm_alpha, "cap_request_ms": HARM_CAP_MS,
                "balances_before_ms": dict(self.harm_credit_ms),
                "required_phases": sorted(phases), "unfunded_phases": unfunded_phases,
                "reference": ({"graph": incumbent.graph.name,
                               "duration_ms": incumbent.graph.duration_ms,
                               "lanes": [vars(lane) for lane in incumbent.lanes],
                               "live_requests": len(views)} if incumbent else None)}
            self._planned_reference = (incumbent, len(views)) if incumbent else None
        self._planned_cold_seed = bool(
            cold_seed is not None
            and self._is_pure_prefill(selected.graph)
            and self._prefill_token_capacity(selected.graph) == cold_seed
            and (
                category == "bootstrap"
                or (self.config.policy in ("ttl", "jitter") and reason == "expired_or_unobserved")
            )
        )
        self._planned = Decision(selected, category, reason, selected_cost, score, metadata)
        self._plan_signature = signature
        return self._planned

    def _nominate_targeted(self, views, means, actions, incumbent, clocks, now_ms):
        consumed = {v.name: v.consumed_prefill for v in views} if self._has_context_variants else {}
        incumbent_arm = (
            incumbent.graph.name,
            self._action_regime(incumbent, consumed) if self._has_context_variants else 0,
        )
        allowed_arms = {
            (action.graph.name, self._action_regime(action, consumed) if self._has_context_variants else 0)
            for action in actions
        }
        ordered_arms = sorted(allowed_arms)
        arm_labels = self._arm_labels(allowed_arms)
        active_base_names = sorted({name for name, regime in allowed_arms if regime == 0})
        nominal = {
            name: (means[name] if means[name] is not None else self.estimates[name].quantile(0.5))
            for name in active_base_names
        }
        optimistic = {
            name: self.estimates[name].quantile(self.config.quantile)
            for name in active_base_names
        }
        variant_means: dict[tuple[str, int], float | None] | None = None
        variant_nominal: dict[tuple[str, int], float] | None = None
        variant_optimistic: dict[tuple[str, int], float] | None = None
        if self._has_context_variants:
            active_variants = [arm for arm in ordered_arms if arm[1]]
            if active_variants:
                variant_means = {}
                variant_nominal = {}
                variant_optimistic = {}
                for name, regime in active_variants:
                    key = (name, regime)
                    estimate = self._ensure_variant_estimate(name, regime, means, incumbent, now_ms)
                    active_mean = self._variant_cost(name, regime, now_ms, means)
                    variant_means[key] = active_mean
                    variant_nominal[key] = active_mean if active_mean is not None else estimate.quantile(0.5)
                    variant_optimistic[key] = estimate.quantile(self.config.quantile)
        soft_harm = self.config.harm_alpha is not None
        guarded = self.config.probe_harm_ms is not None or soft_harm
        cohort_reference = incumbent if guarded else None
        ranked = self._best_by_arm(
            views, dict(means) | optimistic, clocks,
            cohort_reference=cohort_reference, now_ms=now_ms,
            variant_costs=variant_optimistic, allowed_arms=allowed_arms,
        )
        audit_ranked: dict[tuple[str, int], Action] = {}
        audit_fallback: dict[tuple[str, int], Action] = {}
        safe_challengers = set(ranked)
        if guarded:
            def admissible(action):
                return self._probe_service_delay(
                    action, incumbent, len(views), nominal, means,
                    consumed=consumed, variant_nominal=variant_nominal, variant_means=variant_means,
                )["admitted"]

            safe_ranked = self._best_by_arm(
                views, dict(means) | optimistic, clocks,
                admissible=admissible, cohort_reference=incumbent,
                now_ms=now_ms, variant_costs=variant_optimistic, allowed_arms=allowed_arms,
            )
            safe_challengers = set(safe_ranked)
            ranked.update(safe_ranked)
            audit_fallback = self._best_by_arm(
                views, dict(means) | nominal, clocks,
                cohort_reference=incumbent, now_ms=now_ms,
                variant_costs=variant_nominal, allowed_arms=allowed_arms,
            )
            audit_ranked = self._best_by_arm(
                views, dict(means) | nominal, clocks,
                admissible=admissible, cohort_reference=incumbent,
                harm_first=(lambda action: self._probe_service_delay(
                    action, incumbent, len(views), nominal, means,
                    consumed=consumed, variant_nominal=variant_nominal, variant_means=variant_means,
                )["total_request_ms"]) if soft_harm else None,
                now_ms=now_ms, variant_costs=variant_nominal, allowed_arms=allowed_arms,
            )
        incumbent_score = self.utility.score(incumbent)
        gross_rate = sum(self.utility.action_lane_value(lane, incumbent.graph)
                         for lane in incumbent.lanes) / incumbent.graph.duration_ms
        arm_details: dict[tuple[str, int], dict] = {}
        details: dict[str, dict] = {}
        for arm in ordered_arms:
            if arm == incumbent_arm:
                continue
            name, regime = arm
            label = arm_labels[arm]
            candidate = ranked[arm]
            if regime:
                estimate = self._ensure_variant_estimate(name, regime, means, incumbent, now_ms)
                cand_mean = variant_means[arm]
                cand_nominal = variant_nominal[arm]
                cand_optimistic = variant_optimistic[arm]
                age = self._occupied_ms - self._variant_observed_busy.get(arm, 0.0)
                deferred = arm in self._variant_failed_confirmations
                first = estimate.mean_ms is None
            else:
                estimate = self.estimates[name]
                cand_mean = means[name]
                cand_nominal = nominal[name]
                cand_optimistic = optimistic[name]
                age = self._occupied_ms - self._observed_busy.get(name, 0.0)
                deferred = name in self._failed_confirmations
                first = means[name] is None
            mean_action = replace(candidate, graph=replace(candidate.graph, duration_ms=cand_nominal))
            mean_score = self.utility.score(mean_action)
            optimistic_score = self.utility.score(candidate)
            loss = max(0.0, incumbent_score - mean_score) * cand_nominal / gross_rate
            extra = max(0.0, cand_nominal - incumbent.graph.duration_ms)
            pending = bool(getattr(estimate, "pending_change", False))
            plausible = optimistic_score > incumbent_score
            admitted = plausible and (first or (
                loss <= self.config.probe_loss_ms and extra <= self.config.probe_extra_ms))
            if guarded:
                admitted &= arm in safe_challengers
            row = {"mean_estimate_ms": cand_mean, "admission_estimate_ms": cand_nominal,
                   "optimistic_estimate_ms": cand_optimistic, "mean_score": mean_score,
                   "optimistic_score": optimistic_score, "implied_loss_ms": loss,
                   "requests": [lane.name for lane in candidate.lanes],
                   "extra_blocking_ms": extra, "audit_age_ms": age,
                   "audit_due": bool(self.config.refresh_busy_ms and age >= self.config.refresh_busy_ms),
                   "pending_change": pending,
                   "confirmation_deferred": deferred,
                   "pending_count": getattr(estimate, "pending_count", 0),
                   "suspect_direction": getattr(estimate, "suspect_direction", 0),
                   "change_strength": getattr(estimate, "change_strength", 0.0),
                   "first_trial": first, "plausible": plausible, "admitted": admitted}
            if guarded:
                row["service_delay"] = self._probe_service_delay(
                    candidate, incumbent, len(views), nominal, means,
                    consumed=consumed, variant_nominal=variant_nominal, variant_means=variant_means)
                row["audit_service_delay"] = self._probe_service_delay(
                    audit_ranked.get(arm, audit_fallback[arm]), incumbent, len(views), nominal, means,
                    consumed=consumed, variant_nominal=variant_nominal, variant_means=variant_means)
                row["deferred_reason"] = (
                    "peer_service_delay" if (pending or row["audit_due"])
                    and arm not in audit_ranked else None)
            arm_details[arm] = row
            details[label] = row
        pending = [arm for arm, row in arm_details.items() if row["pending_change"]
                   and (not guarded or arm in audit_ranked)]
        due = [arm for arm, row in arm_details.items() if row["audit_due"]
               and (not guarded or arm in audit_ranked)]
        priority = [arm for arm in pending if not arm_details[arm]["confirmation_deferred"]]
        eligible = priority or sorted(set(pending) | set(due))
        contenders = [ranked[arm] for arm, row in arm_details.items() if row["admitted"]]
        selection = {"gross_value_rate": gross_rate, "candidates": details}
        if self.config.audit_every:
            audits = sorted(set(due) | {arm for arm in pending if arm_details[arm]["confirmation_deferred"]})
            pending_set = set(pending)
            contenders = [
                action for action in contenders
                if (action.graph.name, self._action_regime(action, consumed) if self._has_context_variants else 0)
                not in pending_set
            ]
            contended = bool(audits and contenders and not priority)
            audit_turn = contended and (self._contended_opportunities + 1) % self.config.audit_every == 0
            eligible = priority or (audits if audits and (not contenders or audit_turn) else [])
            selection["arbitration"] = {
                "period": self.config.audit_every, "contended": contended,
                "index": self._contended_opportunities + int(contended),
                "queue": ("confirmation" if priority else "audit" if eligible else
                          "challenger" if contenders else "incumbent"),
                "borrowed": bool(not priority and (bool(audits) != bool(contenders))),
                "audits": sorted(arm_labels[arm] for arm in audits),
                "challengers": sorted(
                    arm_labels[(action.graph.name,
                                self._action_regime(action, consumed) if self._has_context_variants else 0)]
                    for action in contenders
                ),
            }
        if eligible:
            def attempted_busy_for(arm: tuple[str, int]) -> float:
                arm_name, arm_regime = arm
                if arm_regime:
                    return self._variant_attempted_busy.get(arm, float("-inf"))
                return self._attempted_busy.get(arm_name, float("-inf"))

            chosen_arm = min(eligible, key=lambda arm: (attempted_busy_for(arm), arm))
            name, sel_regime = chosen_arm
            label = arm_labels[chosen_arm]
            reason = "confirmation" if chosen_arm in pending else "occupied_audit"
            selected = (audit_ranked[chosen_arm] if guarded else
                        self._best_by_arm(
                            views, dict(means) | nominal, clocks,
                            now_ms=now_ms, variant_costs=variant_nominal,
                            allowed_arms={chosen_arm},
                        )[chosen_arm])
            if sel_regime:
                sel_mean = variant_means[chosen_arm]
                sel_nominal = variant_nominal[chosen_arm]
                sel_optimistic = variant_optimistic[chosen_arm]
                sel_first = self._variant_estimates[chosen_arm].mean_ms is None
            else:
                sel_mean = means[name]
                sel_nominal = nominal[name]
                sel_optimistic = optimistic[name]
                sel_first = means[name] is None
            mean_score = self.utility.score(selected)
            optimistic_score = self.utility.score(replace(
                selected, graph=replace(selected.graph, duration_ms=sel_optimistic)))
            loss = max(0.0, incumbent_score - mean_score) * sel_nominal / gross_rate
            extra = max(0.0, sel_nominal - incumbent.graph.duration_ms)
            plausible = optimistic_score > incumbent_score
            details[label].update(mean_estimate_ms=sel_mean, admission_estimate_ms=sel_nominal,
                                  optimistic_estimate_ms=sel_optimistic,
                                  mean_score=mean_score, optimistic_score=optimistic_score,
                                  implied_loss_ms=loss, extra_blocking_ms=extra, plausible=plausible,
                                  admitted=plausible and (sel_first or (
                                      loss <= self.config.probe_loss_ms
                                      and extra <= self.config.probe_extra_ms)),
                                  requests=[lane.name for lane in selected.lanes])
            if guarded:
                details[label]["service_delay"] = self._probe_service_delay(
                    selected, incumbent, len(views), nominal, means,
                    consumed=consumed, variant_nominal=variant_nominal, variant_means=variant_means)
            sampled = {label: sel_nominal} if sel_mean is None else {}
        else:
            if not contenders:
                return incumbent, "incumbent", {}, selection
            selected = min(contenders, key=lambda action: self._rank_key(action, clocks))
            name = selected.graph.name
            sel_regime = self._action_regime(selected, consumed) if self._has_context_variants else 0
            chosen_arm = (name, sel_regime)
            label = arm_labels[chosen_arm]
            sel_first = (
                self._variant_estimates[chosen_arm].mean_ms is None
                if sel_regime else means[name] is None
            )
            reason = "first_trial" if sel_first else "utility_challenger"
            if self._has_context_variants:
                sampled = {
                    arm_labels[arm]: (variant_optimistic[arm] if arm[1] else optimistic[arm[0]])
                    for arm in ordered_arms if arm in ranked
                }
            else:
                sampled = optimistic
        selected_details = {"gross_value_rate": gross_rate, "selected_graph": label, "candidates": details}
        if self.config.audit_every:
            selected_details["arbitration"] = selection["arbitration"]
        return selected, reason, sampled, selected_details

    def _probe_service_delay(self, action, incumbent, live_count, nominal, means, *,
                             elapsed_ms=None, committed=None,
                             consumed=None, variant_nominal=None, variant_means=None):
        """Estimate positive service delay if a check precedes the incumbent."""
        if elapsed_ms is None:
            regime = (self._action_regime(action, consumed)
                      if self._has_context_variants and consumed is not None else 0)
            if regime and variant_nominal is not None and (action.graph.name, regime) in variant_nominal:
                duration = variant_nominal[(action.graph.name, regime)]
                observed_mean = (variant_means.get((action.graph.name, regime))
                                 if variant_means is not None else means[action.graph.name])
            else:
                duration = nominal[action.graph.name]
                observed_mean = means[action.graph.name]
        else:
            duration = elapsed_ms
            observed_mean = None
        lanes = {lane.name: lane for lane in action.lanes}
        actual = {row["request"]: row for row in committed} if committed is not None else None
        delays = {}
        phase_delays = {"prefill": 0.0, "decode": 0.0}
        for lane in incumbent.lanes:
            candidate = lanes.get(lane.name)
            if actual is None:
                supplied = candidate is not None and (
                    candidate.prefill >= lane.prefill if lane.prefill else candidate.expected_output > 0)
            else:
                row = actual.get(lane.name, {})
                supplied = row.get("prefill", 0) >= lane.prefill if lane.prefill else row.get("emitted", 0) > 0
            delays[lane.name] = max(0.0, duration - incumbent.graph.duration_ms) if supplied else duration
            phase_delays["prefill" if lane.prefill else "decode"] += delays[lane.name]
        single = live_count == 1 and self.config.harm_alpha is None
        total = 0.0 if single else sum(delays.values())
        if single:
            phase_delays = dict.fromkeys(phase_delays, 0.0)
        return {"request_delays_ms": delays, "total_request_ms": total,
                "phase_request_ms": phase_delays,
                "maximum_peer_delay_ms": 0.0 if single else max(delays.values(), default=0.0),
                "single_request_exemption": single,
                "duration_basis": ("actual_elapsed" if elapsed_ms is not None else
                                   "observed_mean" if observed_mean is not None else "prior_median"),
                "limit_request_ms": self.config.probe_harm_ms,
                "admitted": self.config.probe_harm_ms is None or single or total <= self.config.probe_harm_ms}

    def _nominate(self, views, means, actions, incumbent, clocks, now_ms):
        index = self.opportunities + 1
        consumed = {v.name: v.consumed_prefill for v in views} if self._has_context_variants else {}
        incumbent_arm = (
            incumbent.graph.name,
            self._action_regime(incumbent, consumed) if self._has_context_variants else 0,
        )
        by_arm: dict[tuple[str, int], tuple[tuple, Action]] = {}
        for action in actions:
            regime = self._action_regime(action, consumed) if self._has_context_variants else 0
            arm = (action.graph.name, regime)
            cost = (self._variant_cost(action.graph.name, regime, now_ms, means)
                    if regime else means[action.graph.name])
            key = self._rank_key(action, clocks) if cost is not None else self._bootstrap_key(action, clocks)
            if arm not in by_arm or key < by_arm[arm][0]:
                by_arm[arm] = (key, action)
        allowed_arms = set(by_arm)
        arm_labels = self._arm_labels(allowed_arms)
        alternatives = sorted(allowed_arms - {incumbent_arm})
        if self.config.refresh_every and index % self.config.refresh_every == 0:
            def attempted_for(arm: tuple[str, int]) -> float:
                arm_name, reg = arm
                if reg:
                    return self._variant_attempted.get(arm, float("-inf"))
                return self._attempted.get(arm_name, float("-inf"))

            chosen_arm = min(alternatives, key=lambda arm: (attempted_for(arm), arm))
            return by_arm[chosen_arm][1], "refresh", {}
        policy = self.config.policy
        if policy == "epsilon":
            if self._rng.random() < self.config.epsilon:
                label_to_arm = {arm_labels[arm]: arm for arm in sorted(by_arm)}
                chosen_label = self._rng.choice(sorted(label_to_arm))
                return by_arm[label_to_arm[chosen_label]][1], "uniform", {}
            return incumbent, "incumbent", {}
        if policy == "softmax":
            # An unobserved arm has a positive prior location, not a measured normalizer.
            active_base_names = {name for name, reg in allowed_arms if reg == 0}
            costs = {name: mean if mean is not None else self.estimates[name].quantile(0.5)
                     for name, mean in means.items() if name in active_base_names}
            variant_costs: dict[tuple[str, int], float] | None = None
            if self._has_context_variants:
                active_variants = sorted(arm for arm in allowed_arms if arm[1])
                if active_variants:
                    variant_costs = {}
                    for name, regime in active_variants:
                        active_cost = self._variant_cost(name, regime, now_ms, means)
                        if active_cost is not None:
                            variant_costs[(name, regime)] = active_cost
                        else:
                            estimate = self._ensure_variant_estimate(name, regime, means, incumbent, now_ms)
                            variant_costs[(name, regime)] = estimate.quantile(0.5)
            table = dict(means) | costs
            ranked = self._best_by_arm(
                views, table, clocks, now_ms=now_ms, variant_costs=variant_costs,
                allowed_arms=allowed_arms,
            )
            ranked_items = [(arm_labels[arm], arm, action) for arm, action in ranked.items()]
            low = min(self.utility.score(a) for _, _, a in ranked_items)
            high = max(self.utility.score(a) for _, _, a in ranked_items)
            if high == low:
                weights = [1.0] * len(ranked_items)
            else:
                factor = sqrt(1 + index / 100) if self.config.anneal else 1.0
                temperature = self.config.temperature / factor
                weights = [exp((self.utility.score(a) - high) / ((high - low) * temperature))
                           for _, _, a in ranked_items]
            label_to_action = {label: action for label, _, action in ranked_items}
            chosen_label = self._rng.choices(list(label_to_action), weights=weights, k=1)[0]
            if self._has_context_variants and variant_costs is not None:
                sampled = {
                    label: (variant_costs[arm] if arm[1] else costs[arm[0]])
                    for label, arm, _ in ranked_items
                }
            else:
                sampled = costs
            return label_to_action[chosen_label], "softmax", sampled

        def draw_from(estimate: TimingEstimate) -> float:
            if policy == "optimism":
                return estimate.quantile(self.config.quantile)
            if policy == "predictive":
                return estimate.sample_predictive(self._rng)
            return estimate.sample_mean(self._rng)

        if not self._has_context_variants:
            draws = {name: draw_from(self.estimates[name]) for name, _ in sorted(by_arm)}
            ranked = self._best_by_arm(
                views, dict(means) | draws, clocks, allowed_arms=allowed_arms,
            )
            selected = min(ranked.values(), key=lambda a: self._rank_key(a, clocks))
            return selected, policy, draws

        base_draws: dict[str, float] = {}
        variant_draws: dict[tuple[str, int], float] = {}
        for name, regime in sorted(allowed_arms):
            if regime == 0:
                base_draws[name] = draw_from(self.estimates[name])
            else:
                estimate = self._ensure_variant_estimate(name, regime, means, incumbent, now_ms)
                variant_draws[(name, regime)] = draw_from(estimate)
        ranked = self._best_by_arm(
            views, dict(means) | base_draws, clocks,
            now_ms=now_ms, variant_costs=variant_draws, allowed_arms=allowed_arms,
        )
        selected = min(ranked.values(), key=lambda a: self._rank_key(a, clocks))
        sampled = {
            arm_labels[arm]: (variant_draws[arm] if arm[1] else base_draws[arm[0]])
            for arm in ranked
        }
        return selected, policy, sampled

    def _cohort_actions(self, views, costs, incumbent, *, now_ms=None, variant_costs=None):
        protected = {lane.name for lane in incumbent.lanes if not lane.prefill}
        prefills = [view for view in views if view.remaining_prefill]
        consumed = ({v.name: v.consumed_prefill for v in views}
                    if self._has_context_variants and now_ms is not None else None)
        for spec in self.catalog:
            graph = (
                self._graph_with_variants(
                    spec, costs[spec.name], now_ms, costs, variant_costs=variant_costs
                )
                if consumed is not None
                else self._graph(spec, costs[spec.name])
            )
            rows = []
            if graph.decode_capacity:
                for view in views:
                    if not view.remaining_prefill:
                        width = min(graph.width, view.output_budget)
                        lane = Lane(view.name, 0, width, expected_output(view.acceptance, width), view.weight)
                        rows.append((view, lane))
                rows.sort(key=lambda row: (-self.utility.action_lane_value(row[1], graph),
                                          row[0].last_service_ms, row[0].name))
            same = [view for view, _ in rows if view.name in protected]
            other = [view for view, _ in rows if view.name not in protected]
            size = min(graph.decode_capacity, len(rows))
            # Every protected decode row reduces delay by the same fixed duration.
            for count in range(max(0, size - len(other)), min(size, len(same)) + 1):
                cohort = [*same[:count], *other[:size - count], *prefills]
                for action in candidates(cohort, (graph,), self.value,
                                         lane_value=self.utility.action_lane_value):
                    if consumed is not None:
                        regime = self._action_regime(action, consumed)
                        if regime:
                            cost = self._variant_cost(
                                action.graph.name, regime, now_ms, costs, variant_costs=variant_costs
                            )
                            action = replace(
                                action,
                                graph=replace(
                                    action.graph,
                                    duration_ms=cost if cost is not None else 1.0,
                                ),
                            )
                    yield action

    def _best_by_arm(self, views, costs, clocks, *, admissible=None,
                     cohort_reference=None, harm_first=None,
                     now_ms=None, variant_costs=None, allowed_arms=None) -> dict[tuple[str, int], Action]:
        ranked: dict[tuple[str, int], Action] = {}
        actions = (self._cohort_actions(views, costs, cohort_reference,
                                        now_ms=now_ms, variant_costs=variant_costs)
                   if cohort_reference is not None
                   else self._actions(views, costs, filter_unknown_padding=False,
                                      now_ms=now_ms, variant_costs=variant_costs))
        consumed = ({v.name: v.consumed_prefill for v in views}
                    if self._has_context_variants and now_ms is not None else None)
        def rank(action):
            key = self._rank_key(action, clocks)
            return (harm_first(action), key) if harm_first is not None else key
        for action in actions:
            reg = self._action_regime(action, consumed) if consumed is not None else 0
            arm = (action.graph.name, reg)
            if allowed_arms is not None and arm not in allowed_arms:
                continue
            if admissible is not None and not admissible(action):
                continue
            if arm not in ranked or rank(action) < rank(ranked[arm]):
                ranked[arm] = action
        return dict(sorted(ranked.items()))

    def _best_by_graph(self, views, costs, clocks, *, admissible=None,
                       cohort_reference=None, harm_first=None,
                       now_ms=None, variant_costs=None, allowed_arms=None):
        ranked = {}
        actions = (self._cohort_actions(views, costs, cohort_reference,
                                        now_ms=now_ms, variant_costs=variant_costs)
                   if cohort_reference is not None
                   else self._actions(views, costs, filter_unknown_padding=False,
                                      now_ms=now_ms, variant_costs=variant_costs))
        consumed = ({v.name: v.consumed_prefill for v in views}
                    if allowed_arms is not None and self._has_context_variants else None)
        def rank(action):
            key = self._rank_key(action, clocks)
            return (harm_first(action), key) if harm_first is not None else key
        for action in actions:
            if allowed_arms is not None:
                reg = self._action_regime(action, consumed) if consumed is not None else 0
                if (action.graph.name, reg) not in allowed_arms:
                    continue
            if admissible is not None and not admissible(action):
                continue
            if action.graph.name not in ranked or rank(action) < rank(ranked[action.graph.name]):
                ranked[action.graph.name] = action
        return dict(sorted(ranked.items()))

    def commit(self, decision: Decision, operation_id):
        if self._inflight is not None or decision is not self._planned:
            raise ValueError("commit must name the scheduler's uncommitted decision")
        if operation_id in self._operation_ids:
            raise ValueError("operation identifiers cannot be reused")
        self._operation_ids.add(operation_id)
        self.opportunities += int(decision.metadata["opportunity"])
        regime = decision.metadata.get("variant_regime", 0)
        if regime:
            self._variant_attempted[(decision.action.graph.name, regime)] = decision.metadata["now_ms"]
        else:
            self._attempted[decision.action.graph.name] = decision.metadata["now_ms"]
        if self.config.policy == "targeted":
            if regime:
                self._variant_attempted_busy[(decision.action.graph.name, regime)] = self._occupied_ms
            else:
                self._attempted_busy[decision.action.graph.name] = self._occupied_ms
            self._contended_opportunities += int(
                decision.metadata["targeted"].get("arbitration", {}).get("contended", False))
        self._inflight = (operation_id, decision)
        self._inflight_reference = self._planned_reference
        self._inflight_cold_seed = self._planned_cold_seed
        self._planned_reference = None
        self._planned_cold_seed = False
        self._planned = None
        self._plan_signature = None

    def _observe(self, observation: TimingObservation):
        spec = self._graph_specs.get(observation.graph_id)
        if not observation.valid:
            self.invalid_observations += 1
            return
        name, total = observation.graph_id, observation.total_ms
        if spec is None:
            raise ValueError("timing observation names an unknown physical graph")
        if self._is_pure_prefill(spec):
            self._cold_seed_backoff = False
            self._cold_seed_misses = 0
        regime = spec.variant_regime(observation.start_position) if self._has_context_variants else 0
        if regime:
            key = (name, regime)
            if key not in self._variant_estimates:
                obs_means = (self._means(observation.end_ms)
                             if self.config.policy != "known"
                             else {g.name: None for g in self.catalog})
                self._ensure_variant_estimate(name, regime, obs_means, None, observation.end_ms)
            self._variant_estimates[key].observe(
                total, gpu_ms=observation.gpu_ms, handoff_ms=observation.handoff_ms
            )
            fresh = observation.end_ms < self._variant_expires.get(key, float("-inf"))
            self._variant_ema[key] = ((7 * self._variant_ema[key] + total) / 8
                                      if key in self._variant_ema and (self.config.policy == "ema" or fresh) else total)
            self._variant_observed_at[key] = observation.end_ms
            lifetime = (self._expiry_rng.uniform(0.8, 1.2) * self.config.ttl_ms
                        if self.config.policy == "jitter" else self.config.ttl_ms)
            self._variant_expires[key] = observation.end_ms + lifetime
            threshold = spec.context_variant_thresholds[regime - 1]
            self._min_measured_variant_threshold = (
                threshold if self._min_measured_variant_threshold is None
                else min(self._min_measured_variant_threshold, threshold)
            )
            return
        if name not in self.estimates:
            self._ensure_estimates({name}, self._means(observation.end_ms)
                                   if self.config.policy != "known" else {g.name: None for g in self.catalog}, None)
        self.estimates[name].observe(total, gpu_ms=observation.gpu_ms, handoff_ms=observation.handoff_ms)
        fresh = observation.end_ms < self._expires.get(name, float("-inf"))
        self._ema[name] = ((7 * self._ema[name] + total) / 8
                           if name in self._ema and (self.config.policy == "ema" or fresh) else total)
        self._observed_at[name] = observation.end_ms
        lifetime = (self._expiry_rng.uniform(0.8, 1.2) * self.config.ttl_ms
                    if self.config.policy == "jitter" else self.config.ttl_ms)
        self._expires[name] = observation.end_ms + lifetime

    def seed_observation(self, observation: TimingObservation):
        if self._planned is not None or self._inflight is not None:
            raise ValueError("historical observations cannot change a planned or executing operation")
        self._observe(observation)
        spec = self._graph_specs.get(observation.graph_id)
        regime = (spec.variant_regime(observation.start_position)
                  if self._has_context_variants and spec is not None else 0)
        if regime:
            self._variant_attempted[(observation.graph_id, regime)] = observation.start_ms
        else:
            self._attempted[observation.graph_id] = observation.start_ms

    def complete(self, operation_id, observation: TimingObservation, committed: list[dict]):
        if self._inflight is None or self._inflight[0] != operation_id:
            raise ValueError("completion must name the executing operation exactly once")
        decision = self._inflight[1]
        if observation.graph_id != decision.action.graph.name:
            raise ValueError("completion timing does not match the submitted physical graph")
        if not isfinite(observation.elapsed_ms) or observation.elapsed_ms <= 0:
            raise ValueError("completed execution must have positive finite elapsed time")
        if observation.start_ms != decision.metadata["now_ms"]:
            raise ValueError("completion interval must begin at dispatch")
        lanes = {lane.name: lane for lane in decision.action.lanes}
        if {row["request"] for row in committed} != set(lanes) or len(committed) != len(lanes):
            raise ValueError("completion must cover exactly the submitted cohort")
        for row in committed:
            lane = lanes[row["request"]]
            output_limit = int(lane.expected_output > 0) if lane.prefill else lane.width
            if not 0 <= row.get("prefill", 0) <= lane.prefill or not 0 <= row.get("emitted", 0) <= output_limit:
                raise ValueError("completion progress exceeds its submitted lane")
        self.utility.observe(observation.elapsed_ms, committed)
        self._observe(observation)
        executed_spec = self._graph_specs.get(observation.graph_id)
        was_cold_seed = self._inflight_cold_seed
        if executed_spec is not None:
            if executed_spec.decode_capacity:
                self._cold_seed_backoff = False
            elif (
                self._is_pure_prefill(executed_spec)
                and not observation.valid
                and was_cold_seed
            ):
                end_means = self._means(observation.end_ms)
                executed_regime = decision.metadata.get("variant_regime", 0)
                if self._has_context_variants:
                    step_measured = self._variant_cost(
                        observation.graph_id, executed_regime, observation.end_ms, end_means
                    )
                    unmeasured = step_measured is None or step_measured <= 0
                else:
                    unmeasured = not any(
                        end_means[g.name] is not None and end_means[g.name] > 0
                        for g in self.catalog if self._is_pure_prefill(g)
                    )
                if unmeasured:
                    self._cold_seed_backoff = True
                    self._cold_seed_misses += 1
        duration = observation.elapsed_ms
        if self.config.policy == "targeted" and self.config.harm_alpha is not None:
            if decision.category == "probe":
                incumbent, live_count = self._inflight_reference
                charge = self._probe_service_delay(
                    decision.action, incumbent, live_count, {}, {},
                    elapsed_ms=duration, committed=committed)
                for phase, cost in charge["phase_request_ms"].items():
                    self.harm_credit_ms[phase] -= cost
                    self.harm_charged_ms[phase] += cost
                decision.metadata["harm_budget"]["actual_charge"] = charge
            elif decision.category == "ordinary":
                rate = self.config.harm_alpha / (1 - self.config.harm_alpha)
                for row in committed:
                    if not row.get("prefill", 0) and not row.get("emitted", 0):
                        continue
                    phase = "prefill" if lanes[row["request"]].prefill else "decode"
                    self.harm_ordinary_ms[phase] += duration
                    self.harm_credit_ms[phase] = min(HARM_CAP_MS, self.harm_credit_ms[phase] + rate * duration)
        if self.config.policy == "targeted":
            self._occupied_ms += duration
            completed_regime = decision.metadata.get("variant_regime", 0)
            if completed_regime:
                vkey = (observation.graph_id, completed_regime)
                if observation.valid:
                    self._variant_observed_busy[vkey] = self._occupied_ms
                    self._variant_failed_confirmations.discard(vkey)
                elif decision.reason == "confirmation":
                    self._variant_failed_confirmations.add(vkey)
            else:
                if observation.valid:
                    self._observed_busy[observation.graph_id] = self._occupied_ms
                    self._failed_confirmations.discard(observation.graph_id)
                elif decision.reason == "confirmation":
                    self._failed_confirmations.add(observation.graph_id)
        if decision.category == "probe":
            self.probe_count += 1
            self.probe_ms += duration
            self.credit_ms -= duration
        elif decision.category == "bootstrap":
            self.bootstrap_count += 1
            self.bootstrap_ms += duration
        else:
            self.ordinary_elapsed_ms += duration
            if observation.valid:
                self.ordinary_ms += duration
                self.credit_ms = min(self.config.credit_cap_ms,
                                     self.credit_ms + self.config.alpha / (1 - self.config.alpha) * duration)
        self._now_ms = observation.end_ms
        self._inflight = None
        self._inflight_reference = None
        self._inflight_cold_seed = False

    def idle(self):
        if self._inflight is not None or self._planned is not None:
            raise ValueError("idle requires no planned or executing operation")
        if not self.config.retain_idle_credit:
            self.credit_ms = min(0.0, self.credit_ms)
        if self.config.policy == "targeted" and self.config.harm_alpha is not None:
            self.harm_credit_ms = {phase: min(0.0, balance) for phase, balance in self.harm_credit_ms.items()}

    def snapshot(self) -> dict:
        result = {"policy": self.config.policy, "credit_ms": self.credit_ms,
                "balance_ms": self.credit_ms, "opportunities": self.opportunities,
                "ordinary_ms": self.ordinary_ms, "ordinary_elapsed_ms": self.ordinary_elapsed_ms,
                "probe_ms": self.probe_ms, "bootstrap_ms": self.bootstrap_ms,
                "probe_count": self.probe_count, "bootstrap_count": self.bootstrap_count,
                "invalid_observations": self.invalid_observations,
                "observation_count": (
                    sum(e.count for e in self.estimates.values())
                    + sum(e.count for e in self._variant_estimates.values())
                ),
                "regime_resets": (
                    sum(e.regime_changes for e in self.estimates.values())
                    + sum(e.regime_changes for e in self._variant_estimates.values())
                ),
                "costs": {name: estimate.snapshot() for name, estimate in sorted(self.estimates.items())}}
        if self.config.policy == "targeted":
            result["occupied_ms"] = self._occupied_ms
            result["observed_busy_ms"] = dict(sorted(self._observed_busy.items()))
            result["failed_confirmations"] = sorted(self._failed_confirmations)
            if self.config.audit_every:
                result["contended_opportunities"] = self._contended_opportunities
            if self.config.harm_alpha is not None:
                result["harm_budget"] = {"alpha": self.config.harm_alpha, "cap_request_ms": HARM_CAP_MS,
                                         "balances_ms": dict(self.harm_credit_ms),
                                         "ordinary_lane_request_ms": dict(self.harm_ordinary_ms),
                                         "charged_request_ms": dict(self.harm_charged_ms)}
        if self.config.initial_discovery in ("native", "interpolated") or self.config.policy == "retained-refresh":
            result["initial_discovery_count"] = self.bootstrap_count
            result["initial_discovery_ms"] = self.bootstrap_ms
        return result
