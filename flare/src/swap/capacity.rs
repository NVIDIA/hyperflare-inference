// SPDX-License-Identifier: Apache-2.0
//! Multi-pool resource capacity eviction planner.
//!
//! Given declared pool totals and per-model resource consumption vectors, `CapacityPlanner`
//! computes a complete eviction set that frees sufficient capacity across every pool required
//! by `target`:
//! 1. Prefer eviction sets composed solely of idle models (`in_flight == 0`) whenever idle
//!    resident models alone can satisfy every pool deficit.
//! 2. Minimize summed `evict_cost` across evicted models.
//! 3. Break equal-cost ties by evicting fewer models.
//! 4. Break remaining ties lexicographically by sorted model IDs.
//!
//! Pinned models count toward occupied pool usage and are never selected as eviction victims.

use std::collections::{BTreeMap, BTreeSet};

/// Upper bound on branch-and-bound nodes visited per planning query; beyond this bound,
/// the best feasible eviction set found so far (seeded by highest-cost-retention greedy
/// pruning and stripped of redundant zero-cost victims) is returned deterministically.
pub const DEFAULT_SEARCH_NODE_LIMIT: usize = 100_000;

#[derive(Clone, Debug)]
struct ModelCapacitySpec {
    usage: Vec<i64>,
    evict_cost: i64,
}

/// Result of a capacity eviction query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvictionPlan {
    /// Sorted list of resident model IDs to stop or sleep before starting `target`.
    pub evict: Vec<String>,
    /// Sum of `evict_cost` across `evict`.
    pub total_cost: i64,
    /// `true` if evicting `evict` satisfies all pool deficits of `target`.
    pub feasible: bool,
    /// Number of branch-and-bound search nodes visited.
    pub search_nodes: usize,
    /// `true` if search hit `search_limit` before exhausting the search tree.
    pub search_limited: bool,
}

/// Multi-pool capacity eviction solver shared by `TurnsScheduler`, `FifoScheduler`, and `swapsim`.
#[derive(Clone, Debug)]
pub struct CapacityPlanner {
    pool_names: Vec<String>,
    pool_totals: Vec<i64>,
    models: BTreeMap<String, ModelCapacitySpec>,
    search_limit: usize,
}

impl CapacityPlanner {
    /// Build a planner from validated pool limits and per-model `(capacities, evict_cost)` specs.
    pub fn new(
        pools: &BTreeMap<String, u64>,
        model_specs: &BTreeMap<String, (BTreeMap<String, u64>, u64)>,
    ) -> Self {
        let pool_names: Vec<String> = pools.keys().cloned().collect();
        let pool_totals: Vec<i64> = pool_names
            .iter()
            .map(|name| pools[name] as i64)
            .collect();
        let mut models = BTreeMap::new();
        for (id, (caps, cost)) in model_specs {
            let usage = pool_names
                .iter()
                .map(|pool| caps.get(pool).copied().unwrap_or(0) as i64)
                .collect();
            models.insert(
                id.clone(),
                ModelCapacitySpec {
                    usage,
                    evict_cost: *cost as i64,
                },
            );
        }
        Self {
            pool_names,
            pool_totals,
            models,
            search_limit: DEFAULT_SEARCH_NODE_LIMIT,
        }
    }

    /// Override the maximum branch-and-bound search node budget (primarily for unit tests).
    pub fn with_search_limit(mut self, limit: usize) -> Self {
        self.search_limit = limit.max(1);
        self
    }

    /// Compute the optimal eviction plan for `target` without pinned exclusions.
    pub fn eviction_for(
        &self,
        target: &str,
        running: &[String],
        in_flight: &BTreeMap<String, usize>,
    ) -> EvictionPlan {
        self.eviction_for_pinned(target, running, in_flight, &BTreeSet::new())
    }

    /// Compute the optimal eviction plan for `target` while keeping every model in `pinned` resident.
    pub fn eviction_for_pinned(
        &self,
        target: &str,
        running: &[String],
        in_flight: &BTreeMap<String, usize>,
        pinned: &BTreeSet<String>,
    ) -> EvictionPlan {
        let num_pools = self.pool_totals.len();
        let Some(target_spec) = self.models.get(target) else {
            return EvictionPlan {
                evict: Vec::new(),
                total_cost: 0,
                feasible: false,
                search_nodes: 0,
                search_limited: false,
            };
        };

        let mut need = target_spec.usage.clone();
        let mut dedup_running: Vec<&str> = running.iter().map(String::as_str).collect();
        dedup_running.sort_unstable();
        dedup_running.dedup();

        let mut candidates: Vec<&str> = Vec::new();
        let mut usage: Vec<&[i64]> = Vec::new();
        let has_in_flight = in_flight.values().any(|&n| n > 0);
        let mut idle_capacity = has_in_flight.then(|| vec![0i64; num_pools]);

        for id in dedup_running {
            if id == target {
                continue;
            }
            let Some(spec) = self.models.get(id) else {
                continue;
            };
            for (p, &amount) in spec.usage.iter().enumerate() {
                need[p] += amount;
            }
            if pinned.contains(id) {
                continue;
            }
            candidates.push(id);
            usage.push(&spec.usage);
            if let Some(idle_cap) = idle_capacity.as_mut()
                && in_flight.get(id).copied().unwrap_or(0) == 0
            {
                for (p, &amount) in spec.usage.iter().enumerate() {
                    idle_cap[p] += amount;
                }
            }
        }

        for p in 0..num_pools {
            need[p] -= self.pool_totals[p];
            if target_spec.usage[p] == 0 {
                // Pools unused by `target` do not constrain starting `target`.
                need[p] = 0;
            }
        }

        let fits = |freed: &[i64]| -> bool {
            need.iter()
                .zip(freed.iter())
                .all(|(&needed, &have)| have >= needed)
        };

        let zero_freed = vec![0i64; num_pools];
        if fits(&zero_freed) {
            return EvictionPlan {
                evict: Vec::new(),
                total_cost: 0,
                feasible: true,
                search_nodes: 0,
                search_limited: false,
            };
        }

        let mut all_freed = vec![0i64; num_pools];
        for vec in &usage {
            for (p, &amount) in vec.iter().enumerate() {
                all_freed[p] += amount;
            }
        }
        let feasible = fits(&all_freed);
        if !feasible {
            return EvictionPlan {
                evict: candidates.into_iter().map(str::to_owned).collect(),
                total_cost: 0,
                feasible: false,
                search_nodes: 0,
                search_limited: false,
            };
        }

        if let Some(idle_cap) = &idle_capacity
            && fits(idle_cap)
        {
            let mut idle_cands = Vec::new();
            let mut idle_usage = Vec::new();
            for (i, &id) in candidates.iter().enumerate() {
                if in_flight.get(id).copied().unwrap_or(0) == 0 {
                    idle_cands.push(id);
                    idle_usage.push(usage[i]);
                }
            }
            candidates = idle_cands;
            usage = idle_usage;
        }

        let n = candidates.len();
        let mut suffix = vec![vec![0i64; num_pools]; n + 1];
        for i in (0..n).rev() {
            let next = suffix[i + 1].clone();
            suffix[i] = next;
            for (p, &amount) in usage[i].iter().enumerate() {
                suffix[i][p] += amount;
            }
        }

        // Seed `best` by starting with all candidates evicted and greedily retaining the highest
        // `evict_cost` models first.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            let ca = self.models[candidates[a]].evict_cost;
            let cb = self.models[candidates[b]].evict_cost;
            cb.cmp(&ca).then_with(|| a.cmp(&b))
        });

        let mut freed = suffix[0].clone();
        let mut selected = vec![true; n];
        for &idx in &order {
            for (p, &amount) in usage[idx].iter().enumerate() {
                freed[p] -= amount;
            }
            if fits(&freed) {
                selected[idx] = false;
            } else {
                for (p, &amount) in usage[idx].iter().enumerate() {
                    freed[p] += amount;
                }
            }
        }

        let mut best: Vec<usize> = Vec::new();
        let mut best_cost: i64 = 0;
        for (i, &sel) in selected.iter().enumerate() {
            if sel {
                best.push(i);
                best_cost += self.models[candidates[i]].evict_cost;
            }
        }

        freed.fill(0);
        let mut chosen: Vec<usize> = Vec::with_capacity(n);
        let mut search_nodes = 0usize;
        let mut search_limited = false;

        struct SearchCtx<'a> {
            need: &'a [i64],
            usage: &'a [&'a [i64]],
            suffix: &'a [Vec<i64>],
            costs: Vec<i64>,
            limit: usize,
            search_nodes: &'a mut usize,
            search_limited: &'a mut bool,
            freed: &'a mut [i64],
            chosen: &'a mut Vec<usize>,
            best: &'a mut Vec<usize>,
            best_cost: &'a mut i64,
        }

        fn dfs(ctx: &mut SearchCtx<'_>, i: usize, cost: i64) {
            if *ctx.search_nodes >= ctx.limit {
                *ctx.search_limited = true;
                return;
            }
            *ctx.search_nodes += 1;

            let fits_now = ctx
                .need
                .iter()
                .zip(ctx.freed.iter())
                .all(|(&needed, &have)| have >= needed);
            if fits_now {
                let better = cost < *ctx.best_cost
                    || (cost == *ctx.best_cost
                        && (ctx.chosen.len() < ctx.best.len()
                            || (ctx.chosen.len() == ctx.best.len() && ctx.chosen < ctx.best)));
                if better {
                    ctx.best.clone_from(ctx.chosen);
                    *ctx.best_cost = cost;
                }
                return;
            }

            // An infeasible partial set requires at least one additional victim, so it cannot beat
            // an equal-cost solution of size `<= chosen.len()`.
            if i == ctx.usage.len()
                || cost > *ctx.best_cost
                || (cost == *ctx.best_cost && ctx.chosen.len() >= ctx.best.len())
            {
                return;
            }

            for (p, &needed) in ctx.need.iter().enumerate() {
                if ctx.freed[p] + ctx.suffix[i][p] < needed {
                    return;
                }
            }

            ctx.chosen.push(i);
            for (p, &amount) in ctx.usage[i].iter().enumerate() {
                ctx.freed[p] += amount;
            }
            dfs(ctx, i + 1, cost + ctx.costs[i]);
            for (p, &amount) in ctx.usage[i].iter().enumerate() {
                ctx.freed[p] -= amount;
            }
            ctx.chosen.pop();

            dfs(ctx, i + 1, cost);
        }

        let costs: Vec<i64> = candidates
            .iter()
            .map(|&id| self.models[id].evict_cost)
            .collect();
        {
            let mut ctx = SearchCtx {
                need: &need,
                usage: &usage,
                suffix: &suffix,
                costs,
                limit: self.search_limit,
                search_nodes: &mut search_nodes,
                search_limited: &mut search_limited,
                freed: &mut freed,
                chosen: &mut chosen,
                best: &mut best,
                best_cost: &mut best_cost,
            };
            dfs(&mut ctx, 0, 0);
        }

        if search_limited {
            freed.fill(0);
            for &idx in &best {
                for (p, &amount) in usage[idx].iter().enumerate() {
                    freed[p] += amount;
                }
            }
            for pos in (0..best.len()).rev() {
                let idx = best[pos];
                for (p, &amount) in usage[idx].iter().enumerate() {
                    freed[p] -= amount;
                }
                if fits(&freed) {
                    best_cost -= self.models[candidates[idx]].evict_cost;
                    best.remove(pos);
                } else {
                    for (p, &amount) in usage[idx].iter().enumerate() {
                        freed[p] += amount;
                    }
                }
            }
        }

        let _ = &self.pool_names;
        EvictionPlan {
            evict: best.into_iter().map(|i| candidates[i].to_owned()).collect(),
            total_cost: best_cost,
            feasible: true,
            search_nodes,
            search_limited,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_planner() -> CapacityPlanner {
        let pools = BTreeMap::from([("ram".to_owned(), 20_000), ("gpu0".to_owned(), 12_000)]);
        let specs = BTreeMap::from([
            (
                "a".to_owned(),
                (
                    BTreeMap::from([("ram".to_owned(), 10_000), ("gpu0".to_owned(), 6_000)]),
                    100,
                ),
            ),
            (
                "b".to_owned(),
                (BTreeMap::from([("ram".to_owned(), 5_000)]), 1),
            ),
            (
                "c".to_owned(),
                (BTreeMap::from([("ram".to_owned(), 5_000)]), 1),
            ),
            (
                "d".to_owned(),
                (
                    BTreeMap::from([("ram".to_owned(), 10_000), ("gpu0".to_owned(), 6_000)]),
                    1,
                ),
            ),
        ]);
        CapacityPlanner::new(&pools, &specs)
    }

    #[test]
    fn retains_high_evict_cost_model_when_cheaper_pair_frees_capacity() {
        let planner = make_planner();
        let running = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        let plan = planner.eviction_for("d", &running, &BTreeMap::new());
        assert!(plan.feasible);
        assert_eq!(plan.evict, vec!["b", "c"]);
        assert_eq!(plan.total_cost, 2);
    }

    #[test]
    fn prefers_idle_victims_over_cheaper_busy_model() {
        let planner = make_planner();
        let running = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        // Mark `b` busy; `a` is idle and covers both `ram` and `gpu0` for `d`, even though `a` costs 100.
        let in_flight = BTreeMap::from([("b".to_owned(), 1usize)]);
        let plan = planner.eviction_for("d", &running, &in_flight);
        assert!(plan.feasible);
        assert_eq!(plan.evict, vec!["a"]);
        assert_eq!(plan.total_cost, 100);
    }

    #[test]
    fn pinned_models_are_never_evicted_and_report_infeasible_when_blocking() {
        let planner = make_planner();
        let running = vec!["a".to_owned(), "b".to_owned(), "c".to_owned()];
        // Pin `a` and `b`: remaining `c` only frees 5000 RAM, insufficient for `d` (needs 10000).
        let pinned = BTreeSet::from(["a".to_owned(), "b".to_owned()]);
        let plan = planner.eviction_for_pinned("d", &running, &BTreeMap::new(), &pinned);
        assert!(!plan.feasible);
    }

    #[test]
    fn equal_cost_ties_pick_fewest_victims_then_lexicographical_ids() {
        let pools = BTreeMap::from([("gpu0".to_owned(), 10)]);
        let specs = BTreeMap::from([
            ("big".to_owned(), (BTreeMap::from([("gpu0".to_owned(), 10)]), 0)),
            ("s1".to_owned(), (BTreeMap::from([("gpu0".to_owned(), 5)]), 0)),
            ("s2".to_owned(), (BTreeMap::from([("gpu0".to_owned(), 5)]), 0)),
            ("target".to_owned(), (BTreeMap::from([("gpu0".to_owned(), 8)]), 0)),
        ]);
        let planner = CapacityPlanner::new(&pools, &specs);
        // Evicting `big` (1 victim) vs `s1+s2` (2 victims) when only `s1` and `s2` are resident:
        let plan_pair = planner.eviction_for(
            "target",
            &["s1".to_owned(), "s2".to_owned()],
            &BTreeMap::new(),
        );
        assert_eq!(plan_pair.evict, vec!["s1", "s2"]);

        // Two equal-sized single victims `m1` vs `m2`: picks `m1` lexicographically.
        let pools2 = BTreeMap::from([("gpu0".to_owned(), 16)]);
        let specs2 = BTreeMap::from([
            ("m2".to_owned(), (BTreeMap::from([("gpu0".to_owned(), 8)]), 5)),
            ("m1".to_owned(), (BTreeMap::from([("gpu0".to_owned(), 8)]), 5)),
            ("target".to_owned(), (BTreeMap::from([("gpu0".to_owned(), 8)]), 5)),
        ]);
        let planner2 = CapacityPlanner::new(&pools2, &specs2);
        let plan_tie = planner2.eviction_for(
            "target",
            &["m2".to_owned(), "m1".to_owned()],
            &BTreeMap::new(),
        );
        assert_eq!(plan_tie.evict, vec!["m1"]);
    }
}
