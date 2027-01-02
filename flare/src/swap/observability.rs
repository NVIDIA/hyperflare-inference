// SPDX-License-Identifier: Apache-2.0
//! Lock-free Prometheus text 0.0.4 and JSON (`?format=json`) telemetry for `flare swap` and the
//! `turns` scheduler (`flare_scheduler_*` and `flare_swap_*` series).

use crate::swap::{
    timings::ResponseTimings,
    turns::{SchedulerReport, WorkerRuntimeState},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fmt::Write as _,
    sync::atomic::{AtomicU64, Ordering},
};

/// Snapshot of one worker's lifecycle state for `/metrics` and `/health`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerSnapshot {
    pub model: String,
    pub state: WorkerRuntimeState,
    pub endpoint: Option<String>,
}

#[derive(Default)]
struct PerModelCounters {
    sleeps_level1: AtomicU64,
    sleeps_level2: AtomicU64,
    wakes: AtomicU64,
    cold_starts: AtomicU64,
    stops: AtomicU64,
    requests_completed: AtomicU64,
    requests_failed: AtomicU64,
    requests_cancelled: AtomicU64,
    prompt_tokens: AtomicU64,
    cached_tokens: AtomicU64,
    generated_tokens: AtomicU64,
    draft_offered_tokens: AtomicU64,
    draft_accepted_tokens: AtomicU64,
    prompt_microseconds: AtomicU64,
    predicted_microseconds: AtomicU64,
    last_prompt_per_second_bits: AtomicU64,
    last_predicted_per_second_bits: AtomicU64,
}

/// Lock-free atomic metrics registry pre-allocated for the fixed set of catalogue model IDs.
pub struct SwapMetrics {
    models: BTreeMap<String, PerModelCounters>,
}

impl SwapMetrics {
    /// Pre-allocate fixed-cardinality counters for every declared model ID in the catalogue.
    pub fn new<'a>(model_ids: impl IntoIterator<Item = &'a str>) -> Self {
        let mut models = BTreeMap::new();
        for id in model_ids {
            models.insert(id.to_owned(), PerModelCounters::default());
        }
        Self { models }
    }

    pub fn record_sleep(&self, model: &str, level: u8) {
        if let Some(c) = self.models.get(model) {
            match level {
                1 => {
                    c.sleeps_level1.fetch_add(1, Ordering::Relaxed);
                }
                _ => {
                    c.sleeps_level2.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    pub fn record_wake(&self, model: &str) {
        if let Some(c) = self.models.get(model) {
            c.wakes.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_cold_start(&self, model: &str) {
        if let Some(c) = self.models.get(model) {
            c.cold_starts.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_stop(&self, model: &str) {
        if let Some(c) = self.models.get(model) {
            c.stops.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_request_completed(&self, model: &str, timings: Option<ResponseTimings>) {
        let Some(c) = self.models.get(model) else {
            return;
        };
        c.requests_completed.fetch_add(1, Ordering::Relaxed);
        if let Some(t) = timings {
            c.prompt_tokens.fetch_add(t.prompt_n, Ordering::Relaxed);
            c.cached_tokens.fetch_add(t.cache_n, Ordering::Relaxed);
            c.generated_tokens
                .fetch_add(t.predicted_n, Ordering::Relaxed);
            if let Some(offered) = t.draft_n {
                c.draft_offered_tokens
                    .fetch_add(offered, Ordering::Relaxed);
            }
            if let Some(accepted) = t.draft_n_accepted {
                c.draft_accepted_tokens
                    .fetch_add(accepted, Ordering::Relaxed);
            }
            if t.prompt_ms.is_finite() && t.prompt_ms > 0.0 {
                c.prompt_microseconds
                    .fetch_add((t.prompt_ms * 1000.0) as u64, Ordering::Relaxed);
            }
            if t.predicted_ms.is_finite() && t.predicted_ms > 0.0 {
                c.predicted_microseconds
                    .fetch_add((t.predicted_ms * 1000.0) as u64, Ordering::Relaxed);
            }
            if t.prompt_per_second.is_finite() && t.prompt_per_second >= 0.0 {
                c.last_prompt_per_second_bits
                    .store(t.prompt_per_second.to_bits(), Ordering::Relaxed);
            }
            if t.predicted_per_second.is_finite() && t.predicted_per_second >= 0.0 {
                c.last_predicted_per_second_bits
                    .store(t.predicted_per_second.to_bits(), Ordering::Relaxed);
            }
        }
    }

    pub fn record_request_failed(&self, model: &str) {
        if let Some(c) = self.models.get(model) {
            c.requests_failed.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn record_request_cancelled(&self, model: &str) {
        if let Some(c) = self.models.get(model) {
            c.requests_cancelled.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Render Prometheus text 0.0.4 exposition combining `flare_scheduler_*` and `flare_swap_*`.
    pub fn render_prometheus(
        &self,
        report: Option<&SchedulerReport>,
        workers: &[WorkerSnapshot],
    ) -> String {
        let mut out = String::with_capacity(8192);

        if let Some(r) = report {
            write_scalar(
                &mut out,
                "flare_scheduler_swaps_total",
                "Swaps initiated by the turn-based scheduler that evicted at least one model.",
                "counter",
                r.swaps as f64,
            );
            write_scalar(
                &mut out,
                "flare_scheduler_failed_starts_total",
                "Worker start or wake transitions that failed.",
                "counter",
                r.failed_starts as f64,
            );
            write_scalar(
                &mut out,
                "flare_scheduler_timeouts_total",
                "Queued requests rejected with HTTP 503 after exceeding queue_timeout.",
                "counter",
                r.timeouts as f64,
            );
            write_scalar(
                &mut out,
                "flare_scheduler_refused_total",
                "Requests refused due to active failure backoff or queue capacity limits.",
                "counter",
                r.refused as f64,
            );
            write_scalar(
                &mut out,
                "flare_scheduler_quick_releases_total",
                "Idle turns ended early because the same caller switched models.",
                "counter",
                r.quick_releases as f64,
            );
            write_scalar(
                &mut out,
                "flare_scheduler_door_closed_seconds_total",
                "Cumulative seconds models spent draining with a closed admission door.",
                "counter",
                r.door_closed_seconds,
            );
            write_scalar(
                &mut out,
                "flare_scheduler_preempted_total",
                "Uncommitted lower-band requests taken back and re-queued for a waiting band-0 request.",
                "counter",
                r.preempted as f64,
            );
            write_scalar(
                &mut out,
                "flare_scheduler_preempted_seconds_total",
                "Cumulative pre-first-token runtime seconds elapsed on preempted attempts.",
                "counter",
                r.preempted_seconds,
            );

            write_header(
                &mut out,
                "flare_scheduler_waiting",
                "Requests waiting for a model per priority band (0 = highest priority).",
                "gauge",
            );
            for m in &r.models {
                let qm = escape_label(&m.model);
                for (band, &count) in m.waiting.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "flare_scheduler_waiting{{model=\"{qm}\",band=\"{band}\"}} {count}"
                    );
                }
            }

            write_model_gauge(
                &mut out,
                "flare_scheduler_running",
                "Active in-flight requests currently served by each model.",
                &r.models,
                |m| m.running as f64,
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_limit",
                "Effective concurrent request slot limit per model.",
                &r.models,
                |m| m.limit as f64,
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_oldest_wait_seconds",
                "Age in seconds of the oldest waiting request for each model.",
                &r.models,
                |m| m.oldest_wait_seconds,
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_swapping",
                "1 while the model is starting or waking under an active swap.",
                &r.models,
                |m| if m.swapping { 1.0 } else { 0.0 },
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_swap_cost_seconds",
                "Effective swap duration in seconds used by the scheduler for each model.",
                &r.models,
                |m| m.swap_cost_seconds,
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_turn_seconds",
                "Elapsed duration in seconds of the model's active turn.",
                &r.models,
                |m| m.turn_seconds,
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_door_closed",
                "1 while the model's admission door is closed for a waiting model.",
                &r.models,
                |m| if m.door_closed_for.is_empty() { 0.0 } else { 1.0 },
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_held",
                "1 while a ready model holds new admissions back regardless of free concurrency slots.",
                &r.models,
                |m| if m.held { 1.0 } else { 0.0 },
            );
            write_model_gauge(
                &mut out,
                "flare_scheduler_backoff_seconds",
                "Remaining failure backoff duration in seconds.",
                &r.models,
                |m| m.backoff_seconds,
            );

            write_header(
                &mut out,
                "flare_scheduler_pair_swap_cost_seconds",
                "Learned swap duration in seconds by eviction direction (from -> to).",
                "gauge",
            );
            for p in &r.pairs {
                let from = escape_label(&p.from.join("+"));
                let to = escape_label(&p.to);
                let _ = writeln!(
                    out,
                    "flare_scheduler_pair_swap_cost_seconds{{from=\"{from}\",to=\"{to}\"}} {}",
                    p.swap_cost_seconds
                );
            }
        }

        write_header(
            &mut out,
            "flare_swap_model_sleeping",
            "1 while the worker holds a live VMM sleep reservation, 0 otherwise.",
            "gauge",
        );
        for w in workers {
            let qm = escape_label(&w.model);
            let val = usize::from(matches!(w.state, WorkerRuntimeState::Sleeping(_)));
            let _ = writeln!(out, "flare_swap_model_sleeping{{model=\"{qm}\"}} {val}");
        }

        write_header(
            &mut out,
            "flare_swap_model_sleep_level",
            "Active VMM sleep level (1 or 2) while sleeping, 0 otherwise.",
            "gauge",
        );
        for w in workers {
            let qm = escape_label(&w.model);
            let level = w.state.sleep_level().unwrap_or(0);
            let _ = writeln!(
                out,
                "flare_swap_model_sleep_level{{model=\"{qm}\"}} {level}"
            );
        }

        write_header(
            &mut out,
            "flare_swap_sleeps_total",
            "Completed VMM sleep transitions per model and level.",
            "counter",
        );
        for (id, c) in &self.models {
            let qm = escape_label(id);
            let _ = writeln!(
                out,
                "flare_swap_sleeps_total{{model=\"{qm}\",level=\"1\"}} {}",
                c.sleeps_level1.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "flare_swap_sleeps_total{{model=\"{qm}\",level=\"2\"}} {}",
                c.sleeps_level2.load(Ordering::Relaxed)
            );
        }

        write_counter_map(
            &mut out,
            "flare_swap_wakes_total",
            "Completed VMM wake transitions per model.",
            &self.models,
            |c| c.wakes.load(Ordering::Relaxed) as f64,
        );
        write_counter_map(
            &mut out,
            "flare_swap_cold_starts_total",
            "Completed cold worker startups per model.",
            &self.models,
            |c| c.cold_starts.load(Ordering::Relaxed) as f64,
        );
        write_counter_map(
            &mut out,
            "flare_swap_stops_total",
            "Completed cold worker process stops per model.",
            &self.models,
            |c| c.stops.load(Ordering::Relaxed) as f64,
        );

        write_header(
            &mut out,
            "flare_swap_requests_total",
            "Proxied inference requests per model and terminal status.",
            "counter",
        );
        for (id, c) in &self.models {
            let qm = escape_label(id);
            let _ = writeln!(
                out,
                "flare_swap_requests_total{{model=\"{qm}\",status=\"completed\"}} {}",
                c.requests_completed.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "flare_swap_requests_total{{model=\"{qm}\",status=\"failed\"}} {}",
                c.requests_failed.load(Ordering::Relaxed)
            );
            let _ = writeln!(
                out,
                "flare_swap_requests_total{{model=\"{qm}\",status=\"cancelled\"}} {}",
                c.requests_cancelled.load(Ordering::Relaxed)
            );
        }

        write_counter_map(
            &mut out,
            "flare_swap_prompt_tokens_total",
            "Uncached prompt tokens prefilled across completed requests carrying timings.",
            &self.models,
            |c| c.prompt_tokens.load(Ordering::Relaxed) as f64,
        );
        write_counter_map(
            &mut out,
            "flare_swap_cached_tokens_total",
            "Prefix-cached prompt tokens reused across completed requests carrying timings.",
            &self.models,
            |c| c.cached_tokens.load(Ordering::Relaxed) as f64,
        );
        write_counter_map(
            &mut out,
            "flare_swap_generated_tokens_total",
            "Generated tokens emitted across completed requests carrying timings.",
            &self.models,
            |c| c.generated_tokens.load(Ordering::Relaxed) as f64,
        );
        write_counter_map(
            &mut out,
            "flare_swap_prompt_seconds_total",
            "Cumulative forward prefill seconds extracted from response timings.",
            &self.models,
            |c| c.prompt_microseconds.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        );
        write_counter_map(
            &mut out,
            "flare_swap_predicted_seconds_total",
            "Cumulative decode interval seconds extracted from response timings.",
            &self.models,
            |c| c.predicted_microseconds.load(Ordering::Relaxed) as f64 / 1_000_000.0,
        );

        write_header(
            &mut out,
            "flare_swap_last_prompt_per_second",
            "Most recent per-request prompt prefill token rate reported in response timings.",
            "gauge",
        );
        for (id, c) in &self.models {
            let qm = escape_label(id);
            let val = f64::from_bits(c.last_prompt_per_second_bits.load(Ordering::Relaxed));
            let _ = writeln!(
                out,
                "flare_swap_last_prompt_per_second{{model=\"{qm}\"}} {val}"
            );
        }

        write_header(
            &mut out,
            "flare_swap_last_predicted_per_second",
            "Most recent per-request decode token rate reported in response timings.",
            "gauge",
        );
        for (id, c) in &self.models {
            let qm = escape_label(id);
            let val = f64::from_bits(c.last_predicted_per_second_bits.load(Ordering::Relaxed));
            let _ = writeln!(
                out,
                "flare_swap_last_predicted_per_second{{model=\"{qm}\"}} {val}"
            );
        }

        out
    }

    /// Render a structured JSON telemetry snapshot for `GET /metrics?format=json`.
    pub fn render_json(
        &self,
        report: Option<&SchedulerReport>,
        workers: &[WorkerSnapshot],
    ) -> Value {
        let mut per_model = serde_json::Map::new();
        for (id, c) in &self.models {
            let worker = workers.iter().find(|w| &w.model == id);
            per_model.insert(
                id.clone(),
                json!({
                    "state": worker.map_or("stopped", |w| w.state.as_str()),
                    "sleeping": worker.is_some_and(|w| matches!(w.state, WorkerRuntimeState::Sleeping(_))),
                    "sleep_level": worker.and_then(|w| w.state.sleep_level()),
                    "sleeps_level1": c.sleeps_level1.load(Ordering::Relaxed),
                    "sleeps_level2": c.sleeps_level2.load(Ordering::Relaxed),
                    "wakes": c.wakes.load(Ordering::Relaxed),
                    "cold_starts": c.cold_starts.load(Ordering::Relaxed),
                    "stops": c.stops.load(Ordering::Relaxed),
                    "requests_completed": c.requests_completed.load(Ordering::Relaxed),
                    "requests_failed": c.requests_failed.load(Ordering::Relaxed),
                    "requests_cancelled": c.requests_cancelled.load(Ordering::Relaxed),
                    "prompt_tokens": c.prompt_tokens.load(Ordering::Relaxed),
                    "cached_tokens": c.cached_tokens.load(Ordering::Relaxed),
                    "generated_tokens": c.generated_tokens.load(Ordering::Relaxed),
                    "draft_offered_tokens": c.draft_offered_tokens.load(Ordering::Relaxed),
                    "draft_accepted_tokens": c.draft_accepted_tokens.load(Ordering::Relaxed),
                    "last_prompt_per_second": f64::from_bits(c.last_prompt_per_second_bits.load(Ordering::Relaxed)),
                    "last_predicted_per_second": f64::from_bits(c.last_predicted_per_second_bits.load(Ordering::Relaxed)),
                }),
            );
        }
        json!({
            "scheduler": report,
            "models": Value::Object(per_model),
        })
    }
}

fn write_header(out: &mut String, name: &str, help: &str, kind: &str) {
    let _ = writeln!(out, "# HELP {name} {help}");
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

fn write_scalar(out: &mut String, name: &str, help: &str, kind: &str, val: f64) {
    write_header(out, name, help, kind);
    let _ = writeln!(out, "{name} {val}");
}

fn write_model_gauge(
    out: &mut String,
    name: &str,
    help: &str,
    models: &[crate::swap::turns::ModelReport],
    f: impl Fn(&crate::swap::turns::ModelReport) -> f64,
) {
    write_header(out, name, help, "gauge");
    for m in models {
        let qm = escape_label(&m.model);
        let _ = writeln!(out, "{name}{{model=\"{qm}\"}} {}", f(m));
    }
}

fn write_counter_map(
    out: &mut String,
    name: &str,
    help: &str,
    models: &BTreeMap<String, PerModelCounters>,
    f: impl Fn(&PerModelCounters) -> f64,
) {
    write_header(out, name, help, "counter");
    for (id, c) in models {
        let qm = escape_label(id);
        let _ = writeln!(out, "{name}{{model=\"{qm}\"}} {}", f(c));
    }
}

fn escape_label(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::swap::turns::{ModelReport, PairReport};

    #[test]
    fn renders_prometheus_and_json_snapshots_with_timings_and_scheduler_series() {
        let metrics = SwapMetrics::new(["qwen", "glimmer"]);
        metrics.record_sleep("qwen", 2);
        metrics.record_wake("glimmer");
        metrics.record_request_completed(
            "glimmer",
            Some(ResponseTimings {
                cache_n: 50,
                prompt_n: 30,
                prompt_ms: 15.0,
                prompt_per_token_ms: 0.5,
                prompt_per_second: 2000.0,
                predicted_n: 40,
                predicted_ms: 400.0,
                predicted_per_token_ms: 10.25,
                predicted_per_second: 97.5,
                draft_n: Some(30),
                draft_n_accepted: Some(25),
            }),
        );

        let report = SchedulerReport {
            scheduler: "turns".into(),
            bands: 2,
            swaps: 3,
            failed_starts: 0,
            timeouts: 1,
            refused: 0,
            quick_releases: 1,
            door_closed_seconds: 4.5,
            preempted: 2,
            preempted_seconds: 1.25,
            models: vec![
                ModelReport {
                    model: "glimmer".into(),
                    state: "ready".into(),
                    sleep_level: None,
                    running: 1,
                    limit: 4,
                    waiting: vec![0, 2],
                    oldest_wait_seconds: 3.0,
                    swapping: false,
                    swap_cost_seconds: 2.0,
                    turn_seconds: 6.0,
                    door_closed_for: "qwen".into(),
                    held: true,
                    backoff_seconds: 0.0,
                    failures: 0,
                    disruption: "allowed".into(),
                },
                ModelReport {
                    model: "qwen".into(),
                    state: "sleeping".into(),
                    sleep_level: Some(2),
                    running: 0,
                    limit: 8,
                    waiting: vec![1, 0],
                    oldest_wait_seconds: 1.5,
                    swapping: false,
                    swap_cost_seconds: 4.0,
                    turn_seconds: 0.0,
                    door_closed_for: String::new(),
                    held: false,
                    backoff_seconds: 0.0,
                    failures: 0,
                    disruption: "allowed".into(),
                },
            ],
            pairs: vec![PairReport {
                from: vec!["qwen".into()],
                to: "glimmer".into(),
                swap_cost_seconds: 2.1,
            }],
        };
        let workers = vec![
            WorkerSnapshot {
                model: "glimmer".into(),
                state: WorkerRuntimeState::Ready,
                endpoint: Some("http://127.0.0.1:9001".into()),
            },
            WorkerSnapshot {
                model: "qwen".into(),
                state: WorkerRuntimeState::Sleeping(2),
                endpoint: Some("http://127.0.0.1:9002".into()),
            },
        ];

        let prom = metrics.render_prometheus(Some(&report), &workers);
        assert!(prom.contains("flare_scheduler_swaps_total 3"));
        assert!(prom.contains("flare_scheduler_waiting{model=\"glimmer\",band=\"1\"} 2"));
        assert!(prom.contains("flare_scheduler_door_closed{model=\"glimmer\"} 1"));
        assert!(prom.contains(
            "flare_scheduler_pair_swap_cost_seconds{from=\"qwen\",to=\"glimmer\"} 2.1"
        ));
        assert!(prom.contains("flare_swap_model_sleeping{model=\"qwen\"} 1"));
        assert!(prom.contains("flare_swap_model_sleep_level{model=\"qwen\"} 2"));
        assert!(prom.contains("flare_swap_prompt_tokens_total{model=\"glimmer\"} 30"));
        assert!(prom.contains("flare_swap_cached_tokens_total{model=\"glimmer\"} 50"));
        assert!(prom.contains("flare_swap_generated_tokens_total{model=\"glimmer\"} 40"));
        assert!(prom.contains("flare_swap_last_predicted_per_second{model=\"glimmer\"} 97.5"));

        let snap = metrics.render_json(Some(&report), &workers);
        assert_eq!(snap["scheduler"]["swaps"], 3);
        assert_eq!(snap["models"]["qwen"]["sleeping"], true);
        assert_eq!(snap["models"]["qwen"]["sleep_level"], 2);
        assert_eq!(snap["models"]["glimmer"]["generated_tokens"], 40);
    }
}
