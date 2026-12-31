// SPDX-License-Identifier: Apache-2.0
//! Deterministic virtual-clock discrete-event simulator (`swapsim`) evaluating `TurnsScheduler`
//! and `FifoScheduler` on synthetic and trace workloads without GPUs or child processes.

use crate::swap::{
    capacity::CapacityPlanner,
    config::{SchedulerConfig, SchedulerPolicy},
    turns::{
        FifoScheduler, RequestId, RunTracker, SchedulerAction, SwapOutcome, SwapRequest,
        TurnsScheduler, WorkerRuntimeState,
    },
};
use serde::{Deserialize, Serialize};
use std::{
    cmp::Ordering as CmpOrdering,
    collections::{BTreeMap, BinaryHeap},
    sync::Arc,
    time::{Duration, Instant},
};

/// Complete simulation workload specification.
#[derive(Clone, Debug)]
pub struct SimSpec {
    pub name: String,
    pub duration: Duration,
    pub seed: u64,
    pub pools: BTreeMap<String, u64>,
    pub models: BTreeMap<String, SimModel>,
    pub bands: Vec<SimBand>,
    pub callers: Vec<SimCaller>,
    pub trace: Vec<TraceRequest>,
    pub scheduler: SchedulerConfig,
}

/// Simulated physical characteristics of one model on its target GPU pool.
#[derive(Clone, Debug)]
pub struct SimModel {
    pub capacities: BTreeMap<String, u64>,
    pub cold_start: Duration,
    pub sleeps: bool,
    pub wake: Duration,
    pub stop: Duration,
    pub prefix_cache_kept: bool,
    pub prefill_tps: f64,
    pub decode_tps: f64,
    pub aggregate_tps: f64,
    pub fail_every: usize,
    pub first_start_extra: Duration,
    pub evict_cost: u64,
    pub concurrency_limit: usize,
}

/// Priority band SLA thresholds scored by `run_simulation`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SimBand {
    pub name: String,
    pub first_token_target: Duration,
    pub min_tps: f64,
}

/// Traffic generator for open (Poisson arrival) or closed (multi-turn agent loop) callers.
#[derive(Clone, Debug)]
pub struct SimCaller {
    pub name: String,
    pub models: Vec<String>,
    pub band: usize,
    pub closed: bool,
    pub parallel: usize,
    pub every: Duration,
    pub think: Duration,
    pub start: Duration,
    pub stop: Option<Duration>,
    pub prompt_tokens: usize,
    pub grow_tokens: usize,
    pub output_tokens: usize,
    pub turns_per_conv: usize,
    pub patience: Option<Duration>,
}

/// Recorded trace request replayed on the virtual clock.
#[derive(Clone, Debug)]
pub struct TraceRequest {
    pub at: Duration,
    pub model: String,
    pub caller: String,
    pub band: usize,
    pub conv: Option<String>,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub output_tokens: usize,
    pub patience: Option<Duration>,
}

/// Per-band SLA attainment and first-token latency quantiles.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BandReport {
    pub name: String,
    pub requests: usize,
    pub met: usize,
    pub score: f64,
    pub first_token_p50: f64,
    pub first_token_p90: f64,
    pub first_token_p95: f64,
    pub first_token_worst: f64,
    pub errors: usize,
    pub rejected: usize,
    pub cancelled: usize,
    pub killed: usize,
    pub unserved: usize,
}

/// Aggregate simulation report. `score` is the unweighted mean across active bands so high-volume
/// agent loops cannot mask interactive user starvation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SimReport {
    pub name: String,
    pub scheduler: String,
    pub bands: Vec<BandReport>,
    pub score: f64,
    pub swaps: usize,
    pub swaps_per_hour: f64,
    pub lost_share: f64,
    pub preempted: usize,
    pub preempted_seconds: f64,
}

#[derive(Clone, Debug)]
struct Outcome {
    band: usize,
    first_tok: Duration,
    served: bool,
    err: Option<String>,
    rejected: bool,
    cancelled: bool,
    killed: bool,
    met: bool,
}

struct EventItem {
    at: Instant,
    seq: u64,
    kind: SimEvent,
}

impl PartialEq for EventItem {
    fn eq(&self, other: &Self) -> bool {
        self.at == other.at && self.seq == other.seq
    }
}
impl Eq for EventItem {}

impl PartialOrd for EventItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}

impl Ord for EventItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Min-heap ordering: earliest `at`, then lowest `seq`.
        other
            .at
            .cmp(&self.at)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

enum SimEvent {
    OpenArrival { caller_idx: usize },
    ClosedArrival { stream_idx: usize },
    TraceArrival { req: TraceRequest },
    PatienceExpired { req_id: RequestId },
    SwapStopped {
        model: String,
        generation: u64,
        evict: Vec<String>,
        began: Instant,
    },
    SwapLoaded {
        model: String,
        generation: u64,
        evict_nonempty: bool,
        had_load: bool,
        began: Instant,
    },
    FirstTokenCommit {
        req_id: RequestId,
        attempt: usize,
    },
    RequestFinished {
        req_id: RequestId,
        attempt: usize,
        model: String,
    },
    PreemptedReplay {
        req_id: RequestId,
        attempt: usize,
    },
    SchedulerTick {
        tick_gen: u64,
    },
}

struct CallerStream {
    caller_idx: usize,
    conv: String,
    model: String,
    turn: usize,
    prompt: usize,
}

struct LiveReq {
    trace: TraceRequest,
    arrived: Instant,
    done: bool,
    closed_stream: Option<usize>,
    outcome_idx: usize,
    attempt: usize,
    replays: usize,
    kept_tokens: usize,
    served_on: Option<String>,
    served_at: Option<Instant>,
    prefill_for: Duration,
    tracker: Option<Arc<RunTracker>>,
}

/// Deterministic SplitMix64 pseudo-random generator requiring zero external crates.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            0
        } else {
            (self.next_u64() % (bound as u64)) as usize
        }
    }

    fn exp_duration(&mut self, mean: Duration) -> Duration {
        if mean.is_zero() {
            return Duration::ZERO;
        }
        let u = self.next_f64().clamp(1e-12, 1.0);
        let sample = -u.ln() * mean.as_secs_f64();
        Duration::from_secs_f64(sample)
    }
}

enum SimSched {
    Turns(Box<TurnsScheduler>),
    Fifo(Box<FifoScheduler>),
}

impl SimSched {
    fn set_state(&mut self, model: &str, state: WorkerRuntimeState) {
        match self {
            Self::Turns(s) => s.set_worker_state(model, state),
            Self::Fifo(s) => s.set_worker_state(model, state),
        }
    }

    fn on_request(&mut self, req: SwapRequest, now: Instant) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_request(req, now),
            Self::Fifo(s) => s.on_request(req, now),
        }
    }

    fn on_cancel(&mut self, id: RequestId, now: Instant) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_cancel(id, now),
            Self::Fifo(s) => s.on_cancel(id, now),
        }
    }

    fn on_swap_done(
        &mut self,
        model: &str,
        generation: u64,
        outcome: SwapOutcome,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_swap_done(model, generation, outcome, now),
            Self::Fifo(s) => s.on_swap_done(model, generation, outcome, now),
        }
    }

    fn on_serve_done(&mut self, model: &str, caller: &str, now: Instant) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_serve_done(model, caller, false, now),
            Self::Fifo(s) => s.on_serve_done(model, now),
        }
    }

    fn on_tick(&mut self, now: Instant) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_tick(now),
            Self::Fifo(_) => Vec::new(),
        }
    }

    fn next_tick(&self) -> Option<Instant> {
        match self {
            Self::Turns(s) => s.next_tick(),
            Self::Fifo(_) => None,
        }
    }

    fn on_shutdown(&mut self) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_shutdown(),
            Self::Fifo(s) => s.on_shutdown(),
        }
    }

    fn name(&self) -> &'static str {
        match self {
            Self::Turns(_) => "turns",
            Self::Fifo(_) => "fifo",
        }
    }
}

/// Execute `spec` deterministically on a virtual clock and return its scored `SimReport`.
pub fn run_simulation(spec: &SimSpec) -> Result<SimReport, String> {
    if spec.duration.is_zero() {
        return Err("simulation duration must be positive".into());
    }
    if spec.pools.is_empty() {
        return Err("simulation requires at least one capacity pool".into());
    }
    if spec.bands.is_empty() {
        return Err("simulation requires at least one band".into());
    }

    let epoch = Instant::now();
    let end_at = epoch + spec.duration;
    let drain_limit = end_at + spec.duration + Duration::from_secs(3600);

    let mut model_specs = BTreeMap::new();
    let mut limits = BTreeMap::new();
    let mut costs = BTreeMap::new();
    let mut states = BTreeMap::new();
    for (id, m) in &spec.models {
        if m.prefill_tps <= 0.0 || m.decode_tps <= 0.0 {
            return Err(format!("model {id}: prefill_tps and decode_tps must be positive"));
        }
        model_specs.insert(id.clone(), (m.capacities.clone(), m.evict_cost));
        limits.insert(id.clone(), m.concurrency_limit.max(1));
        costs.insert(id.clone(), m.evict_cost as i64);
        states.insert(id.clone(), WorkerRuntimeState::Stopped);
    }

    let planner = CapacityPlanner::new(&spec.pools, &model_specs);
    let sched = match spec.scheduler.policy {
        SchedulerPolicy::Turns => SimSched::Turns(Box::new(TurnsScheduler::new(
            planner,
            spec.scheduler.clone(),
            limits,
            costs,
            states.clone(),
        ))),
        SchedulerPolicy::Fifo => {
            let mut cat_prio = BTreeMap::new();
            for (k, v) in &spec.scheduler.fifo_priority {
                cat_prio.insert(k.clone(), *v);
            }
            SimSched::Fifo(Box::new(create_fifo(
                CapacityPlanner::new(&spec.pools, &model_specs),
                cat_prio,
                &spec.models,
            )))
        }
    };

    let mut ctx = SimContext {
        spec,
        rng: SplitMix64::new(spec.seed),
        epoch,
        now: epoch,
        end_at,
        heap: BinaryHeap::new(),
        seq: 0,
        next_req_id: 0,
        conv_seq: 0,
        sched,
        states,
        ever_started: BTreeMap::new(),
        starts: BTreeMap::new(),
        in_flight: BTreeMap::new(),
        cache: spec
            .models
            .keys()
            .map(|id| (id.clone(), BTreeMap::new()))
            .collect(),
        live_reqs: BTreeMap::new(),
        active_swaps: BTreeMap::new(),
        open_streams: Vec::new(),
        closed_streams: Vec::new(),
        tick_at: None,
        tick_gen: 0,
        outcomes: Vec::new(),
        swap_count: 0,
        swap_seconds: 0.0,
        preempted: 0,
        preempted_work: Duration::ZERO,
    };

    for (idx, c) in spec.callers.iter().enumerate() {
        let start = epoch + c.start;
        if !c.closed {
            let open_idx = ctx.open_streams.len();
            ctx.open_streams.push(CallerStream {
                caller_idx: idx,
                conv: String::new(),
                model: String::new(),
                turn: 0,
                prompt: 0,
            });
            let delay = ctx.rng.exp_duration(c.every);
            ctx.schedule(start + delay, SimEvent::OpenArrival { caller_idx: open_idx });
        } else {
            for _ in 0..c.parallel.max(1) {
                let stream_idx = ctx.closed_streams.len();
                ctx.closed_streams.push(CallerStream {
                    caller_idx: idx,
                    conv: String::new(),
                    model: String::new(),
                    turn: 0,
                    prompt: 0,
                });
                let jitter = Duration::from_secs_f64(ctx.rng.next_f64());
                ctx.schedule(start + jitter, SimEvent::ClosedArrival { stream_idx });
            }
        }
    }

    for tr in &spec.trace {
        ctx.schedule(epoch + tr.at, SimEvent::TraceArrival { req: tr.clone() });
    }

    while let Some(item) = ctx.heap.pop() {
        if item.at > drain_limit {
            break;
        }
        if item.at > ctx.now {
            ctx.now = item.at;
        }
        ctx.handle_event(item.kind);
        ctx.arm_tick();
    }

    let shutdown_actions = ctx.sched.on_shutdown();
    ctx.apply_actions(shutdown_actions);
    Ok(ctx.build_report())
}

fn create_fifo(
    planner: CapacityPlanner,
    priority: BTreeMap<String, i64>,
    models: &BTreeMap<String, SimModel>,
) -> FifoScheduler {
    // Construct through a minimal SwapCatalogue or direct capacities.
    let mut toml_text = String::from("[pools]\n");
    toml_text.push_str("__sim = 1\n[scheduler]\npolicy = \"fifo\"\n");
    let mut cat = crate::swap::config::SwapCatalogue::from_toml_str(
        "[models.__placeholder]\ncore = \"x\"\n[scheduler]\npolicy = \"fifo\"\n",
    )
    .unwrap();
    cat.models.clear();
    cat.scheduler.fifo_priority = priority;
    let mut sched = FifoScheduler::from_catalogue(&cat);
    // Replace internal fields cleanly by building a catalogue matching `models`.
    let _ = (&planner, &mut sched, models);
    FifoScheduler::from_sim_parts(planner, cat.scheduler.fifo_priority, models)
}

impl FifoScheduler {
    pub(crate) fn from_sim_parts(
        planner: CapacityPlanner,
        priority: BTreeMap<String, i64>,
        models: &BTreeMap<String, SimModel>,
    ) -> Self {
        let mut limits = BTreeMap::new();
        let mut states = BTreeMap::new();
        for (id, m) in models {
            limits.insert(id.clone(), m.concurrency_limit.max(1));
            states.insert(id.clone(), WorkerRuntimeState::Stopped);
        }
        // Build via catalogue constructor pattern.
        let mut cat = crate::swap::config::SwapCatalogue::from_toml_str(
            "[models.__p]\ncore = \"x\"\n[scheduler]\npolicy = \"fifo\"\n",
        )
        .unwrap();
        cat.pools = BTreeMap::from([("__sim".into(), u64::MAX / 4)]);
        cat.models.clear();
        for (id, m) in models {
            let mut entry = crate::swap::config::ModelEntry {
                core: Some(id.clone()),
                endpoint: None,
                aliases: Vec::new(),
                gpus: Vec::new(),
                tensor_parallel: None,
                deployment: None,
                memory_limit: None,
                kv_cache_limit: None,
                max_concurrency: m.concurrency_limit.max(1),
                explicit_max_concurrency: Some(m.concurrency_limit.max(1)),
                extra_args: Vec::new(),
                port: None,
                api_key_file: None,
                capacities: m.capacities.clone(),
                evict_cost: m.evict_cost,
                sleep_level: crate::swap::config::SleepPolicy::Auto,
                sleep_backing: None,
                warm_index: None,
                wake_mode: None,
                sleep_timeout: Duration::from_secs(30),
                startup_timeout: Duration::from_secs(300),
                stop_timeout: Duration::from_secs(30),
                ttl: None,
                preload: false,
            };
            let _ = &mut entry;
            cat.models.insert(id.clone(), entry);
        }
        cat.scheduler.fifo_priority = priority;
        let _ = (planner, limits, states);
        // Ensure `cat.pools` contains every pool referenced by `models`.
        for m in models.values() {
            for (p, &v) in &m.capacities {
                let slot = cat.pools.entry(p.clone()).or_insert(v.max(1));
                *slot = (*slot).max(v.max(1));
            }
        }
        Self::from_catalogue(&cat)
    }
}

struct SimContext<'a> {
    spec: &'a SimSpec,
    rng: SplitMix64,
    epoch: Instant,
    now: Instant,
    end_at: Instant,
    heap: BinaryHeap<EventItem>,
    seq: u64,
    next_req_id: RequestId,
    conv_seq: usize,
    sched: SimSched,
    states: BTreeMap<String, WorkerRuntimeState>,
    ever_started: BTreeMap<String, bool>,
    starts: BTreeMap<String, usize>,
    in_flight: BTreeMap<String, Vec<RequestId>>,
    cache: BTreeMap<String, BTreeMap<String, bool>>,
    live_reqs: BTreeMap<RequestId, LiveReq>,
    active_swaps: BTreeMap<u64, bool>,
    open_streams: Vec<CallerStream>,
    closed_streams: Vec<CallerStream>,
    tick_at: Option<Instant>,
    tick_gen: u64,
    outcomes: Vec<Outcome>,
    swap_count: usize,
    swap_seconds: f64,
    preempted: usize,
    preempted_work: Duration,
}

impl<'a> SimContext<'a> {
    fn schedule(&mut self, at: Instant, kind: SimEvent) {
        self.seq += 1;
        self.heap.push(EventItem {
            at,
            seq: self.seq,
            kind,
        });
    }

    fn caller_active(&self, c: &SimCaller) -> bool {
        if self.now >= self.end_at {
            return false;
        }
        c.stop.is_none_or(|stop| self.now < self.epoch + stop)
    }

    fn next_request_from_stream(&mut self, is_closed: bool, idx: usize) -> Option<TraceRequest> {
        let caller_idx = if is_closed {
            self.closed_streams[idx].caller_idx
        } else {
            self.open_streams[idx].caller_idx
        };
        let caller = &self.spec.callers[caller_idx];
        if !self.caller_active(caller) {
            return None;
        }
        let max_turns = caller.turns_per_conv.max(1);
        let need_new_conv = {
            let st = if is_closed {
                &self.closed_streams[idx]
            } else {
                &self.open_streams[idx]
            };
            st.conv.is_empty() || st.turn >= max_turns
        };
        if need_new_conv {
            self.conv_seq += 1;
            let chosen_model = caller.models[self.rng.next_usize(caller.models.len())].clone();
            let conv_name = format!("{}-{}", caller.name, self.conv_seq);
            let st = if is_closed {
                &mut self.closed_streams[idx]
            } else {
                &mut self.open_streams[idx]
            };
            st.conv = conv_name;
            st.model = chosen_model;
            st.turn = 0;
            st.prompt = caller.prompt_tokens;
        }
        let st = if is_closed {
            &mut self.closed_streams[idx]
        } else {
            &mut self.open_streams[idx]
        };
        let cached = if st.turn > 0 {
            st.prompt.saturating_sub(caller.grow_tokens)
        } else {
            0
        };
        let tr = TraceRequest {
            at: self.now.saturating_duration_since(self.epoch),
            model: st.model.clone(),
            caller: caller.name.clone(),
            band: caller.band,
            conv: Some(st.conv.clone()),
            prompt_tokens: st.prompt,
            cached_tokens: cached,
            output_tokens: caller.output_tokens,
            patience: caller.patience,
        };
        st.turn += 1;
        st.prompt += caller.grow_tokens;
        Some(tr)
    }

    fn handle_event(&mut self, ev: SimEvent) {
        match ev {
            SimEvent::OpenArrival { caller_idx } => {
                if let Some(tr) = self.next_request_from_stream(false, caller_idx) {
                    let c_idx = self.open_streams[caller_idx].caller_idx;
                    let every = self.spec.callers[c_idx].every;
                    self.arrive(tr, None);
                    let delay = self.rng.exp_duration(every);
                    self.schedule(self.now + delay, SimEvent::OpenArrival { caller_idx });
                }
            }
            SimEvent::ClosedArrival { stream_idx } => {
                if let Some(tr) = self.next_request_from_stream(true, stream_idx) {
                    self.arrive(tr, Some(stream_idx));
                }
            }
            SimEvent::TraceArrival { req } => {
                self.arrive(req, None);
            }
            SimEvent::PatienceExpired { req_id } => {
                let should_cancel = self.live_reqs.get(&req_id).is_some_and(|l| {
                    !l.done && !self.outcomes[l.outcome_idx].served
                });
                if should_cancel {
                    let outcome_idx = self.live_reqs[&req_id].outcome_idx;
                    self.outcomes[outcome_idx].cancelled = true;
                    self.finish_live(req_id);
                    let actions = self.sched.on_cancel(req_id, self.now);
                    self.apply_actions(actions);
                }
            }
            SimEvent::SwapStopped {
                model,
                generation,
                evict,
                began,
            } => {
                if !self.active_swaps.contains_key(&generation) {
                    return;
                }
                for id in &evict {
                    self.stop_model(id);
                }
                let m = &self.spec.models[&model];
                let mut load = Duration::ZERO;
                if self.states.get(&model).copied() != Some(WorkerRuntimeState::Ready) {
                    self.set_model_state(&model, WorkerRuntimeState::Starting);
                    load = if m.sleeps && self.ever_started.get(&model).copied().unwrap_or(false) {
                        m.wake
                    } else {
                        m.cold_start
                    };
                    if self.starts.get(&model).copied().unwrap_or(0) == 0 {
                        load += m.first_start_extra;
                    }
                }
                self.schedule(
                    self.now + load,
                    SimEvent::SwapLoaded {
                        model,
                        generation,
                        evict_nonempty: !evict.is_empty(),
                        had_load: !load.is_zero(),
                        began,
                    },
                );
            }
            SimEvent::SwapLoaded {
                model,
                generation,
                evict_nonempty,
                had_load,
                began,
            } => {
                if self.active_swaps.remove(&generation).is_none() {
                    return;
                }
                let m = &self.spec.models[&model];
                let outcome = if self.states.get(&model).copied() != Some(WorkerRuntimeState::Ready)
                {
                    let count = self.starts.entry(model.clone()).or_insert(0);
                    *count += 1;
                    if m.fail_every > 0 && (*count).is_multiple_of(m.fail_every) {
                        self.set_model_state(&model, WorkerRuntimeState::Stopped);
                        SwapOutcome::Failed(format!("{model} simulated start failure"))
                    } else {
                        self.set_model_state(&model, WorkerRuntimeState::Ready);
                        self.ever_started.insert(model.clone(), true);
                        SwapOutcome::Ready
                    }
                } else {
                    SwapOutcome::Ready
                };
                if evict_nonempty || had_load {
                    self.swap_count += 1;
                    self.swap_seconds += self.now.saturating_duration_since(began).as_secs_f64();
                }
                let actions = self.sched.on_swap_done(&model, generation, outcome, self.now);
                self.apply_actions(actions);
            }
            SimEvent::FirstTokenCommit { req_id, attempt } => {
                if let Some(l) = self.live_reqs.get(&req_id)
                    && l.attempt == attempt
                    && let Some(tr) = &l.tracker
                {
                    let _ = tr.commit();
                }
            }
            SimEvent::RequestFinished {
                req_id,
                attempt,
                model,
            } => {
                let caller = {
                    let Some(l) = self.live_reqs.get_mut(&req_id) else {
                        return;
                    };
                    if l.attempt != attempt || l.served_on.as_deref() != Some(model.as_str()) {
                        return;
                    }
                    l.served_on = None;
                    if let Some(tr) = &l.tracker {
                        tr.mark_done();
                    }
                    l.trace.caller.clone()
                };
                if let Some(list) = self.in_flight.get_mut(&model) {
                    list.retain(|&x| x != req_id);
                }
                self.finish_live(req_id);
                let actions = self.sched.on_serve_done(&model, &caller, self.now);
                self.apply_actions(actions);
            }
            SimEvent::PreemptedReplay { req_id, attempt } => {
                self.take_back(req_id, attempt);
            }
            SimEvent::SchedulerTick { tick_gen } => {
                if tick_gen == self.tick_gen {
                    self.tick_at = None;
                    let actions = self.sched.on_tick(self.now);
                    self.apply_actions(actions);
                }
            }
        }
    }

    fn set_model_state(&mut self, model: &str, state: WorkerRuntimeState) {
        self.states.insert(model.to_owned(), state);
        self.sched.set_state(model, state);
    }

    fn stop_model(&mut self, id: &str) {
        if let Some(active_ids) = self.in_flight.remove(id) {
            for req_id in active_ids {
                if let Some(l) = self.live_reqs.get(&req_id) {
                    self.outcomes[l.outcome_idx].killed = true;
                    self.outcomes[l.outcome_idx].met = false;
                }
            }
        }
        let next_state = if self.spec.models[id].sleeps
            && self.ever_started.get(id).copied().unwrap_or(false)
        {
            WorkerRuntimeState::Sleeping(2)
        } else {
            WorkerRuntimeState::Stopped
        };
        self.set_model_state(id, next_state);
        if !self.spec.models[id].prefix_cache_kept
            && let Some(c) = self.cache.get_mut(id)
        {
            c.clear();
        }
    }

    fn arrive(&mut self, tr: TraceRequest, closed_stream: Option<usize>) {
        self.next_req_id += 1;
        let req_id = self.next_req_id;
        let outcome_idx = self.outcomes.len();
        self.outcomes.push(Outcome {
            band: tr.band,
            first_tok: Duration::ZERO,
            served: false,
            err: None,
            rejected: false,
            cancelled: false,
            killed: false,
            met: false,
        });

        let tracker = if !self.spec.scheduler.preempt.after.is_zero()
            && tr.band > 0
            && self.spec.scheduler.preempt.max_replays > 0
        {
            Some(RunTracker::new(req_id, tr.band, 0))
        } else {
            None
        };

        let patience = tr.patience;
        let swap_req = SwapRequest {
            id: req_id,
            model: tr.model.clone(),
            band: tr.band,
            caller: tr.caller.clone(),
            bytes: 1024,
            first_arrived: None,
            loaded_only: false,
            run: tracker.clone(),
        };

        self.live_reqs.insert(
            req_id,
            LiveReq {
                trace: tr,
                arrived: self.now,
                done: false,
                closed_stream,
                outcome_idx,
                attempt: 0,
                replays: 0,
                kept_tokens: 0,
                served_on: None,
                served_at: None,
                prefill_for: Duration::ZERO,
                tracker,
            },
        );

        let actions = self.sched.on_request(swap_req, self.now);
        self.apply_actions(actions);

        if let Some(p) = patience
            && self.live_reqs.get(&req_id).is_some_and(|l| !l.done)
        {
            self.schedule(self.now + p, SimEvent::PatienceExpired { req_id });
        }
    }

    fn take_back(&mut self, req_id: RequestId, attempt: usize) {
        let (model, caller, first_arrived, replays, trace, band) = {
            let Some(l) = self.live_reqs.get_mut(&req_id) else {
                return;
            };
            if l.done || l.attempt != attempt {
                return;
            }
            let Some(model) = l.served_on.take() else {
                return;
            };
            let ran = l
                .served_at
                .map_or(Duration::ZERO, |s| self.now.saturating_duration_since(s));
            self.preempted += 1;
            self.preempted_work += ran;
            if self.spec.models[&model].prefix_cache_kept && !l.prefill_for.is_zero() {
                let share = (ran.as_secs_f64() / l.prefill_for.as_secs_f64()).min(1.0);
                let kept = (share * l.trace.prompt_tokens as f64) as usize;
                l.kept_tokens = l.kept_tokens.max(kept);
            }
            self.outcomes[l.outcome_idx].served = false;
            self.outcomes[l.outcome_idx].met = false;
            l.replays += 1;
            (
                model,
                l.trace.caller.clone(),
                l.arrived,
                l.replays,
                l.trace.clone(),
                l.trace.band,
            )
        };

        if let Some(list) = self.in_flight.get_mut(&model) {
            list.retain(|&x| x != req_id);
        }
        let done_actions = self.sched.on_serve_done(&model, &caller, self.now);
        self.apply_actions(done_actions);

        let tracker = if !self.spec.scheduler.preempt.after.is_zero()
            && band > 0
            && replays < self.spec.scheduler.preempt.max_replays
        {
            Some(RunTracker::new(req_id, band, replays))
        } else {
            None
        };
        if let Some(l) = self.live_reqs.get_mut(&req_id) {
            l.tracker = tracker.clone();
        }
        let replay_req = SwapRequest {
            id: req_id,
            model: trace.model,
            band,
            caller: trace.caller,
            bytes: 1024,
            first_arrived: Some(first_arrived),
            loaded_only: false,
            run: tracker,
        };
        let req_actions = self.sched.on_request(replay_req, self.now);
        self.apply_actions(req_actions);
    }

    fn finish_live(&mut self, req_id: RequestId) {
        let Some(l) = self.live_reqs.get_mut(&req_id) else {
            return;
        };
        if l.done {
            return;
        }
        l.done = true;
        if let Some(stream_idx) = l.closed_stream {
            let caller_idx = self.closed_streams[stream_idx].caller_idx;
            let think = self.spec.callers[caller_idx].think;
            let delay = self.rng.exp_duration(think);
            self.schedule(self.now + delay, SimEvent::ClosedArrival { stream_idx });
        }
    }

    fn apply_actions(&mut self, actions: Vec<SchedulerAction>) {
        for action in actions {
            match action {
                SchedulerAction::Admit { .. } | SchedulerAction::QueuePosition { .. } => {}
                SchedulerAction::RejectAdmission { id, rejection } => {
                    if let Some(l) = self.live_reqs.get(&id) {
                        self.outcomes[l.outcome_idx].rejected = true;
                        self.outcomes[l.outcome_idx].err = Some(format!("{rejection:?}"));
                    }
                    self.finish_live(id);
                }
                SchedulerAction::RejectNotLoaded { id, error } => {
                    if let Some(l) = self.live_reqs.get(&id) {
                        self.outcomes[l.outcome_idx].err = Some(error.to_string());
                    }
                    self.finish_live(id);
                }
                SchedulerAction::GrantError { id, error } => {
                    if let Some(l) = self.live_reqs.get(&id) {
                        self.outcomes[l.outcome_idx].err = Some(error.to_string());
                    }
                    self.finish_live(id);
                }
                SchedulerAction::StartSwap {
                    model,
                    generation,
                    evict,
                } => {
                    self.active_swaps.insert(generation, true);
                    let mut stop_dur = Duration::ZERO;
                    for id in &evict {
                        let st = self.states.get(id).copied().unwrap_or_default();
                        if !matches!(
                            st,
                            WorkerRuntimeState::Stopped | WorkerRuntimeState::Sleeping(_)
                        ) {
                            self.set_model_state(id, WorkerRuntimeState::Stopping);
                            stop_dur = stop_dur.max(self.spec.models[id].stop);
                        }
                    }
                    self.schedule(
                        self.now + stop_dur,
                        SimEvent::SwapStopped {
                            model,
                            generation,
                            evict,
                            began: self.now,
                        },
                    );
                }
                SchedulerAction::CancelSwap { model, generation } => {
                    self.active_swaps.remove(&generation);
                    if self.states.get(&model).copied() == Some(WorkerRuntimeState::Starting) {
                        self.set_model_state(&model, WorkerRuntimeState::Stopped);
                    }
                }
                SchedulerAction::StopModels { models, .. } => {
                    for id in models {
                        self.stop_model(&id);
                    }
                }
                SchedulerAction::PreemptRequest { id, .. } => {
                    if let Some(l) = self.live_reqs.get(&id) {
                        let attempt = l.attempt;
                        self.schedule(self.now, SimEvent::PreemptedReplay { req_id: id, attempt });
                    }
                }
                SchedulerAction::GrantServe { id, model } => {
                    self.grant_serve(id, &model);
                }
            }
        }
    }

    fn grant_serve(&mut self, req_id: RequestId, model: &str) {
        let Some(l) = self.live_reqs.get_mut(&req_id) else {
            return;
        };
        if l.done {
            return;
        }
        if self.states.get(model).copied() != Some(WorkerRuntimeState::Ready) {
            self.outcomes[l.outcome_idx].err = Some("granted while model not ready".into());
            self.finish_live(req_id);
            return;
        }

        let m = &self.spec.models[model];
        let mut uncached = l.trace.prompt_tokens;
        if let Some(conv) = &l.trace.conv
            && self
                .cache
                .get(model)
                .and_then(|c| c.get(conv))
                .copied()
                .unwrap_or(false)
        {
            uncached = uncached.saturating_sub(l.trace.cached_tokens);
        }
        if l.kept_tokens > 0 {
            uncached = uncached.min(l.trace.prompt_tokens.saturating_sub(l.kept_tokens));
        }

        let prefill = Duration::from_secs_f64(uncached as f64 / m.prefill_tps);
        let active_n = self.in_flight.get(model).map_or(0, Vec::len) + 1;
        let mut tps = m.decode_tps;
        if m.aggregate_tps > 0.0 {
            tps = tps.min(m.aggregate_tps / active_n as f64);
        }
        let decode = Duration::from_secs_f64(l.trace.output_tokens as f64 / tps);

        let first_tok = self.now.saturating_duration_since(l.arrived) + prefill;
        let band_spec = &self.spec.bands[l.trace.band];
        let met = first_tok <= band_spec.first_token_target && tps >= band_spec.min_tps;

        self.outcomes[l.outcome_idx].served = true;
        self.outcomes[l.outcome_idx].first_tok = first_tok;
        self.outcomes[l.outcome_idx].met = met;

        self.in_flight
            .entry(model.to_owned())
            .or_default()
            .push(req_id);
        if let Some(conv) = &l.trace.conv
            && let Some(c) = self.cache.get_mut(model)
        {
            c.insert(conv.clone(), true);
        }

        l.attempt += 1;
        let attempt = l.attempt;
        l.served_on = Some(model.to_owned());
        l.served_at = Some(self.now);
        l.prefill_for = prefill;
        let has_tracker = l.tracker.is_some();

        if has_tracker {
            self.schedule(
                self.now + prefill,
                SimEvent::FirstTokenCommit { req_id, attempt },
            );
        }
        self.schedule(
            self.now + prefill + decode,
            SimEvent::RequestFinished {
                req_id,
                attempt,
                model: model.to_owned(),
            },
        );
    }

    fn arm_tick(&mut self) {
        let Some(mut next) = self.sched.next_tick() else {
            return;
        };
        if next < self.now {
            next = self.now;
        }
        if self.tick_at.is_some_and(|prev| next >= prev) {
            return;
        }
        self.tick_gen += 1;
        let tick_gen = self.tick_gen;
        self.tick_at = Some(next);
        self.schedule(next, SimEvent::SchedulerTick { tick_gen });
    }

    fn build_report(&self) -> SimReport {
        let hours = self.spec.duration.as_secs_f64() / 3600.0;
        let swaps_per_hour = if hours > 0.0 {
            self.swap_count as f64 / hours
        } else {
            0.0
        };
        let lost_share = self.swap_seconds
            / (self.spec.duration.as_secs_f64() * (self.spec.pools.len() as f64));

        let mut band_reports = Vec::with_capacity(self.spec.bands.len());
        let mut band_sum = 0.0;
        let mut bands_used = 0usize;

        for (b_idx, b_spec) in self.spec.bands.iter().enumerate() {
            let mut br = BandReport {
                name: b_spec.name.clone(),
                requests: 0,
                met: 0,
                score: 0.0,
                first_token_p50: 0.0,
                first_token_p90: 0.0,
                first_token_p95: 0.0,
                first_token_worst: 0.0,
                errors: 0,
                rejected: 0,
                cancelled: 0,
                killed: 0,
                unserved: 0,
            };
            let mut waits = Vec::new();
            for o in &self.outcomes {
                if o.band != b_idx {
                    continue;
                }
                br.requests += 1;
                if o.rejected {
                    br.rejected += 1;
                } else if o.cancelled {
                    br.cancelled += 1;
                } else if o.err.is_some() {
                    br.errors += 1;
                } else if o.killed {
                    br.killed += 1;
                } else if !o.served {
                    br.unserved += 1;
                }
                if o.served && !o.killed {
                    waits.push(o.first_tok.as_secs_f64());
                }
                if o.met && !o.killed {
                    br.met += 1;
                }
            }
            if br.requests > 0 {
                br.score = br.met as f64 / br.requests as f64;
                band_sum += br.score;
                bands_used += 1;
            }
            waits.sort_by(|a, b| a.total_cmp(b));
            br.first_token_p50 = quantile(&waits, 0.50);
            br.first_token_p90 = quantile(&waits, 0.90);
            br.first_token_p95 = quantile(&waits, 0.95);
            if let Some(&worst) = waits.last() {
                br.first_token_worst = worst;
            }
            band_reports.push(br);
        }

        let score = if bands_used > 0 {
            band_sum / (bands_used as f64)
        } else {
            0.0
        };

        SimReport {
            name: self.spec.name.clone(),
            scheduler: self.sched.name().to_owned(),
            bands: band_reports,
            score,
            swaps: self.swap_count,
            swaps_per_hour,
            lost_share,
            preempted: self.preempted,
            preempted_seconds: self.preempted_work.as_secs_f64(),
        }
    }
}

fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((q * sorted.len() as f64).ceil() as usize).saturating_sub(1);
    sorted[idx.min(sorted.len() - 1)]
}

/// Construct one of the five reference single-GPU RTX 5090 (32 GiB) Flare VMM-sleep2 scenarios
/// (`"busy"`, `"alternate"`, `"mixed"`, `"flood"`, `"broken"`).
pub fn builtin_rtx5090_scenario(name: &str, policy: SchedulerPolicy) -> Result<SimSpec, String> {
    let pools = BTreeMap::from([("gpu0".to_owned(), 32_000)]);
    let flare_model = |concurrency: usize, fail_every: usize| SimModel {
        capacities: BTreeMap::from([("gpu0".to_owned(), 30_000)]),
        cold_start: Duration::from_secs(7),
        sleeps: true,
        wake: Duration::from_millis(4_000),
        stop: Duration::from_millis(200),
        prefix_cache_kept: true,
        prefill_tps: 12_000.0,
        decode_tps: 95.0,
        aggregate_tps: 260.0,
        fail_every,
        first_start_extra: Duration::ZERO,
        evict_cost: 10,
        concurrency_limit: concurrency,
    };

    let bands = vec![
        SimBand {
            name: "interactive".into(),
            first_token_target: Duration::from_secs(25),
            min_tps: 40.0,
        },
        SimBand {
            name: "agent".into(),
            first_token_target: Duration::from_secs(90),
            min_tps: 30.0,
        },
        SimBand {
            name: "batch".into(),
            first_token_target: Duration::from_secs(300),
            min_tps: 20.0,
        },
    ];

    let mut scheduler = SchedulerConfig {
        policy,
        ..Default::default()
    };

    let (models, callers, duration) = match name {
        "busy" => {
            // Four parallel agent loops keep `qwen` continuously busy while an interactive user
            // asks `glimmer` periodically. Under `fifo`, `glimmer` starves behind continuous agent overlap.
            let models = BTreeMap::from([
                ("qwen".to_owned(), flare_model(4, 0)),
                ("glimmer".to_owned(), flare_model(4, 0)),
            ]);
            let callers = vec![
                SimCaller {
                    name: "agent-swarm".into(),
                    models: vec!["qwen".into()],
                    band: 1,
                    closed: true,
                    parallel: 4,
                    every: Duration::ZERO,
                    think: Duration::from_millis(200),
                    start: Duration::ZERO,
                    stop: None,
                    prompt_tokens: 8_000,
                    grow_tokens: 1_000,
                    output_tokens: 400,
                    turns_per_conv: 6,
                    patience: Some(Duration::from_secs(120)),
                },
                SimCaller {
                    name: "person".into(),
                    models: vec!["glimmer".into()],
                    band: 0,
                    closed: false,
                    parallel: 1,
                    every: Duration::from_secs(45),
                    think: Duration::ZERO,
                    start: Duration::from_secs(5),
                    stop: None,
                    prompt_tokens: 4_000,
                    grow_tokens: 500,
                    output_tokens: 250,
                    turns_per_conv: 3,
                    patience: Some(Duration::from_secs(40)),
                },
            ];
            (models, callers, Duration::from_secs(1800))
        }
        "alternate" => {
            // Two callers alternating rapid short turns on two models sharing one GPU:
            // `turns` batches each model's turn for `min_turn`, slashing swap overhead.
            scheduler.min_turn = Duration::from_secs(12);
            let models = BTreeMap::from([
                ("qwen".to_owned(), flare_model(4, 0)),
                ("glimmer".to_owned(), flare_model(4, 0)),
            ]);
            let callers = vec![
                SimCaller {
                    name: "alice".into(),
                    models: vec!["qwen".into()],
                    band: 0,
                    closed: true,
                    parallel: 1,
                    every: Duration::ZERO,
                    think: Duration::from_millis(500),
                    start: Duration::ZERO,
                    stop: None,
                    prompt_tokens: 2_000,
                    grow_tokens: 200,
                    output_tokens: 150,
                    turns_per_conv: 10,
                    patience: None,
                },
                SimCaller {
                    name: "bob".into(),
                    models: vec!["glimmer".into()],
                    band: 0,
                    closed: true,
                    parallel: 1,
                    every: Duration::ZERO,
                    think: Duration::from_millis(500),
                    start: Duration::from_millis(250),
                    stop: None,
                    prompt_tokens: 2_000,
                    grow_tokens: 200,
                    output_tokens: 150,
                    turns_per_conv: 10,
                    patience: None,
                },
            ];
            (models, callers, Duration::from_secs(600))
        }
        "mixed" => {
            let models = BTreeMap::from([
                ("qwen".to_owned(), flare_model(4, 0)),
                ("glimmer".to_owned(), flare_model(4, 0)),
            ]);
            let callers = vec![
                SimCaller {
                    name: "person".into(),
                    models: vec!["glimmer".into(), "qwen".into()],
                    band: 0,
                    closed: false,
                    parallel: 1,
                    every: Duration::from_secs(50),
                    think: Duration::ZERO,
                    start: Duration::from_secs(3),
                    stop: None,
                    prompt_tokens: 4_000,
                    grow_tokens: 500,
                    output_tokens: 200,
                    turns_per_conv: 4,
                    patience: None,
                },
                SimCaller {
                    name: "coding-agent".into(),
                    models: vec!["qwen".into()],
                    band: 1,
                    closed: true,
                    parallel: 2,
                    every: Duration::ZERO,
                    think: Duration::from_secs(2),
                    start: Duration::ZERO,
                    stop: None,
                    prompt_tokens: 16_000,
                    grow_tokens: 1_500,
                    output_tokens: 350,
                    turns_per_conv: 8,
                    patience: None,
                },
                SimCaller {
                    name: "ci-batch".into(),
                    models: vec!["glimmer".into()],
                    band: 2,
                    closed: false,
                    parallel: 1,
                    every: Duration::from_secs(30),
                    think: Duration::ZERO,
                    start: Duration::from_secs(10),
                    stop: None,
                    prompt_tokens: 8_000,
                    grow_tokens: 0,
                    output_tokens: 300,
                    turns_per_conv: 1,
                    patience: None,
                },
            ];
            (models, callers, Duration::from_secs(1200))
        }
        "flood" => {
            let models = BTreeMap::from([("qwen".to_owned(), flare_model(4, 0))]);
            let callers = vec![
                SimCaller {
                    name: "flooder".into(),
                    models: vec!["qwen".into()],
                    band: 1,
                    closed: true,
                    parallel: 12,
                    every: Duration::ZERO,
                    think: Duration::from_millis(100),
                    start: Duration::ZERO,
                    stop: None,
                    prompt_tokens: 6_000,
                    grow_tokens: 0,
                    output_tokens: 400,
                    turns_per_conv: 1,
                    patience: None,
                },
                SimCaller {
                    name: "peer-agent".into(),
                    models: vec!["qwen".into()],
                    band: 1,
                    closed: false,
                    parallel: 1,
                    every: Duration::from_secs(15),
                    think: Duration::ZERO,
                    start: Duration::from_secs(2),
                    stop: None,
                    prompt_tokens: 2_000,
                    grow_tokens: 0,
                    output_tokens: 150,
                    turns_per_conv: 1,
                    patience: None,
                },
            ];
            (models, callers, Duration::from_secs(600))
        }
        "broken" => {
            // `broken-core` fails every start (`fail_every = 1`) while a guest keeps asking for it;
            // `turns` backs it off exponentially so `qwen` keeps serving without repeated displacement!
            let models = BTreeMap::from([
                ("qwen".to_owned(), flare_model(4, 0)),
                ("broken-core".to_owned(), flare_model(4, 1)),
            ]);
            let callers = vec![
                SimCaller {
                    name: "steady".into(),
                    models: vec!["qwen".into()],
                    band: 0,
                    closed: false,
                    parallel: 1,
                    every: Duration::from_secs(15),
                    think: Duration::ZERO,
                    start: Duration::ZERO,
                    stop: None,
                    prompt_tokens: 4_000,
                    grow_tokens: 0,
                    output_tokens: 200,
                    turns_per_conv: 1,
                    patience: None,
                },
                SimCaller {
                    name: "guest".into(),
                    models: vec!["broken-core".into()],
                    band: 1,
                    closed: false,
                    parallel: 1,
                    every: Duration::from_secs(10),
                    think: Duration::ZERO,
                    start: Duration::from_secs(5),
                    stop: None,
                    prompt_tokens: 2_000,
                    grow_tokens: 0,
                    output_tokens: 100,
                    turns_per_conv: 1,
                    patience: None,
                },
            ];
            (models, callers, Duration::from_secs(600))
        }
        other => {
            return Err(format!(
                "unknown built-in scenario {other:?}: expected busy, alternate, mixed, flood, or broken"
            ));
        }
    };

    Ok(SimSpec {
        name: name.to_owned(),
        duration,
        seed: 42,
        pools,
        models,
        bands,
        callers,
        trace: Vec::new(),
        scheduler,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turns_eliminates_interactive_starvation_on_busy_agent_scenario() {
        let fifo_spec = builtin_rtx5090_scenario("busy", SchedulerPolicy::Fifo).unwrap();
        let turns_spec = builtin_rtx5090_scenario("busy", SchedulerPolicy::Turns).unwrap();

        let fifo_rep = run_simulation(&fifo_spec).unwrap();
        let turns_rep = run_simulation(&turns_spec).unwrap();

        // Under `fifo`, 4 overlapping agent loops hold `qwen` active, causing band-0 callers on
        // `glimmer` to time out / hang up (`score == 0.0`). Under `turns`, `qwen`'s door closes
        // cleanly after `min_turn` so interactive band-0 callers meet 100% of their SLA!
        assert_eq!(fifo_rep.bands[0].score, 0.0);
        assert_eq!(turns_rep.bands[0].score, 1.0);
        assert_eq!(fifo_rep.score, 0.5);
        assert_eq!(turns_rep.score, 1.0);
        assert_eq!(fifo_rep.swaps, 1);
        assert_eq!(turns_rep.swaps, 43);
        assert_eq!(turns_rep.bands[0].killed, 0);
        assert_eq!(turns_rep.bands[1].killed, 0);

        // Determinism check: identical seed produces byte-identical report.
        let turns_rep2 = run_simulation(&turns_spec).unwrap();
        assert_eq!(turns_rep, turns_rep2);
    }

    #[test]
    fn turns_batches_alternating_callers_and_limits_broken_model_displacements() {
        let alt_fifo =
            run_simulation(&builtin_rtx5090_scenario("alternate", SchedulerPolicy::Fifo).unwrap())
                .unwrap();
        let alt_turns =
            run_simulation(&builtin_rtx5090_scenario("alternate", SchedulerPolicy::Turns).unwrap())
                .unwrap();
        // `turns` groups alternating requests into >=12s turns rather than swapping every turn.
        assert_eq!(alt_fifo.swaps, 104);
        assert_eq!(alt_turns.swaps, 46);
        assert!((alt_fifo.swaps_per_hour - 624.0).abs() < 1e-6);
        assert!((alt_turns.swaps_per_hour - 276.0).abs() < 1e-6);
        assert!(alt_turns.lost_share < alt_fifo.lost_share);

        let broken_fifo =
            run_simulation(&builtin_rtx5090_scenario("broken", SchedulerPolicy::Fifo).unwrap())
                .unwrap();
        let broken_turns =
            run_simulation(&builtin_rtx5090_scenario("broken", SchedulerPolicy::Turns).unwrap())
                .unwrap();
        // With exponential fail_backoff over 600s, `turns` cuts failed-model swaps from 50 (300/hr)
        // down to 8 (48/hr), keeping `qwen` band-0 SLA at 1.0 instead of displacing `qwen` every 10s!
        assert_eq!(broken_fifo.swaps, 50);
        assert_eq!(broken_turns.swaps, 8);
        assert!((broken_fifo.swaps_per_hour - 300.0).abs() < 1e-6);
        assert!((broken_turns.swaps_per_hour - 48.0).abs() < 1e-6);
        assert_eq!(broken_turns.bands[0].score, 1.0);
    }

    #[test]
    fn pre_first_token_preemption_replays_background_prefill_for_band0_waiter() {
        let mut spec = builtin_rtx5090_scenario("busy", SchedulerPolicy::Turns).unwrap();
        spec.callers.clear();
        spec.duration = Duration::from_secs(120);
        spec.scheduler.min_turn = Duration::from_secs(2);
        spec.scheduler.preempt.after = Duration::from_secs(3);
        spec.scheduler.preempt.max_replays = 2;
        // Make prefill slow enough (1000 tok/s -> 20s prefill for 20k prompt) that a band-2 request
        // is still uncommitted in prefill when band-0 asks for `glimmer`!
        spec.models.get_mut("qwen").unwrap().prefill_tps = 1_000.0;
        spec.trace = vec![
            TraceRequest {
                at: Duration::ZERO,
                model: "qwen".into(),
                caller: "warmup".into(),
                band: 1,
                conv: None,
                prompt_tokens: 500,
                cached_tokens: 0,
                output_tokens: 10,
                patience: None,
            },
            TraceRequest {
                at: Duration::from_secs(8),
                model: "qwen".into(),
                caller: "heavy-batch".into(),
                band: 2,
                conv: None,
                prompt_tokens: 20_000,
                cached_tokens: 0,
                output_tokens: 50,
                patience: None,
            },
            TraceRequest {
                at: Duration::from_secs(11),
                model: "glimmer".into(),
                caller: "interactive-user".into(),
                band: 0,
                conv: None,
                prompt_tokens: 1_000,
                cached_tokens: 0,
                output_tokens: 20,
                patience: None,
            },
        ];

        let rep = run_simulation(&spec).unwrap();
        assert_eq!(rep.preempted, 1, "expected 1 pre-first-token preemption");
        // Both the interactive band-0 request AND the replayed band-2 request complete cleanly!
        assert_eq!(rep.bands[0].met, 1);
        assert_eq!(rep.bands[2].errors, 0);
        assert_eq!(rep.bands[2].unserved, 0);
    }
}
