// SPDX-License-Identifier: Apache-2.0
//! Pure deterministic turn-based (`TurnsScheduler`) and baseline (`FifoScheduler`) multi-model
//! GPU schedulers.
//!
//! All state transitions execute synchronously on caller-supplied monotonic `Instant` values and
//! emit explicit `SchedulerAction` commands without performing I/O, sleeping threads, or reading
//! system clocks. Both the live `flare swap` HTTP router and the `swapsim` discrete-event
//! simulator drive this exact implementation.

use crate::swap::{
    capacity::CapacityPlanner,
    config::{DisruptionMode, SchedulerConfig, SchedulerPolicy, SwapCatalogue},
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
    sync::{
        Arc,
        atomic::{AtomicU8, Ordering},
    },
    time::{Duration, Instant},
};

/// Monotonic identifier assigned to each inbound request entering the swap scheduler.
pub type RequestId = u64;

/// Fixed backoff applied when a worker's host or endpoint is unreachable (does not double).
pub const MACHINE_AWAY_BACKOFF: Duration = Duration::from_secs(5);
/// Follow-up tick scheduled when a `keep_one_copy` replica's door reopens so sibling swaps
/// re-evaluate without tight-looping at the same instant.
const REOPENED_LOOK: Duration = Duration::from_millis(100);
/// Upper bound on recursive copy-pinning branches in `plan_keeping`.
const MAX_KEEP_TRIES: usize = 32;

/// Observed lifecycle state of a managed worker process or attached endpoint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerRuntimeState {
    #[default]
    Stopped,
    Starting,
    Ready,
    Sleeping(u8),
    Stopping,
}

impl WorkerRuntimeState {
    /// Report whether this state currently occupies capacity in the hardware pools.
    /// Workers in `Stopped` or VMM `Sleeping` have released their unpinned GPU backing.
    pub fn holds_capacity(self) -> bool {
        matches!(self, Self::Starting | Self::Ready | Self::Stopping)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stopped => "stopped",
            Self::Starting => "starting",
            Self::Ready => "ready",
            Self::Sleeping(_) => "sleeping",
            Self::Stopping => "stopping",
        }
    }

    pub fn sleep_level(self) -> Option<u8> {
        match self {
            Self::Sleeping(level) => Some(level),
            _ => None,
        }
    }
}

/// Atomic commit/preempt coordination token shared between the streaming proxy writer and the
/// scheduler for a preemptible request (`band > 0` with `preempt.after > 0`).
#[derive(Debug)]
pub struct RunTracker {
    pub id: RequestId,
    pub band: usize,
    pub replays: usize,
    state: AtomicU8,
}

const RUN_PENDING: u8 = 0;
const RUN_COMMITTED: u8 = 1;
const RUN_PREEMPTED: u8 = 2;
const RUN_DONE: u8 = 3;

impl RunTracker {
    pub fn new(id: RequestId, band: usize, replays: usize) -> Arc<Self> {
        Arc::new(Self {
            id,
            band,
            replays,
            state: AtomicU8::new(RUN_PENDING),
        })
    }

    /// Commit response headers and first payload byte to the client. Returns `false` if the
    /// scheduler has already preempted this attempt.
    pub fn commit(&self) -> bool {
        match self.state.compare_exchange(
            RUN_PENDING,
            RUN_COMMITTED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => true,
            Err(RUN_COMMITTED) => true,
            Err(_) => false,
        }
    }

    /// Attempt to preempt an uncommitted running request. Returns `true` if preemption succeeded
    /// before any non-comment byte was committed to the client.
    pub fn preempt(&self) -> bool {
        self.state
            .compare_exchange(
                RUN_PENDING,
                RUN_PREEMPTED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
    }

    /// Mark the attempt finished once the upstream handler returns.
    pub fn mark_done(&self) {
        let _ = self.state.compare_exchange(
            RUN_PENDING,
            RUN_DONE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        let _ = self.state.compare_exchange(
            RUN_COMMITTED,
            RUN_DONE,
            Ordering::AcqRel,
            Ordering::Acquire,
        );
    }

    pub fn is_preempted(&self) -> bool {
        self.state.load(Ordering::Acquire) == RUN_PREEMPTED
    }

    pub fn status(&self) -> (bool, bool) {
        match self.state.load(Ordering::Acquire) {
            RUN_PENDING => (false, false),
            RUN_COMMITTED => (true, false),
            RUN_PREEMPTED | RUN_DONE => (false, true),
            _ => (false, true),
        }
    }
}

/// Request descriptor submitted to `SwapScheduler::on_request`.
#[derive(Clone, Debug)]
pub struct SwapRequest {
    pub id: RequestId,
    pub model: String,
    pub band: usize,
    pub caller: String,
    pub bytes: u64,
    /// Original arrival instant preserved across swap waiters and preempted replays for queue order.
    pub first_arrived: Option<Instant>,
    /// When `true` (`wake_classes` restriction), never wakes/starts an unloaded model.
    pub loaded_only: bool,
    pub run: Option<Arc<RunTracker>>,
}

/// HTTP 409 error returned when a `loaded_only` (`wake_classes`) request targets an unloaded or
/// closing model.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotLoadedError {
    pub model: String,
}

impl fmt::Display for NotLoadedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "model {} is not loaded, and a request of this class does not start it",
            self.model
        )
    }
}

/// Typed admission failure returned synchronously on `on_request`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AdmissionRejection {
    ModelNotFound(String),
    NotLoaded(NotLoadedError),
}

/// Machine-readable reason code for HTTP 503 scheduler rejections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WaitReason {
    QueueTimeout,
    QueueFull,
    StartFailed,
    ModelUnavailable,
    Restarting,
    Unloaded,
}

impl WaitReason {
    pub fn code(self) -> &'static str {
        match self {
            Self::QueueTimeout => "queue_timeout",
            Self::QueueFull => "queue_full",
            Self::StartFailed => "start_failed",
            Self::ModelUnavailable => "model_unavailable",
            Self::Restarting => "restarting",
            Self::Unloaded => "model_unloaded",
        }
    }
}

/// HTTP 503 wait/start error carrying `Retry-After` guidance.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WaitError {
    pub reason: WaitReason,
    pub model: String,
    pub retry_after: Duration,
    pub detail: Option<String>,
}

impl WaitError {
    pub fn retry_after_header_secs(&self) -> u64 {
        let secs = self.retry_after.as_secs_f64().ceil();
        if !secs.is_finite() || secs <= 1.0 {
            1
        } else {
            secs as u64
        }
    }
}

impl fmt::Display for WaitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.reason {
            WaitReason::QueueFull => {
                write!(f, "too many requests waiting for model {}", self.model)
            }
            WaitReason::StartFailed => match &self.detail {
                Some(d) => write!(f, "model {} failed to start recently: {d}", self.model),
                None => write!(f, "model {} failed to start recently", self.model),
            },
            WaitReason::ModelUnavailable => match &self.detail {
                Some(d) => write!(f, "model {} is unavailable: {d}", self.model),
                None => write!(f, "model {} is unavailable", self.model),
            },
            WaitReason::Restarting => write!(f, "swap router is shutting down; retry shortly"),
            WaitReason::Unloaded => write!(f, "model {} was unloaded", self.model),
            WaitReason::QueueTimeout => {
                write!(f, "model {} did not get its turn in time", self.model)
            }
        }
    }
}

/// Outcome of an asynchronous swap execution reported back to `on_swap_done`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SwapOutcome {
    Ready,
    /// Evicted worker was still draining active work; re-queue waiters preserving arrival times.
    Busy,
    /// Worker machine/endpoint could not be reached (`5 s` fixed `model_unavailable` backoff).
    MachineAway(String),
    /// Worker failed to start or wake (exponential `start_failed` backoff).
    Failed(String),
}

/// Deterministic side-effect command emitted by the scheduler state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchedulerAction {
    Admit {
        id: RequestId,
    },
    RejectAdmission {
        id: RequestId,
        rejection: AdmissionRejection,
    },
    RejectNotLoaded {
        id: RequestId,
        error: NotLoadedError,
    },
    QueuePosition {
        id: RequestId,
        position: usize,
    },
    GrantServe {
        id: RequestId,
        model: String,
    },
    GrantError {
        id: RequestId,
        error: WaitError,
    },
    StartSwap {
        model: String,
        generation: u64,
        evict: Vec<String>,
    },
    CancelSwap {
        model: String,
        generation: u64,
    },
    StopModels {
        models: Vec<String>,
        timeout: Duration,
    },
    PreemptRequest {
        id: RequestId,
        model: String,
        band: usize,
        replay: usize,
        for_model: String,
    },
}

/// Cumulative counters tracked by `TurnsScheduler`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TurnsStats {
    pub swaps: u64,
    pub failed_starts: u64,
    pub timeouts: u64,
    pub refused: u64,
    pub quick_releases: u64,
    pub door_closed: Duration,
    pub preempted: u64,
    pub preempted_work: Duration,
}

/// Learned swap durations, active failure backoffs, and cumulative counters carried across reloads.
#[derive(Clone, Debug, Default)]
pub struct LearnedState {
    pub swap_cost: BTreeMap<String, Duration>,
    pub pair_cost: BTreeMap<String, Duration>,
    pub backoff: BTreeMap<String, (Instant, WaitReason, String)>,
    pub failures: BTreeMap<String, u32>,
    pub stats: TurnsStats,
}

/// Live JSON state snapshot returned by `GET /v1/scheduler` and `GET /api/scheduler`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SchedulerReport {
    pub scheduler: String,
    pub bands: usize,
    pub swaps: u64,
    pub failed_starts: u64,
    pub timeouts: u64,
    pub refused: u64,
    pub quick_releases: u64,
    pub door_closed_seconds: f64,
    pub preempted: u64,
    pub preempted_seconds: f64,
    pub models: Vec<ModelReport>,
    pub pairs: Vec<PairReport>,
}

/// Per-model row inside `SchedulerReport`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelReport {
    pub model: String,
    pub state: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sleep_level: Option<u8>,
    pub running: usize,
    pub limit: usize,
    pub waiting: Vec<usize>,
    pub oldest_wait_seconds: f64,
    pub swapping: bool,
    pub swap_cost_seconds: f64,
    pub turn_seconds: f64,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub door_closed_for: String,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub held: bool,
    pub backoff_seconds: f64,
    pub failures: u32,
    pub disruption: String,
}

/// Learned directional swap cost row (`stopping from -> starting to`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PairReport {
    pub from: Vec<String>,
    pub to: String,
    pub swap_cost_seconds: f64,
}

/// Canonical directional swap key: sorted leaving model IDs joined with `'+'`, then `'>'` and `arriving`.
pub fn pair_key(leaving: &[String], arriving: &str) -> String {
    let mut sorted = leaving.to_vec();
    sorted.sort();
    format!("{}>{arriving}", sorted.join("+"))
}

/// Classify a request's priority band and logical caller identity from its authenticated key name,
/// optional forced alias-group band, and HTTP headers.
pub fn classify_request(
    cfg: &SchedulerConfig,
    key_name: Option<&str>,
    forced_band: Option<usize>,
    band_header_value: Option<&str>,
    caller_header_value: Option<&str>,
) -> (usize, String) {
    let key = key_name.unwrap_or("").trim();
    let mut band = if !key.is_empty()
        && let Some(&kb) = cfg.key_bands.get(key)
    {
        kb
    } else {
        cfg.default_band
    };

    if let Some(forced) = forced_band {
        band = forced;
    } else if let Some(raw_class) = band_header_value {
        let normalized = raw_class.trim().to_ascii_lowercase();
        if !normalized.is_empty()
            && let Some(&class_band) = cfg.classes.get(&normalized)
        {
            if cfg.key_bands.is_empty() && key.is_empty() {
                // Unauthenticated local deployment without `key_bands` ceilings: select the
                // declared class band directly.
                band = class_band;
            } else {
                // Multi-tenant `key_bands` deployment: the class header may only lower priority
                // (increase band index), never escalate above the key's ceiling.
                band = band.max(class_band);
            }
        }
    }

    let key_is_trusted_gateway = !key.is_empty() && cfg.key_bands.contains_key(key);
    let mut caller = String::new();
    if key_is_trusted_gateway
        && cfg.caller_header.is_some()
        && let Some(forwarded) = caller_header_value
    {
        caller = forwarded.trim().to_owned();
    }
    if caller.is_empty() {
        caller = key.to_owned();
    }
    (band.min(cfg.band_weights.len().saturating_sub(1)), caller)
}

/// Determine whether a request is restricted to already-loaded models (`wake_classes`).
pub fn is_loaded_only(
    cfg: &SchedulerConfig,
    key_name: Option<&str>,
    any_model_alias_group: bool,
    band_header_value: Option<&str>,
) -> bool {
    if cfg.policy != SchedulerPolicy::Turns || any_model_alias_group {
        return false;
    }
    let Some(key) = key_name.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let Some(allowed_classes) = cfg.wake_classes.get(key) else {
        return false;
    };
    let class = band_header_value.unwrap_or("").trim();
    !allowed_classes
        .iter()
        .any(|c| c.eq_ignore_ascii_case(class))
}

#[derive(Clone, Debug)]
struct QueuedWaiter {
    req: SwapRequest,
    arrived: Instant,
}

impl QueuedWaiter {
    fn order_at(&self) -> Instant {
        match self.req.first_arrived {
            Some(first) if first < self.arrived => first,
            _ => self.arrived,
        }
    }
}

#[derive(Clone, Debug)]
struct ActiveSwap {
    generation: u64,
    evict: Vec<String>,
    waiters: Vec<SwapRequest>,
    began: Instant,
}

#[derive(Clone, Debug)]
struct RunningAttempt {
    tracker: Arc<RunTracker>,
    started: Instant,
}

#[derive(Clone, Debug)]
struct Candidate {
    model: String,
    score: f64,
    oldest: Instant,
    restore: bool,
    band: usize,
    caller: String,
    oldest_person: Option<Instant>,
}

/// Turn-based multi-model GPU scheduler (`scheduler.policy = "turns"`).
pub struct TurnsScheduler {
    planner: CapacityPlanner,
    cfg: SchedulerConfig,
    limits: BTreeMap<String, usize>,
    costs: BTreeMap<String, i64>,
    states: BTreeMap<String, WorkerRuntimeState>,
    active: BTreeMap<String, ActiveSwap>,
    in_flight: BTreeMap<String, usize>,
    queued: BTreeMap<String, Vec<QueuedWaiter>>,
    arrived: BTreeMap<RequestId, Instant>,
    turn_start: BTreeMap<String, Instant>,
    last_active: BTreeMap<String, Instant>,
    swap_cost: BTreeMap<String, Duration>,
    pair_cost: BTreeMap<String, Duration>,
    closed: BTreeMap<String, String>,
    closed_since: BTreeMap<String, Instant>,
    closing: Option<BTreeMap<String, String>>,
    restore: BTreeSet<String>,
    backoff: BTreeMap<String, (Instant, WaitReason, String)>,
    failures: BTreeMap<String, u32>,
    last_caller: BTreeMap<String, String>,
    last_quick: BTreeMap<String, Instant>,
    last_person: BTreeMap<String, Instant>,
    running: BTreeMap<String, Vec<RunningAttempt>>,
    stats: TurnsStats,
    next_tick: Option<Instant>,
    next_generation: u64,
}

impl TurnsScheduler {
    /// Construct a `TurnsScheduler` from a validated `SwapCatalogue`.
    pub fn from_catalogue(catalogue: &SwapCatalogue) -> Self {
        let mut model_specs = BTreeMap::new();
        let mut limits = BTreeMap::new();
        let mut costs = BTreeMap::new();
        let mut states = BTreeMap::new();
        for (id, entry) in &catalogue.models {
            model_specs.insert(id.clone(), (entry.capacities.clone(), entry.evict_cost));
            limits.insert(id.clone(), entry.max_concurrency);
            costs.insert(id.clone(), entry.evict_cost as i64);
            states.insert(id.clone(), WorkerRuntimeState::Stopped);
        }
        let planner = CapacityPlanner::new(&catalogue.pools, &model_specs);
        Self::new(planner, catalogue.scheduler.clone(), limits, costs, states)
    }

    pub fn new(
        planner: CapacityPlanner,
        cfg: SchedulerConfig,
        limits: BTreeMap<String, usize>,
        costs: BTreeMap<String, i64>,
        states: BTreeMap<String, WorkerRuntimeState>,
    ) -> Self {
        let mut swap_cost = BTreeMap::new();
        let mut pair_cost = BTreeMap::new();
        for (k, &d) in &cfg.swap_cost {
            if let Some((from, to)) = k.split_once('>') {
                let leaving: Vec<String> = from.split('+').map(str::to_owned).collect();
                pair_cost.insert(pair_key(&leaving, to), d);
            } else {
                swap_cost.insert(k.clone(), d);
            }
        }
        Self {
            planner,
            cfg,
            limits,
            costs,
            states,
            active: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            queued: BTreeMap::new(),
            arrived: BTreeMap::new(),
            turn_start: BTreeMap::new(),
            last_active: BTreeMap::new(),
            swap_cost,
            pair_cost,
            closed: BTreeMap::new(),
            closed_since: BTreeMap::new(),
            closing: None,
            restore: BTreeSet::new(),
            backoff: BTreeMap::new(),
            failures: BTreeMap::new(),
            last_caller: BTreeMap::new(),
            last_quick: BTreeMap::new(),
            last_person: BTreeMap::new(),
            running: BTreeMap::new(),
            stats: TurnsStats::default(),
            next_tick: None,
            next_generation: 0,
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    /// Synchronize a worker's observed runtime state into the scheduler.
    pub fn set_worker_state(&mut self, model: &str, state: WorkerRuntimeState) {
        if let Some(slot) = self.states.get_mut(model) {
            *slot = state;
        }
    }

    pub fn worker_state(&self, model: &str) -> Option<WorkerRuntimeState> {
        self.states.get(model).copied()
    }

    pub fn last_active(&self, model: &str) -> Option<Instant> {
        self.last_active.get(model).copied()
    }

    pub fn in_flight(&self, model: &str) -> usize {
        self.in_flight.get(model).copied().unwrap_or(0)
    }

    pub fn next_tick(&self) -> Option<Instant> {
        self.next_tick
    }

    pub fn stats(&self, now: Instant) -> TurnsStats {
        let mut st = self.stats;
        for &since in self.closed_since.values() {
            st.door_closed += now.saturating_duration_since(since);
        }
        st
    }

    pub fn swap_cost(&self, model: &str) -> Duration {
        self.swap_cost
            .get(model)
            .copied()
            .unwrap_or(self.cfg.default_swap_cost)
    }

    pub fn swap_cost_from(&self, leaving: &[String], arriving: &str) -> Duration {
        if !leaving.is_empty()
            && let Some(&d) = self.pair_cost.get(&pair_key(leaving, arriving))
        {
            return d;
        }
        self.swap_cost(arriving)
    }

    /// Export learned swap costs, active backoffs, and cumulative counters for a hot reload.
    pub fn learned(&self, now: Instant) -> LearnedState {
        let mut configured_single = BTreeMap::new();
        let mut configured_pair = BTreeMap::new();
        for (k, &d) in &self.cfg.swap_cost {
            if let Some((from, to)) = k.split_once('>') {
                let leaving: Vec<String> = from.split('+').map(str::to_owned).collect();
                configured_pair.insert(pair_key(&leaving, to), d);
            } else {
                configured_single.insert(k.clone(), d);
            }
        }
        let mut out = LearnedState {
            stats: self.stats,
            ..Default::default()
        };
        for (id, &d) in &self.swap_cost {
            if configured_single.get(id) != Some(&d) {
                out.swap_cost.insert(id.clone(), d);
            }
        }
        for (k, &d) in &self.pair_cost {
            if configured_pair.get(k) != Some(&d) {
                out.pair_cost.insert(k.clone(), d);
            }
        }
        for (id, (until, reason, detail)) in &self.backoff {
            if now < *until {
                out.backoff
                    .insert(id.clone(), (*until, *reason, detail.clone()));
            }
        }
        for (id, &n) in &self.failures {
            out.failures.insert(id.clone(), n);
        }
        out
    }

    /// Adopt learned swap costs, active backoffs, and cumulative stats from a predecessor instance.
    pub fn adopt<F>(&mut self, learned: LearnedState, mut rename: F)
    where
        F: FnMut(&str) -> Option<String>,
    {
        for (id, d) in learned.swap_cost {
            if let Some(to) = rename(&id) {
                self.swap_cost.insert(to, d);
            }
        }
        for (k, d) in learned.pair_cost {
            let Some((from, to)) = k.split_once('>') else {
                continue;
            };
            let Some(arriving) = rename(to) else {
                continue;
            };
            let mut leaving = Vec::new();
            let mut all_ok = true;
            for part in from.split('+').filter(|s| !s.is_empty()) {
                if let Some(mapped) = rename(part) {
                    leaving.push(mapped);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                self.pair_cost.insert(pair_key(&leaving, &arriving), d);
            }
        }
        for (id, entry) in learned.backoff {
            if let Some(to) = rename(&id) {
                self.backoff.insert(to, entry);
            }
        }
        for (id, n) in learned.failures {
            if let Some(to) = rename(&id) {
                self.failures.insert(to, n);
            }
        }
        self.stats.swaps += learned.stats.swaps;
        self.stats.failed_starts += learned.stats.failed_starts;
        self.stats.timeouts += learned.stats.timeouts;
        self.stats.refused += learned.stats.refused;
        self.stats.quick_releases += learned.stats.quick_releases;
        self.stats.door_closed += learned.stats.door_closed;
        self.stats.preempted += learned.stats.preempted;
        self.stats.preempted_work += learned.stats.preempted_work;
    }

    /// Query what starting `target` would evict and whether it is currently blocked by pins.
    pub fn preview_eviction(&self, target: &str) -> (Vec<String>, i64, bool) {
        if self.active.contains_key(target) {
            return (Vec::new(), 0, false);
        }
        let (evict, ok) = self.plan(target);
        let cost = self.evict_cost(&evict);
        let state = self.states.get(target).copied().unwrap_or_default();
        let blocked = !ok && state != WorkerRuntimeState::Ready;
        (evict, cost, blocked)
    }

    pub fn on_request(&mut self, req: SwapRequest, now: Instant) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        if !self.states.contains_key(&req.model) {
            actions.push(SchedulerAction::RejectAdmission {
                id: req.id,
                rejection: AdmissionRejection::ModelNotFound(req.model),
            });
            return actions;
        }
        if req.loaded_only
            && (self.closed.contains_key(&req.model) || self.leaving(&req.model))
        {
            actions.push(SchedulerAction::RejectAdmission {
                id: req.id,
                rejection: AdmissionRejection::NotLoaded(NotLoadedError { model: req.model }),
            });
            return actions;
        }

        actions.push(SchedulerAction::Admit { id: req.id });

        if let Some((until, reason, detail)) = self.backoff.get(&req.model)
            && now < *until
        {
            self.stats.refused += 1;
            actions.push(SchedulerAction::GrantError {
                id: req.id,
                error: WaitError {
                    reason: *reason,
                    model: req.model,
                    retry_after: until.saturating_duration_since(now),
                    detail: Some(detail.clone()),
                },
            });
            return actions;
        }

        if self.active.contains_key(&req.model) {
            if !self.make_room(&req, &mut actions) {
                return actions;
            }
            self.arrived.insert(req.id, now);
            if let Some(sw) = self.active.get_mut(&req.model) {
                sw.waiters.push(req);
            }
            return actions;
        }

        if self.servable(&req.model, now) {
            self.grant_handler(req, now, &mut actions);
            return actions;
        }

        if !self.make_room(&req, &mut actions) {
            return actions;
        }
        self.enqueue(req, now, &mut actions);
        self.reconcile(now, &mut actions);
        actions
    }

    pub fn on_cancel(&mut self, id: RequestId, now: Instant) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        let mut removed = false;
        let models: Vec<String> = self.queued.keys().cloned().collect();
        for model in models {
            if let Some(mut list) = self.queued.remove(&model) {
                let before = list.len();
                list.retain(|w| w.req.id != id);
                if list.len() != before {
                    removed = true;
                }
                self.set_queue(&model, list, &mut actions);
            }
        }
        for sw in self.active.values_mut() {
            let before = sw.waiters.len();
            sw.waiters.retain(|w| w.id != id);
            if sw.waiters.len() != before {
                removed = true;
            }
        }
        self.arrived.remove(&id);
        if removed {
            self.reconcile(now, &mut actions);
        }
        actions
    }

    pub fn on_swap_done(
        &mut self,
        model: &str,
        generation: u64,
        outcome: SwapOutcome,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        let Some(sw) = self.active.get(model) else {
            return actions;
        };
        if sw.generation != generation {
            return actions;
        }
        let sw = self.active.remove(model).unwrap();

        let is_away = matches!(&outcome, SwapOutcome::MachineAway(_));
        match outcome {
            SwapOutcome::Busy => {
                if !sw.evict.is_empty() {
                    self.stats.swaps = self.stats.swaps.saturating_sub(1);
                }
                for w in sw.waiters {
                    let arrived = self.arrived_at(w.id, now);
                    self.enqueue(w, arrived, &mut actions);
                }
            }
            SwapOutcome::MachineAway(cause) | SwapOutcome::Failed(cause) => {
                self.stats.failed_starts += 1;
                let (wait, reason) = if is_away {
                    (MACHINE_AWAY_BACKOFF, WaitReason::ModelUnavailable)
                } else {
                    let count = self.failures.entry(model.to_owned()).or_insert(0);
                    *count = count.saturating_add(1);
                    let shift = (*count - 1).min(16);
                    let scaled = self
                        .cfg
                        .fail_backoff
                        .checked_mul(1u32 << shift)
                        .unwrap_or(self.cfg.max_fail_backoff);
                    (
                        scaled.min(self.cfg.max_fail_backoff),
                        WaitReason::StartFailed,
                    )
                };
                self.backoff
                    .insert(model.to_owned(), (now + wait, reason, cause.clone()));
                if self.cfg.restore_after_failed_start {
                    for id in &sw.evict {
                        self.restore.insert(id.clone());
                    }
                }
                let err = WaitError {
                    reason,
                    model: model.to_owned(),
                    retry_after: wait,
                    detail: Some(cause),
                };
                for w in sw.waiters {
                    self.grant_error(w.id, err.clone(), &mut actions);
                }
                if let Some(queued) = self.queued.remove(model) {
                    for w in queued {
                        self.grant_error(w.req.id, err.clone(), &mut actions);
                    }
                }
            }
            SwapOutcome::Ready => {
                self.states.insert(model.to_owned(), WorkerRuntimeState::Ready);
                self.failures.remove(model);
                self.backoff.remove(model);
                self.restore.remove(model);
                let took = now.saturating_duration_since(sw.began);
                if !sw.evict.is_empty() || took > Duration::from_millis(100) {
                    self.learn_swap_cost(model, &sw.evict, took);
                }
                self.turn_start.insert(model.to_owned(), now);
                self.last_active.insert(model.to_owned(), now);
                for mut w in sw.waiters {
                    if w.first_arrived.is_none() {
                        w.first_arrived = Some(self.arrived_at(w.id, now));
                    }
                    self.enqueue(w, now, &mut actions);
                }
            }
        }

        self.reconcile(now, &mut actions);
        actions
    }

    pub fn on_serve_done(
        &mut self,
        model: &str,
        caller: &str,
        loaded_only: bool,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        if let Some(count) = self.in_flight.get_mut(model) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                self.in_flight.remove(model);
            }
        }
        // `loaded_only` (`wake_classes`) requests do not postpone idle `ttl`, while still updating
        // `last_caller` and waking scheduler reconciliation when a slot opens.
        if !loaded_only {
            self.last_active.insert(model.to_owned(), now);
        }
        self.last_caller.insert(model.to_owned(), caller.to_owned());
        self.prune_running(model);
        self.reconcile(now, &mut actions);
        actions
    }

    pub fn on_unload(
        &mut self,
        targets: &[String],
        timeout: Duration,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        for id in targets {
            let err = WaitError {
                reason: WaitReason::Unloaded,
                model: id.clone(),
                retry_after: Duration::from_secs(1),
                detail: None,
            };
            if let Some(sw) = self.active.remove(id) {
                actions.push(SchedulerAction::CancelSwap {
                    model: id.clone(),
                    generation: sw.generation,
                });
                for w in sw.waiters {
                    self.grant_error(w.id, err.clone(), &mut actions);
                }
            }
            if let Some(queued) = self.queued.remove(id) {
                for w in queued {
                    self.grant_error(w.req.id, err.clone(), &mut actions);
                }
            }
            self.restore.remove(id);
            self.turn_start.remove(id);
        }
        if !targets.is_empty() {
            actions.push(SchedulerAction::StopModels {
                models: targets.to_vec(),
                timeout,
            });
        }
        self.reconcile(now, &mut actions);
        actions
    }

    pub fn on_tick(&mut self, now: Instant) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        self.reconcile(now, &mut actions);
        actions
    }

    pub fn on_shutdown(&mut self) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        let active = std::mem::take(&mut self.active);
        for (model, sw) in active {
            actions.push(SchedulerAction::CancelSwap {
                model: model.clone(),
                generation: sw.generation,
            });
            let retry = WaitError {
                reason: WaitReason::Restarting,
                model,
                retry_after: Duration::from_secs(2),
                detail: None,
            };
            for w in sw.waiters {
                self.grant_error(w.id, retry.clone(), &mut actions);
            }
        }
        let queued = std::mem::take(&mut self.queued);
        for (model, list) in queued {
            let retry = WaitError {
                reason: WaitReason::Restarting,
                model,
                retry_after: Duration::from_secs(2),
                detail: None,
            };
            for w in list {
                self.grant_error(w.req.id, retry.clone(), &mut actions);
            }
        }
        actions
    }

    /// Build a complete live JSON/Prometheus report snapshot at `now`.
    pub fn report(&self, now: Instant) -> SchedulerReport {
        let st = self.stats(now);
        let bands = self.cfg.band_weights.len();
        let clamp_band = |b: usize| b.min(bands.saturating_sub(1));

        let mut models = Vec::with_capacity(self.limits.len());
        for id in self.limits.keys() {
            let state = self.states.get(id).copied().unwrap_or_default();
            let running = self.in_flight(id);
            let limit = self.limit(id, now);
            let mut waiting = vec![0usize; bands];
            let mut oldest: Option<Instant> = None;

            let mut note = |band: usize, at: Option<Instant>| {
                waiting[clamp_band(band)] += 1;
                if let Some(t) = at
                    && oldest.is_none_or(|prev| t < prev)
                {
                    oldest = Some(t);
                }
            };

            if let Some(list) = self.queued.get(id) {
                for w in list {
                    note(w.req.band, Some(w.arrived));
                }
            }
            let mut swapping = false;
            if let Some(sw) = self.active.get(id) {
                swapping = true;
                for w in &sw.waiters {
                    note(w.band, self.arrived.get(&w.id).copied());
                }
            }

            let oldest_wait_seconds = oldest
                .map(|t| now.saturating_duration_since(t).as_secs_f64())
                .unwrap_or(0.0);
            let turn_seconds = if !swapping && state == WorkerRuntimeState::Ready {
                self.turn_start
                    .get(id)
                    .map(|&t| now.saturating_duration_since(t).as_secs_f64())
                    .unwrap_or(0.0)
            } else {
                0.0
            };
            let backoff_seconds = self
                .backoff
                .get(id)
                .and_then(|(until, _, _)| (*until > now).then(|| (*until - now).as_secs_f64()))
                .unwrap_or(0.0);
            let held = if state == WorkerRuntimeState::Ready {
                swapping
                    || self.out_of_turn(id)
                    || (running < limit
                        && self.queued.get(id).is_some_and(|q| !q.is_empty()))
            } else {
                false
            };

            models.push(ModelReport {
                model: id.clone(),
                state: state.as_str().to_owned(),
                sleep_level: state.sleep_level(),
                running,
                limit,
                waiting,
                oldest_wait_seconds,
                swapping,
                swap_cost_seconds: self.swap_cost(id).as_secs_f64(),
                turn_seconds,
                door_closed_for: self.closed.get(id).cloned().unwrap_or_default(),
                held,
                backoff_seconds,
                failures: self.failures.get(id).copied().unwrap_or(0),
                disruption: self.disruption(id).as_str().to_owned(),
            });
        }

        let mut pairs = Vec::with_capacity(self.pair_cost.len());
        for (k, &d) in &self.pair_cost {
            if let Some((from, to)) = k.split_once('>') {
                pairs.push(PairReport {
                    from: from.split('+').map(str::to_owned).collect(),
                    to: to.to_owned(),
                    swap_cost_seconds: d.as_secs_f64(),
                });
            }
        }

        SchedulerReport {
            scheduler: "turns".to_owned(),
            bands,
            swaps: st.swaps,
            failed_starts: st.failed_starts,
            timeouts: st.timeouts,
            refused: st.refused,
            quick_releases: st.quick_releases,
            door_closed_seconds: st.door_closed.as_secs_f64(),
            preempted: st.preempted,
            preempted_seconds: st.preempted_work.as_secs_f64(),
            models,
            pairs,
        }
    }

    // --- internal decision engine ---

    fn running_set(&self, exclude_active: &str) -> Vec<String> {
        let mut set = BTreeSet::new();
        for (id, state) in &self.states {
            if state.holds_capacity() {
                set.insert(id.clone());
            }
        }
        for target in self.active.keys() {
            if target != exclude_active {
                set.insert(target.clone());
            }
        }
        set.into_iter().collect()
    }

    fn plan(&self, target: &str) -> (Vec<String>, bool) {
        let mut running = self.running_set(target);
        if !self.leaving(target) {
            running.retain(|id| id == target || !self.stopping(id));
        }
        let mut pinned = BTreeSet::new();
        for id in &running {
            if id != target && self.disruption(id) == DisruptionMode::Never {
                pinned.insert(id.clone());
            }
        }
        let mut tries = MAX_KEEP_TRIES;
        self.plan_keeping(target, &running, &pinned, &mut tries)
    }

    fn plan_keeping(
        &self,
        target: &str,
        running: &[String],
        pinned: &BTreeSet<String>,
        tries: &mut usize,
    ) -> (Vec<String>, bool) {
        let res = self
            .planner
            .eviction_for_pinned(target, running, &self.in_flight, pinned);
        if !res.feasible {
            return (res.evict, false);
        }
        let copies = self.last_copies_in(&res.evict);
        if copies.is_empty() {
            return (res.evict, true);
        }

        let mut best: Option<(Vec<String>, i64)> = None;
        for keep in copies {
            if pinned.contains(&keep) || *tries == 0 {
                continue;
            }
            *tries -= 1;
            let mut with_keep = pinned.clone();
            with_keep.insert(keep);
            let (cand_evict, ok) = self.plan_keeping(target, running, &with_keep, tries);
            if !ok {
                continue;
            }
            let cost = self.evict_cost(&cand_evict);
            let replace = match &best {
                None => true,
                Some((prev, prev_cost)) => {
                    cost < *prev_cost || (cost == *prev_cost && cand_evict.len() < prev.len())
                }
            };
            if replace {
                best = Some((cand_evict, cost));
            }
        }
        match best {
            Some((evict, _)) => (evict, true),
            None => (res.evict, false),
        }
    }

    fn evict_cost(&self, models: &[String]) -> i64 {
        models
            .iter()
            .map(|id| self.costs.get(id).copied().unwrap_or(0))
            .sum()
    }

    fn leaving(&self, model: &str) -> bool {
        if self.states.get(model).copied() != Some(WorkerRuntimeState::Ready) {
            return true;
        }
        self.stopping(model)
    }

    fn stopping(&self, model: &str) -> bool {
        self.active
            .values()
            .any(|sw| sw.evict.iter().any(|e| e == model))
    }

    fn collides_with_active(&self, target: &str, evict: &[String]) -> bool {
        for (active_target, sw) in &self.active {
            if active_target == target {
                return true;
            }
            if sw.evict.iter().any(|e| e == target) {
                return true;
            }
            if evict
                .iter()
                .any(|e| e == active_target || sw.evict.contains(e))
            {
                return true;
            }
        }
        false
    }

    fn servable(&self, model: &str, now: Instant) -> bool {
        if self.states.get(model).copied() != Some(WorkerRuntimeState::Ready) {
            return false;
        }
        if self.in_flight(model) >= self.limit(model, now) {
            return false;
        }
        self.queued.get(model).is_none_or(Vec::is_empty) && !self.out_of_turn(model)
    }

    fn out_of_turn(&self, model: &str) -> bool {
        if self.closed.contains_key(model) {
            return true;
        }
        let (evict, _) = self.plan(model);
        !evict.is_empty() || self.collides_with_active(model, &evict)
    }

    fn disruption(&self, model: &str) -> DisruptionMode {
        if self.only_copy(model) {
            return DisruptionMode::Never;
        }
        self.cfg
            .disruption
            .get(model)
            .copied()
            .unwrap_or(DisruptionMode::Allowed)
    }

    fn only_copy(&self, model: &str) -> bool {
        let state = self.states.get(model).copied().unwrap_or_default();
        if !matches!(state, WorkerRuntimeState::Ready | WorkerRuntimeState::Starting) {
            return false;
        }
        for group in &self.cfg.keep_one_copy {
            if group.iter().any(|m| m == model)
                && !group.iter().any(|id| id != model && self.serves(id))
            {
                return true;
            }
        }
        false
    }

    fn last_copies_in(&self, evict: &[String]) -> Vec<String> {
        for group in &self.cfg.keep_one_copy {
            let mut copies = Vec::new();
            let mut left_serving = false;
            for id in group {
                if !self.serves(id) {
                    continue;
                }
                if !evict.contains(id) {
                    left_serving = true;
                    break;
                }
                copies.push(id.clone());
            }
            if !copies.is_empty() && !left_serving {
                return copies;
            }
        }
        Vec::new()
    }

    fn serves(&self, model: &str) -> bool {
        if self.states.get(model).copied() != Some(WorkerRuntimeState::Ready) {
            return false;
        }
        if self.closed.contains_key(model) {
            return false;
        }
        if self
            .closing
            .as_ref()
            .is_some_and(|c| c.contains_key(model))
        {
            return false;
        }
        !self.stopping(model)
    }

    fn turn_length(&self, next: &str) -> Duration {
        let scaled = Duration::from_secs_f64(self.cfg.turn_factor * self.swap_cost(next).as_secs_f64());
        scaled.max(self.cfg.min_turn)
    }

    fn turn_length_from(&self, current: &str, next: &str) -> Duration {
        let cost = self.swap_cost_from(&[current.to_owned()], next);
        let scaled = Duration::from_secs_f64(self.cfg.turn_factor * cost.as_secs_f64());
        scaled.max(self.cfg.min_turn)
    }

    fn turn_length_for(&self, current: &str, next: &Candidate) -> Duration {
        if !self.cfg.min_turn_by_band.is_empty() {
            let idx = next.band.min(self.cfg.min_turn_by_band.len() - 1);
            let override_dur = self.cfg.min_turn_by_band[idx];
            if !override_dur.is_zero() {
                return override_dur;
            }
        }
        self.turn_length_from(current, &next.model)
    }

    fn turn_over(&self, current: &str, next: &Candidate, now: Instant) -> (bool, Option<Instant>) {
        let turn_len = self.turn_length_for(current, next);
        let mut end = self
            .turn_start
            .get(current)
            .copied()
            .map(|start| start + turn_len)
            .unwrap_or(now);
        if self.in_flight(current) == 0
            && let Some(&last) = self.last_active.get(current)
        {
            let idle_end = last + self.idle_release(current, next, now);
            if idle_end < end {
                end = idle_end;
            }
        }
        if now >= end {
            (true, None)
        } else {
            (false, Some(end))
        }
    }

    fn idle_release(&self, current: &str, next: &Candidate, now: Instant) -> Duration {
        let mut d = self.idle_release_no_quick(next);
        if let Some(qr) = self.cfg.quick_release
            && self.quick_switch(current, next, now)
        {
            d = d.min(qr);
        }
        d
    }

    fn idle_release_no_quick(&self, next: &Candidate) -> Duration {
        if !self.cfg.idle_release_by_band.is_empty() {
            let idx = next.band.min(self.cfg.idle_release_by_band.len() - 1);
            self.cfg.idle_release_by_band[idx]
        } else {
            self.cfg.idle_release
        }
    }

    fn quick_switch(&self, current: &str, next: &Candidate, now: Instant) -> bool {
        if self.cfg.quick_release.is_none() || next.caller.is_empty() {
            return false;
        }
        if self.last_caller.get(current).map(String::as_str) != Some(next.caller.as_str()) {
            return false;
        }
        if let Some(&at) = self.last_quick.get(&next.caller)
            && now.saturating_duration_since(at) < self.cfg.quick_cooldown
        {
            return false;
        }
        if let Some(queued) = self.queued.get(current)
            && queued.iter().any(|w| w.req.caller == next.caller)
        {
            return false;
        }
        true
    }

    fn learn_swap_cost(&mut self, model: &str, evict: &[String], d: Duration) {
        let next_single = match self.swap_cost.get(model) {
            Some(&old) => (old + d) / 2,
            None => d,
        };
        self.swap_cost.insert(model.to_owned(), next_single);
        if !evict.is_empty() {
            let key = pair_key(evict, model);
            let next_pair = match self.pair_cost.get(&key) {
                Some(&old) => (old + d) / 2,
                None => d,
            };
            self.pair_cost.insert(key, next_pair);
        }
    }

    fn weight(&self, band: usize) -> f64 {
        let idx = band.min(self.cfg.band_weights.len() - 1);
        self.cfg.band_weights[idx]
    }

    fn timeout(&self, band: usize) -> Duration {
        let idx = band.min(self.cfg.queue_timeout.len() - 1);
        self.cfg.queue_timeout[idx]
    }

    fn limit(&self, model: &str, now: Instant) -> usize {
        let base = self.limits.get(model).copied().unwrap_or(16);
        let guard = self.cfg.person_guard;
        if guard.concurrency > 0 && guard.concurrency < base {
            for (other, &at) in &self.last_person {
                if other != model && now.saturating_duration_since(at) < guard.window {
                    return guard.concurrency;
                }
            }
        }
        base
    }

    fn reconcile(&mut self, now: Instant, actions: &mut Vec<SchedulerAction>) {
        let mut next_tick: Option<Instant> = None;
        let mut note_soon = |t: Option<Instant>| {
            if let Some(instant) = t
                && next_tick.is_none_or(|prev| instant < prev)
            {
                next_tick = Some(instant);
            }
        };

        // 1. Clear expired start backoffs.
        let backoff_models: Vec<String> = self.backoff.keys().cloned().collect();
        for model in backoff_models {
            if let Some(&(until, _, _)) = self.backoff.get(&model) {
                if now < until {
                    note_soon(Some(until));
                } else {
                    self.backoff.remove(&model);
                }
            }
        }

        // 2. Expire timed-out waiters and reject `loaded_only` requests whose model left.
        let queued_models: Vec<String> = self.queued.keys().cloned().collect();
        for model in queued_models {
            let Some(list) = self.queued.remove(&model) else {
                continue;
            };
            let left = self.leaving(&model);
            let retry_after = self.turn_length(&model);
            let mut kept = Vec::with_capacity(list.len());
            for w in list {
                if w.req.loaded_only && left {
                    self.arrived.remove(&w.req.id);
                    actions.push(SchedulerAction::RejectNotLoaded {
                        id: w.req.id,
                        error: NotLoadedError {
                            model: model.clone(),
                        },
                    });
                    continue;
                }
                let deadline = w.arrived + self.timeout(w.req.band);
                if now >= deadline {
                    self.stats.timeouts += 1;
                    self.grant_error(
                        w.req.id,
                        WaitError {
                            reason: WaitReason::QueueTimeout,
                            model: model.clone(),
                            retry_after,
                            detail: None,
                        },
                        actions,
                    );
                    continue;
                }
                note_soon(Some(deadline));
                kept.push(w);
            }
            self.set_queue(&model, kept, actions);
        }

        // 3. Score waiting candidates.
        let mut cands: Vec<Candidate> = Vec::new();
        for (model, list) in &self.queued {
            if self.active.contains_key(model) || list.is_empty() {
                continue;
            }
            let mut cand = Candidate {
                model: model.clone(),
                score: 0.0,
                oldest: list[0].arrived,
                restore: false,
                band: list[0].req.band,
                caller: list[0].req.caller.clone(),
                oldest_person: None,
            };
            for w in list {
                let wait_secs = now.saturating_duration_since(w.arrived).as_secs_f64();
                let s = self.weight(w.req.band) * (wait_secs + 1.0);
                if s > cand.score {
                    cand.score = s;
                }
                if w.arrived < cand.oldest {
                    cand.oldest = w.arrived;
                    cand.caller.clone_from(&w.req.caller);
                }
                cand.band = cand.band.min(w.req.band);
                if w.req.band == 0
                    && cand
                        .oldest_person
                        .is_none_or(|prev| w.arrived < prev)
                {
                    cand.oldest_person = Some(w.arrived);
                }
            }
            cands.push(cand);
        }

        let restore_ids: Vec<String> = self.restore.iter().cloned().collect();
        for model in restore_ids {
            if self.active.contains_key(&model) || self.queued.contains_key(&model) {
                continue;
            }
            if self.backoff.get(&model).is_some_and(|(until, _, _)| now < *until) {
                continue;
            }
            if self.states.get(&model).copied() == Some(WorkerRuntimeState::Ready) {
                self.restore.remove(&model);
                continue;
            }
            cands.push(Candidate {
                model,
                score: 0.0,
                oldest: now,
                restore: true,
                band: self.cfg.default_band,
                caller: String::new(),
                oldest_person: None,
            });
        }

        cands.sort_by(|a, b| {
            a.restore
                .cmp(&b.restore)
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| a.oldest.cmp(&b.oldest))
                .then_with(|| a.model.cmp(&b.model))
        });

        // 4. Claim capacity, close doors, preempt if eligible, and initiate ready swaps.
        let mut new_closed: BTreeMap<String, String> = BTreeMap::new();
        self.closing = Some(BTreeMap::new());
        let mut claimed: BTreeSet<String> = BTreeSet::new();

        for c in &cands {
            if claimed.contains(&c.model) {
                continue;
            }
            let state = self.states.get(&c.model).copied().unwrap_or_default();
            let (evict, ok) = self.plan(&c.model);
            if state == WorkerRuntimeState::Ready && evict.is_empty() {
                claimed.insert(c.model.clone());
                continue;
            }
            if !ok || self.collides_with_active(&c.model, &evict) {
                continue;
            }
            if c.restore && !evict.is_empty() {
                continue;
            }
            if evict.iter().any(|id| claimed.contains(id)) {
                continue;
            }
            for id in &evict {
                claimed.insert(id.clone());
            }
            claimed.insert(c.model.clone());

            let mut can_close = self.swap_cost_from(&evict, &c.model) <= self.cfg.max_turn_swap;
            if !can_close {
                let starved_at = c.oldest + (self.timeout(c.band) / 2);
                if now >= starved_at {
                    can_close = true;
                } else {
                    note_soon(Some(starved_at));
                }
            }

            let mut ready = true;
            for id in &evict {
                let (over, end) = self.turn_over(id, c, now);
                if self.in_flight(id) == 0 {
                    if !over {
                        ready = false;
                        note_soon(end);
                    }
                    continue;
                }
                ready = false;
                if !can_close || self.disruption(id) != DisruptionMode::Allowed {
                    continue;
                }
                if !over {
                    note_soon(end);
                    continue;
                }
                if now.saturating_duration_since(c.oldest) >= self.cfg.max_wait {
                    new_closed.insert(id.clone(), c.model.clone());
                    if let Some(closing) = self.closing.as_mut() {
                        closing.insert(id.clone(), c.model.clone());
                    }
                    let preempt_due = self.preempt_for(id, c, now, actions);
                    note_soon(preempt_due);
                } else {
                    note_soon(Some(c.oldest + self.cfg.max_wait));
                }
            }

            if !ready {
                continue;
            }

            for id in &evict {
                if self.quick_switch(id, c, now)
                    && self
                        .last_active
                        .get(id)
                        .is_some_and(|&last| now.saturating_duration_since(last) < self.idle_release_no_quick(c))
                {
                    self.last_quick.insert(c.caller.clone(), now);
                    self.stats.quick_releases += 1;
                }
            }

            let waiters = self.take_queue(&c.model, usize::MAX, actions);
            self.start_swap(&c.model, waiters, evict, now, actions);
        }

        for id in new_closed.keys() {
            if !self.closed.contains_key(id) {
                self.closed_since.insert(id.clone(), now);
            }
        }
        let previously_closed: Vec<String> = self.closed.keys().cloned().collect();
        for id in previously_closed {
            if !new_closed.contains_key(&id) {
                if let Some(since) = self.closed_since.remove(&id) {
                    self.stats.door_closed += now.saturating_duration_since(since);
                }
                if self
                    .cfg
                    .keep_one_copy
                    .iter()
                    .any(|g| g.iter().any(|m| m == &id))
                {
                    note_soon(Some(now + REOPENED_LOOK));
                }
            }
        }
        self.closed = new_closed;
        self.closing = None;

        // 5. Dispatch queued requests on ready models with open doors and free slots.
        let dispatch_models: Vec<String> = self.queued.keys().cloned().collect();
        for model in dispatch_models {
            if self.closed.contains_key(&model) {
                continue;
            }
            if self.states.get(&model).copied() != Some(WorkerRuntimeState::Ready) {
                continue;
            }
            let limit = self.limit(&model, now);
            let running = self.in_flight(&model);
            if running >= limit {
                continue;
            }
            let (evict, _) = self.plan(&model);
            if !evict.is_empty() || self.collides_with_active(&model, &evict) {
                continue;
            }
            let free = limit - running;
            let ready_reqs = self.take_queue(&model, free, actions);
            for req in ready_reqs {
                self.grant_handler(req, now, actions);
            }
        }

        self.next_tick = next_tick;
    }

    fn make_room(&mut self, req: &SwapRequest, actions: &mut Vec<SchedulerAction>) -> bool {
        let mut count = 1usize;
        let mut bytes = req.bytes;
        for list in self.queued.values() {
            count += list.len();
            for w in list {
                bytes = bytes.saturating_add(w.req.bytes);
            }
        }
        for sw in self.active.values() {
            count += sw.waiters.len();
            for w in &sw.waiters {
                bytes = bytes.saturating_add(w.bytes);
            }
        }

        while count > self.cfg.max_queued || bytes > self.cfg.max_queued_bytes {
            let mut victim: Option<(String, usize, usize, Instant)> = None;
            for (model, list) in &self.queued {
                for (idx, w) in list.iter().enumerate() {
                    if w.req.band <= req.band {
                        continue;
                    }
                    let replace = match &victim {
                        None => true,
                        Some((_, _, v_band, v_arrived)) => {
                            w.req.band > *v_band
                                || (w.req.band == *v_band && w.arrived > *v_arrived)
                        }
                    };
                    if replace {
                        victim = Some((model.clone(), idx, w.req.band, w.arrived));
                    }
                }
            }

            self.stats.refused += 1;
            let Some((victim_model, victim_idx, _, _)) = victim else {
                actions.push(SchedulerAction::GrantError {
                    id: req.id,
                    error: WaitError {
                        reason: WaitReason::QueueFull,
                        model: req.model.clone(),
                        retry_after: self.turn_length(&req.model),
                        detail: None,
                    },
                });
                return false;
            };

            let mut list = self.queued.remove(&victim_model).unwrap_or_default();
            let dropped = list.remove(victim_idx);
            let retry_after = self.turn_length(&victim_model);
            self.set_queue(&victim_model, list, actions);
            self.grant_error(
                dropped.req.id,
                WaitError {
                    reason: WaitReason::QueueFull,
                    model: victim_model,
                    retry_after,
                    detail: None,
                },
                actions,
            );
            count -= 1;
            bytes = bytes.saturating_sub(dropped.req.bytes);
        }
        true
    }

    fn enqueue(
        &mut self,
        req: SwapRequest,
        arrived: Instant,
        actions: &mut Vec<SchedulerAction>,
    ) {
        self.arrived.insert(req.id, arrived);
        let model = req.model.clone();
        let mut list = self.queued.remove(&model).unwrap_or_default();
        list.push(QueuedWaiter { req, arrived });
        self.set_queue(&model, list, actions);
    }

    fn arrived_at(&self, id: RequestId, fallback: Instant) -> Instant {
        self.arrived.get(&id).copied().unwrap_or(fallback)
    }

    fn set_queue(
        &mut self,
        model: &str,
        list: Vec<QueuedWaiter>,
        actions: &mut Vec<SchedulerAction>,
    ) {
        if list.is_empty() {
            self.queued.remove(model);
            return;
        }
        for (pos, w) in list.iter().enumerate() {
            actions.push(SchedulerAction::QueuePosition {
                id: w.req.id,
                position: pos + 1,
            });
        }
        self.queued.insert(model.to_owned(), list);
    }

    fn take_queue(
        &mut self,
        model: &str,
        n: usize,
        actions: &mut Vec<SchedulerAction>,
    ) -> Vec<SwapRequest> {
        let Some(mut list) = self.queued.remove(model) else {
            return Vec::new();
        };
        list.sort_by(|a, b| {
            a.req
                .band
                .cmp(&b.req.band)
                .then_with(|| a.order_at().cmp(&b.order_at()))
        });

        let mut ordered: Vec<QueuedWaiter> = Vec::with_capacity(list.len());
        let mut start = 0usize;
        while start < list.len() {
            let band = list[start].req.band;
            let mut end = start;
            while end < list.len() && list[end].req.band == band {
                end += 1;
            }
            let mut callers: Vec<String> = Vec::new();
            let mut by_caller: BTreeMap<String, std::collections::VecDeque<QueuedWaiter>> =
                BTreeMap::new();
            for w in list[start..end].iter().cloned() {
                if !by_caller.contains_key(&w.req.caller) {
                    callers.push(w.req.caller.clone());
                }
                by_caller
                    .entry(w.req.caller.clone())
                    .or_default()
                    .push_back(w);
            }
            // If the caller who most recently finished on `model` is also at the head of `callers`
            // while peers wait in the same band, rotate that caller to the back of `callers` so
            // `max_concurrency = 1` sequential slot completions alternate callers fairly.
            if callers.len() > 1
                && let Some(last) = self.last_caller.get(model)
                && !last.is_empty()
                && let Some(pos) = callers.iter().position(|c| c == last)
                && pos == 0
            {
                let first = callers.remove(0);
                callers.push(first);
            }
            let mut left = end - start;
            while left > 0 {
                for c in &callers {
                    if let Some(q) = by_caller.get_mut(c)
                        && let Some(item) = q.pop_front()
                    {
                        ordered.push(item);
                        left -= 1;
                    }
                }
            }
            start = end;
        }

        let take = n.min(ordered.len());
        let remaining = ordered.split_off(take);
        self.set_queue(model, remaining, actions);
        ordered.into_iter().map(|w| w.req).collect()
    }

    fn start_swap(
        &mut self,
        model: &str,
        waiters: Vec<SwapRequest>,
        evict: Vec<String>,
        now: Instant,
        actions: &mut Vec<SchedulerAction>,
    ) {
        self.next_generation += 1;
        let generation = self.next_generation;
        for id in &evict {
            self.turn_start.remove(id);
        }
        if !evict.is_empty() {
            self.stats.swaps += 1;
        }
        self.active.insert(
            model.to_owned(),
            ActiveSwap {
                generation,
                evict: evict.clone(),
                waiters,
                began: now,
            },
        );
        actions.push(SchedulerAction::StartSwap {
            model: model.to_owned(),
            generation,
            evict,
        });
    }

    fn grant_handler(
        &mut self,
        req: SwapRequest,
        now: Instant,
        actions: &mut Vec<SchedulerAction>,
    ) {
        self.arrived.remove(&req.id);
        let model = req.model.clone();
        *self.in_flight.entry(model.clone()).or_insert(0) += 1;
        if let Some(tracker) = req.run {
            self.running
                .entry(model.clone())
                .or_default()
                .push(RunningAttempt {
                    tracker,
                    started: now,
                });
        }
        if req.band == 0 {
            self.last_person.insert(model.clone(), now);
        }
        if !req.loaded_only {
            self.last_active.insert(model.clone(), now);
        }
        self.turn_start.entry(model.clone()).or_insert(now);
        actions.push(SchedulerAction::GrantServe { id: req.id, model });
    }

    fn grant_error(
        &mut self,
        id: RequestId,
        error: WaitError,
        actions: &mut Vec<SchedulerAction>,
    ) {
        self.arrived.remove(&id);
        actions.push(SchedulerAction::GrantError { id, error });
    }

    fn preempt_for(
        &mut self,
        model: &str,
        cand: &Candidate,
        now: Instant,
        actions: &mut Vec<SchedulerAction>,
    ) -> Option<Instant> {
        if self.cfg.preempt.after.is_zero() {
            return None;
        }
        let oldest_person = cand.oldest_person?;
        self.prune_running(model);
        let eligible: Vec<RunningAttempt> = self
            .running
            .get(model)
            .into_iter()
            .flatten()
            .filter(|att| {
                let (committed, over) = att.tracker.status();
                !committed
                    && !over
                    && att.tracker.band > 0
                    && att.tracker.replays < self.cfg.preempt.max_replays
            })
            .cloned()
            .collect();
        if eligible.is_empty() {
            return None;
        }
        let due = oldest_person + self.cfg.preempt.after;
        if now < due {
            return Some(due);
        }
        for att in eligible {
            if att.tracker.preempt() {
                let ran = now.saturating_duration_since(att.started);
                self.stats.preempted += 1;
                self.stats.preempted_work += ran;
                actions.push(SchedulerAction::PreemptRequest {
                    id: att.tracker.id,
                    model: model.to_owned(),
                    band: att.tracker.band,
                    replay: att.tracker.replays + 1,
                    for_model: cand.model.clone(),
                });
            }
        }
        self.prune_running(model);
        None
    }

    fn prune_running(&mut self, model: &str) {
        let Some(mut list) = self.running.remove(model) else {
            return;
        };
        list.retain(|att| !att.tracker.status().1);
        if !list.is_empty() {
            self.running.insert(model.to_owned(), list);
        }
    }
}

/// Baseline non-preemptive FIFO capacity scheduler (`scheduler.policy = "fifo"`), waiting until
/// evicted models have zero in-flight requests before swapping.
pub struct FifoScheduler {
    planner: CapacityPlanner,
    priority: BTreeMap<String, i64>,
    limits: BTreeMap<String, usize>,
    states: BTreeMap<String, WorkerRuntimeState>,
    active: BTreeMap<String, ActiveSwap>,
    in_flight: BTreeMap<String, usize>,
    queue: Vec<QueuedWaiter>,
    last_active: BTreeMap<String, Instant>,
    next_generation: u64,
}

impl FifoScheduler {
    pub fn from_catalogue(catalogue: &SwapCatalogue) -> Self {
        let mut model_specs = BTreeMap::new();
        let mut limits = BTreeMap::new();
        let mut states = BTreeMap::new();
        for (id, entry) in &catalogue.models {
            model_specs.insert(id.clone(), (entry.capacities.clone(), entry.evict_cost));
            limits.insert(id.clone(), entry.max_concurrency);
            states.insert(id.clone(), WorkerRuntimeState::Stopped);
        }
        Self {
            planner: CapacityPlanner::new(&catalogue.pools, &model_specs),
            priority: catalogue.scheduler.fifo_priority.clone(),
            limits,
            states,
            active: BTreeMap::new(),
            in_flight: BTreeMap::new(),
            queue: Vec::new(),
            last_active: BTreeMap::new(),
            next_generation: 0,
        }
    }

    pub fn set_worker_state(&mut self, model: &str, state: WorkerRuntimeState) {
        if let Some(slot) = self.states.get_mut(model) {
            *slot = state;
        }
    }

    pub fn worker_state(&self, model: &str) -> Option<WorkerRuntimeState> {
        self.states.get(model).copied()
    }

    pub fn last_active(&self, model: &str) -> Option<Instant> {
        self.last_active.get(model).copied()
    }

    pub fn in_flight(&self, model: &str) -> usize {
        self.in_flight.get(model).copied().unwrap_or(0)
    }

    pub fn on_request(&mut self, req: SwapRequest, now: Instant) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        if !self.states.contains_key(&req.model) {
            actions.push(SchedulerAction::RejectAdmission {
                id: req.id,
                rejection: AdmissionRejection::ModelNotFound(req.model),
            });
            return actions;
        }
        actions.push(SchedulerAction::Admit { id: req.id });
        if let Some(sw) = self.active.get_mut(&req.model) {
            sw.waiters.push(req);
            return actions;
        }
        let prio = self.priority.get(&req.model).copied().unwrap_or(0);
        let pos = self
            .queue
            .iter()
            .position(|w| self.priority.get(&w.req.model).copied().unwrap_or(0) < prio)
            .unwrap_or(self.queue.len());
        self.queue.insert(pos, QueuedWaiter { req, arrived: now });
        self.drain(now, &mut actions);
        actions
    }

    pub fn on_cancel(&mut self, id: RequestId, now: Instant) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        self.queue.retain(|w| w.req.id != id);
        for sw in self.active.values_mut() {
            sw.waiters.retain(|w| w.id != id);
        }
        self.drain(now, &mut actions);
        actions
    }

    pub fn on_swap_done(
        &mut self,
        model: &str,
        generation: u64,
        outcome: SwapOutcome,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        let Some(sw) = self.active.get(model) else {
            return actions;
        };
        if sw.generation != generation {
            return actions;
        }
        let sw = self.active.remove(model).unwrap();
        match outcome {
            SwapOutcome::Ready => {
                self.states.insert(model.to_owned(), WorkerRuntimeState::Ready);
                self.last_active.insert(model.to_owned(), now);
                for w in sw.waiters.into_iter().rev() {
                    self.queue.insert(0, QueuedWaiter { req: w, arrived: now });
                }
            }
            SwapOutcome::Busy => {
                for w in sw.waiters.into_iter().rev() {
                    self.queue.insert(0, QueuedWaiter { req: w, arrived: now });
                }
            }
            SwapOutcome::MachineAway(cause) | SwapOutcome::Failed(cause) => {
                let err = WaitError {
                    reason: WaitReason::StartFailed,
                    model: model.to_owned(),
                    retry_after: Duration::from_secs(5),
                    detail: Some(cause),
                };
                for w in sw.waiters {
                    actions.push(SchedulerAction::GrantError {
                        id: w.id,
                        error: err.clone(),
                    });
                }
            }
        }
        self.drain(now, &mut actions);
        actions
    }

    pub fn on_serve_done(&mut self, model: &str, now: Instant) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        if let Some(c) = self.in_flight.get_mut(model) {
            *c = c.saturating_sub(1);
            if *c == 0 {
                self.in_flight.remove(model);
            }
        }
        self.last_active.insert(model.to_owned(), now);
        self.drain(now, &mut actions);
        actions
    }

    pub fn on_unload(
        &mut self,
        targets: &[String],
        timeout: Duration,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        for id in targets {
            let err = WaitError {
                reason: WaitReason::Unloaded,
                model: id.clone(),
                retry_after: Duration::from_secs(1),
                detail: None,
            };
            if let Some(sw) = self.active.remove(id) {
                actions.push(SchedulerAction::CancelSwap {
                    model: id.clone(),
                    generation: sw.generation,
                });
                for w in sw.waiters {
                    actions.push(SchedulerAction::GrantError {
                        id: w.id,
                        error: err.clone(),
                    });
                }
            }
            let mut i = 0;
            while i < self.queue.len() {
                if &self.queue[i].req.model == id {
                    let w = self.queue.remove(i);
                    actions.push(SchedulerAction::GrantError {
                        id: w.req.id,
                        error: err.clone(),
                    });
                } else {
                    i += 1;
                }
            }
        }
        if !targets.is_empty() {
            actions.push(SchedulerAction::StopModels {
                models: targets.to_vec(),
                timeout,
            });
        }
        self.drain(now, &mut actions);
        actions
    }

    pub fn on_shutdown(&mut self) -> Vec<SchedulerAction> {
        let mut actions = Vec::new();
        for (model, sw) in std::mem::take(&mut self.active) {
            actions.push(SchedulerAction::CancelSwap {
                model: model.clone(),
                generation: sw.generation,
            });
            for w in sw.waiters {
                actions.push(SchedulerAction::GrantError {
                    id: w.id,
                    error: WaitError {
                        reason: WaitReason::Restarting,
                        model: model.clone(),
                        retry_after: Duration::from_secs(2),
                        detail: None,
                    },
                });
            }
        }
        for w in std::mem::take(&mut self.queue) {
            actions.push(SchedulerAction::GrantError {
                id: w.req.id,
                error: WaitError {
                    reason: WaitReason::Restarting,
                    model: w.req.model,
                    retry_after: Duration::from_secs(2),
                    detail: None,
                },
            });
        }
        actions
    }

    fn running_set(&self, exclude_active: &str) -> Vec<String> {
        let mut set = BTreeSet::new();
        for (id, st) in &self.states {
            if st.holds_capacity() {
                set.insert(id.clone());
            }
        }
        for target in self.active.keys() {
            if target != exclude_active {
                set.insert(target.clone());
            }
        }
        set.into_iter().collect()
    }

    fn collides(&self, target: &str, evict: &[String]) -> bool {
        for (active_target, sw) in &self.active {
            if active_target == target || sw.evict.iter().any(|e| e == target) {
                return true;
            }
            if evict
                .iter()
                .any(|e| e == active_target || sw.evict.contains(e))
            {
                return true;
            }
        }
        false
    }

    fn drain(&mut self, now: Instant, actions: &mut Vec<SchedulerAction>) {
        let mut idx = 0usize;
        while idx < self.queue.len() {
            let model = self.queue[idx].req.model.clone();
            if let Some(sw) = self.active.get_mut(&model) {
                let w = self.queue.remove(idx);
                sw.waiters.push(w.req);
                continue;
            }
            let state = self.states.get(&model).copied().unwrap_or_default();
            let running = self.running_set(&model);
            let plan = self.planner.eviction_for(&model, &running, &self.in_flight);
            if state == WorkerRuntimeState::Ready && plan.evict.is_empty() && !self.collides(&model, &[]) {
                let limit = self.limits.get(&model).copied().unwrap_or(16);
                if self.in_flight(&model) < limit {
                    let w = self.queue.remove(idx);
                    *self.in_flight.entry(model.clone()).or_insert(0) += 1;
                    self.last_active.insert(model.clone(), now);
                    actions.push(SchedulerAction::GrantServe {
                        id: w.req.id,
                        model,
                    });
                    continue;
                }
                idx += 1;
                continue;
            }
            // FIFO never closes doors on active requests: wait until every victim is idle.
            if !plan.feasible
                || self.collides(&model, &plan.evict)
                || plan.evict.iter().any(|v| self.in_flight(v) > 0)
            {
                idx += 1;
                continue;
            }
            let first = self.queue.remove(idx).req;
            let mut waiters = vec![first];
            let mut j = idx;
            while j < self.queue.len() {
                if self.queue[j].req.model == model {
                    waiters.push(self.queue.remove(j).req);
                } else {
                    j += 1;
                }
            }
            self.next_generation += 1;
            let generation = self.next_generation;
            self.active.insert(
                model.clone(),
                ActiveSwap {
                    generation,
                    evict: plan.evict.clone(),
                    waiters,
                    began: now,
                },
            );
            actions.push(SchedulerAction::StartSwap {
                model,
                generation,
                evict: plan.evict,
            });
        }
    }
}

/// Polymorphic scheduler wrapper used by `SwapServer` and `swapsim`.
pub enum SwapScheduler {
    Turns(Box<TurnsScheduler>),
    Fifo(Box<FifoScheduler>),
}

impl SwapScheduler {
    pub fn from_catalogue(catalogue: &SwapCatalogue) -> Self {
        match catalogue.scheduler.policy {
            SchedulerPolicy::Turns => {
                Self::Turns(Box::new(TurnsScheduler::from_catalogue(catalogue)))
            }
            SchedulerPolicy::Fifo => Self::Fifo(Box::new(FifoScheduler::from_catalogue(catalogue))),
        }
    }

    pub fn set_worker_state(&mut self, model: &str, state: WorkerRuntimeState) {
        match self {
            Self::Turns(s) => s.set_worker_state(model, state),
            Self::Fifo(s) => s.set_worker_state(model, state),
        }
    }

    pub fn worker_state(&self, model: &str) -> Option<WorkerRuntimeState> {
        match self {
            Self::Turns(s) => s.worker_state(model),
            Self::Fifo(s) => s.worker_state(model),
        }
    }

    pub fn last_active(&self, model: &str) -> Option<Instant> {
        match self {
            Self::Turns(s) => s.last_active(model),
            Self::Fifo(s) => s.last_active(model),
        }
    }

    pub fn in_flight(&self, model: &str) -> usize {
        match self {
            Self::Turns(s) => s.in_flight(model),
            Self::Fifo(s) => s.in_flight(model),
        }
    }

    pub fn next_tick(&self) -> Option<Instant> {
        match self {
            Self::Turns(s) => s.next_tick(),
            Self::Fifo(_) => None,
        }
    }

    pub fn on_request(&mut self, req: SwapRequest, now: Instant) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_request(req, now),
            Self::Fifo(s) => s.on_request(req, now),
        }
    }

    pub fn on_cancel(&mut self, id: RequestId, now: Instant) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_cancel(id, now),
            Self::Fifo(s) => s.on_cancel(id, now),
        }
    }

    pub fn on_swap_done(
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

    pub fn on_serve_done(
        &mut self,
        model: &str,
        caller: &str,
        loaded_only: bool,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_serve_done(model, caller, loaded_only, now),
            Self::Fifo(s) => s.on_serve_done(model, now),
        }
    }

    pub fn on_unload(
        &mut self,
        targets: &[String],
        timeout: Duration,
        now: Instant,
    ) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_unload(targets, timeout, now),
            Self::Fifo(s) => s.on_unload(targets, timeout, now),
        }
    }

    pub fn on_tick(&mut self, now: Instant) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_tick(now),
            Self::Fifo(_) => Vec::new(),
        }
    }

    pub fn on_shutdown(&mut self) -> Vec<SchedulerAction> {
        match self {
            Self::Turns(s) => s.on_shutdown(),
            Self::Fifo(s) => s.on_shutdown(),
        }
    }

    pub fn report(&self, now: Instant) -> Option<SchedulerReport> {
        match self {
            Self::Turns(s) => Some(s.report(now)),
            Self::Fifo(_) => None,
        }
    }

    pub fn preview_eviction(&self, target: &str) -> Option<(Vec<String>, i64, bool)> {
        match self {
            Self::Turns(s) => Some(s.preview_eviction(target)),
            Self::Fifo(_) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(id: RequestId, model: &str, band: usize, caller: &str) -> SwapRequest {
        SwapRequest {
            id,
            model: model.to_owned(),
            band,
            caller: caller.to_owned(),
            bytes: 1024,
            first_arrived: None,
            loaded_only: false,
            run: None,
        }
    }

    #[test]
    fn closes_door_after_min_turn_and_learns_directional_swap_cost() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.a]
core = "a"
max_concurrency = 4
[models.b]
core = "b"
max_concurrency = 4
[scheduler]
min_turn = "10s"
turn_factor = 2.0
default_swap_cost = "4s"
"#,
        )
        .unwrap();
        let mut sched = TurnsScheduler::from_catalogue(&cat);
        let t0 = Instant::now();

        // Request 1 starts model `a`.
        let acts = sched.on_request(req(1, "a", 1, "agent-1"), t0);
        assert!(acts.iter().any(|a| matches!(
            a,
            SchedulerAction::StartSwap { model, generation: 1, evict } if model == "a" && evict.is_empty()
        )));

        // `a` finishes cold start in 2s and immediately grants req 1.
        let acts = sched.on_swap_done("a", 1, SwapOutcome::Ready, t0 + Duration::from_secs(2));
        assert!(acts.contains(&SchedulerAction::GrantServe {
            id: 1,
            model: "a".into()
        }));

        // At t=5s (3s into `a`'s 10s turn), interactive caller asks for `b`.
        let acts = sched.on_request(req(2, "b", 0, "alice"), t0 + Duration::from_secs(5));
        assert!(!acts.iter().any(|a| matches!(a, SchedulerAction::StartSwap { .. })));
        assert_eq!(
            sched.report(t0 + Duration::from_secs(5)).models[0].door_closed_for,
            ""
        );

        // At t=12s (`a` has had its full 10s turn while `req 1` is still running), tick closes `a`'s door for `b`.
        let acts = sched.on_tick(t0 + Duration::from_secs(12));
        assert!(!acts.iter().any(|a| matches!(
            a,
            SchedulerAction::StartSwap { .. } | SchedulerAction::GrantServe { .. }
        )));
        let rep = sched.report(t0 + Duration::from_secs(12));
        assert_eq!(rep.models[0].door_closed_for, "b");
        assert!(rep.models[0].held);

        // New request for `a` at t=13s must queue behind closed door instead of starting!
        let acts = sched.on_request(req(3, "a", 1, "agent-1"), t0 + Duration::from_secs(13));
        assert!(!acts.iter().any(|a| matches!(a, SchedulerAction::GrantServe { .. })));

        // At t=14s, `req 1` finishes draining -> swap `a -> b` starts immediately!
        let acts = sched.on_serve_done("a", "agent-1", false, t0 + Duration::from_secs(14));
        assert!(acts.contains(&SchedulerAction::StartSwap {
            model: "b".into(),
            generation: 2,
            evict: vec!["a".into()],
        }));

        // Simulate `a` sleeping and `b` waking in 8s (t=22s).
        sched.set_worker_state("a", WorkerRuntimeState::Sleeping(2));
        let acts = sched.on_swap_done("b", 2, SwapOutcome::Ready, t0 + Duration::from_secs(22));
        assert!(acts.contains(&SchedulerAction::GrantServe {
            id: 2,
            model: "b".into()
        }));

        // Verify directional swap cost `a>b` was learned (8.0s) and `door_closed_seconds` recorded 2.0s.
        let rep = sched.report(t0 + Duration::from_secs(22));
        assert_eq!(rep.swaps, 1);
        assert!((rep.door_closed_seconds - 2.0).abs() < 1e-6);
        assert_eq!(rep.pairs.len(), 1);
        assert_eq!(rep.pairs[0].from, vec!["a"]);
        assert_eq!(rep.pairs[0].to, "b");
        assert!((rep.pairs[0].swap_cost_seconds - 8.0).abs() < 1e-6);
    }

    #[test]
    fn quick_release_fires_once_per_cooldown_for_same_caller_switching_models() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.a]
core = "a"
[models.b]
core = "b"
[scheduler]
min_turn = "20s"
idle_release_by_band = ["2s", "5s", "10s"]
quick_release = "300ms"
quick_cooldown = "30s"
"#,
        )
        .unwrap();
        let mut sched = TurnsScheduler::from_catalogue(&cat);
        let t0 = Instant::now();
        sched.on_request(req(1, "a", 0, "alice"), t0);
        sched.on_swap_done("a", 1, SwapOutcome::Ready, t0 + Duration::from_secs(1));
        // `alice` finishes on `a` at t=2s.
        sched.on_serve_done("a", "alice", false, t0 + Duration::from_secs(2));

        // `alice` immediately asks for `b` at t=2.1s: should release after 300ms (t=2.3s), well before 2s band-0 idle release!
        sched.on_request(req(2, "b", 0, "alice"), t0 + Duration::from_millis(2100));
        assert_eq!(sched.next_tick(), Some(t0 + Duration::from_millis(2300)));
        let acts = sched.on_tick(t0 + Duration::from_millis(2300));
        assert!(acts.iter().any(|a| matches!(a, SchedulerAction::StartSwap { model, .. } if model == "b")));
        assert_eq!(sched.report(t0 + Duration::from_millis(2300)).quick_releases, 1);

        // `b` finishes swap at t=3s, serves `alice` until t=4s.
        sched.set_worker_state("a", WorkerRuntimeState::Sleeping(1));
        sched.on_swap_done("b", 2, SwapOutcome::Ready, t0 + Duration::from_secs(3));
        sched.on_serve_done("b", "alice", false, t0 + Duration::from_secs(4));

        // `alice` switches back to `a` at t=4.1s (within 30s cooldown): must wait full 2s band-0 idle release (t=6s)!
        sched.on_request(req(3, "a", 0, "alice"), t0 + Duration::from_millis(4100));
        assert_eq!(sched.next_tick(), Some(t0 + Duration::from_secs(6)));
    }

    #[test]
    fn intra_band_caller_round_robin_prevents_flood_starvation() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.a]
core = "a"
max_concurrency = 1
"#,
        )
        .unwrap();
        let mut sched = TurnsScheduler::from_catalogue(&cat);
        let t0 = Instant::now();
        sched.set_worker_state("a", WorkerRuntimeState::Ready);

        // Flooder holds the single slot; queues 3 more while bob queues 1.
        let acts = sched.on_request(req(1, "a", 1, "flooder"), t0);
        assert!(acts.contains(&SchedulerAction::GrantServe { id: 1, model: "a".into() }));
        sched.on_request(req(2, "a", 1, "flooder"), t0 + Duration::from_millis(10));
        sched.on_request(req(3, "a", 1, "flooder"), t0 + Duration::from_millis(20));
        sched.on_request(req(4, "a", 1, "bob"), t0 + Duration::from_millis(30));

        // First slot completion (`flooder` just finished -> rotated behind `bob`!) serves `bob` (id=4)!
        let acts = sched.on_serve_done("a", "flooder", false, t0 + Duration::from_secs(1));
        assert!(acts.contains(&SchedulerAction::GrantServe { id: 4, model: "a".into() }));

        // Next slot completion after `bob` finishes serves `flooder`'s earliest queued (id=2)!
        let acts = sched.on_serve_done("a", "bob", false, t0 + Duration::from_secs(2));
        assert!(acts.contains(&SchedulerAction::GrantServe { id: 2, model: "a".into() }));
    }

    #[test]
    fn keep_one_copy_protects_last_serving_replica_and_allows_evicting_redundant_replica() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[pools]
gpu0 = 10
gpu1 = 10
[models.rep0]
core = "r0"
capacities = { gpu0 = 10 }
[models.rep1]
core = "r1"
capacities = { gpu1 = 10 }
[models.big]
core = "big"
capacities = { gpu0 = 10 }
[scheduler]
min_turn = "1s"
idle_release_by_band = ["100ms"]
keep_one_copy = [["rep0", "rep1"]]
"#,
        )
        .unwrap();
        let mut sched = TurnsScheduler::from_catalogue(&cat);
        let t0 = Instant::now();
        // Only `rep0` is Ready: `big` wants `gpu0` -> blocked because `rep0` is the sole serving copy!
        sched.set_worker_state("rep0", WorkerRuntimeState::Ready);
        let acts = sched.on_request(req(1, "big", 0, "alice"), t0);
        assert!(!acts.iter().any(|a| matches!(a, SchedulerAction::StartSwap { .. })));
        assert_eq!(sched.report(t0).models.iter().find(|m| m.model == "rep0").unwrap().disruption, "never");

        // Now `rep1` becomes Ready on `gpu1`: `rep0` is no longer the sole copy, so `big` can evict `rep0`!
        sched.set_worker_state("rep1", WorkerRuntimeState::Ready);
        let acts = sched.on_tick(t0 + Duration::from_secs(2));
        assert!(acts.contains(&SchedulerAction::StartSwap {
            model: "big".into(),
            generation: 1,
            evict: vec!["rep0".into()],
        }));
    }

    #[test]
    fn wake_classes_and_preempt_and_fail_backoff_behave_deterministically() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.a]
core = "a"
[models.b]
core = "b"
[keys.farm]
token = "tok"
band = 0
wake_classes = ["interactive"]
[scheduler]
min_turn = "2s"
default_swap_cost = "1s"
fail_backoff = "30s"
max_fail_backoff = "120s"
classes = { interactive = 0, batch = 2 }
preempt = { after = "5s", max_replays = 2 }
"#,
        )
        .unwrap();
        let mut sched = TurnsScheduler::from_catalogue(&cat);
        let t0 = Instant::now();

        // 1. `wake_classes`: `farm` sending `batch` to unloaded `a` gets immediate NotLoaded rejection.
        assert!(is_loaded_only(&cat.scheduler, Some("farm"), false, Some("batch")));
        assert!(!is_loaded_only(&cat.scheduler, Some("farm"), false, Some("interactive")));
        assert!(!is_loaded_only(&cat.scheduler, Some("farm"), true, Some("batch")));

        let mut lo_req = req(1, "a", 2, "farm");
        lo_req.loaded_only = true;
        let acts = sched.on_request(lo_req, t0);
        assert!(acts.iter().any(|a| matches!(
            a,
            SchedulerAction::RejectAdmission { rejection: AdmissionRejection::NotLoaded(_), .. }
        )));

        // 2. Preemption: start `a` with uncommitted band-2 request, then band-0 waits on `b`.
        sched.set_worker_state("a", WorkerRuntimeState::Ready);
        let tracker = RunTracker::new(2, 2, 0);
        let mut bg = req(2, "a", 2, "worker");
        bg.run = Some(tracker.clone());
        sched.on_request(bg, t0);

        sched.on_request(req(3, "b", 0, "alice"), t0 + Duration::from_secs(3));
        // Door closes at t=3s (turn >= 2s), preempt scheduled for t=3s + 5s = 8s.
        assert_eq!(sched.next_tick(), Some(t0 + Duration::from_secs(8)));
        let acts = sched.on_tick(t0 + Duration::from_secs(8));
        assert!(acts.iter().any(|a| matches!(
            a,
            SchedulerAction::PreemptRequest { id: 2, model, replay: 1, for_model, .. }
            if model == "a" && for_model == "b"
        )));
        assert!(tracker.is_preempted());
        assert!(!tracker.commit());

        // 3. `b` swaps in once `a` drains, and fails start -> enters 30s backoff, then 60s on second failure.
        let acts = sched.on_serve_done("a", "worker", false, t0 + Duration::from_secs(8));
        assert!(acts.iter().any(|a| matches!(a, SchedulerAction::StartSwap { model, generation: 1, .. } if model == "b")));
        sched.set_worker_state("a", WorkerRuntimeState::Sleeping(2));
        let acts = sched.on_swap_done(
            "b",
            1,
            SwapOutcome::Failed("OOM".into()),
            t0 + Duration::from_secs(9),
        );
        assert!(acts.iter().any(|a| matches!(
            a,
            SchedulerAction::GrantError { id: 3, error }
            if error.reason == WaitReason::StartFailed && error.retry_after == Duration::from_secs(30)
        )));

        // Immediate retry at t=10s fails fast with 29s Retry-After without starting a swap!
        let acts = sched.on_request(req(4, "b", 0, "alice"), t0 + Duration::from_secs(10));
        assert!(acts.iter().any(|a| matches!(
            a,
            SchedulerAction::GrantError { id: 4, error }
            if error.reason == WaitReason::StartFailed && error.retry_after == Duration::from_secs(29)
        )));
    }

    #[test]
    fn slow_swap_waits_until_half_queue_timeout_and_make_room_sheds_lower_bands() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.a]
core = "a"
[models.b]
core = "b"
[scheduler]
min_turn = "2s"
turn_factor = 1.0
max_turn_swap = "10s"
swap_cost = { "a>b" = "25s" }
queue_timeout = ["80s", "120s", "300s"]
max_queued = 2
person_guard = { concurrency = 2, window = "60s" }
"#,
        )
        .unwrap();
        let mut sched = TurnsScheduler::from_catalogue(&cat);
        let t0 = Instant::now();

        // Start `a` with an active request, and record a band-0 person on `b` earlier to verify `person_guard`.
        sched.set_worker_state("b", WorkerRuntimeState::Ready);
        sched.on_request(req(100, "b", 0, "person"), t0);
        sched.on_serve_done("b", "person", false, t0 + Duration::from_secs(1));
        sched.set_worker_state("b", WorkerRuntimeState::Sleeping(2));

        sched.set_worker_state("a", WorkerRuntimeState::Ready);
        sched.on_request(req(1, "a", 1, "agent"), t0 + Duration::from_secs(1));
        // `person_guard` caps `a`'s effective limit to 2 while within 60s of band-0 activity on `b`!
        assert_eq!(
            sched
                .report(t0 + Duration::from_secs(2))
                .models
                .iter()
                .find(|m| m.model == "a")
                .unwrap()
                .limit,
            2
        );

        // At t=5s, band-0 user asks for `b`. At t=30s (`a`'s 25s turn has expired, 1s+25s=26s),
        // `a>b` swap cost (25s) > `max_turn_swap` (10s), so `a`'s door stays OPEN until
        // `t = 5s + 80s/2 = 45s`!
        sched.on_request(req(2, "b", 0, "alice"), t0 + Duration::from_secs(5));
        sched.on_tick(t0 + Duration::from_secs(30));
        assert_eq!(
            sched.report(t0 + Duration::from_secs(30)).models[0].door_closed_for,
            ""
        );

        // At t=45s (half of 80s band-0 queue_timeout), starvation escape closes `a`'s door anyway!
        sched.on_tick(t0 + Duration::from_secs(45));
        assert_eq!(
            sched.report(t0 + Duration::from_secs(45)).models[0].door_closed_for,
            "b"
        );

        // Fill queue (`max_queued = 2`: currently holds `req 2` (band 0)). Add `req 3` (band 2).
        sched.on_request(req(3, "a", 2, "bg"), t0 + Duration::from_secs(46));
        // Now queue has 2 items (`req 2` band 0, `req 3` band 2). Arriving `req 4` (band 1) evicts
        // `req 3` (band 2) with `QueueFull`!
        let acts = sched.on_request(req(4, "b", 1, "agent-2"), t0 + Duration::from_secs(47));
        assert!(acts.iter().any(|a| matches!(
            a,
            SchedulerAction::GrantError { id: 3, error } if error.reason == WaitReason::QueueFull
        )));

        // Arriving `req 5` (band 2) cannot evict band 0 or band 1 -> rejected itself with `QueueFull`!
        let acts = sched.on_request(req(5, "a", 2, "bg-2"), t0 + Duration::from_secs(48));
        assert!(acts.iter().any(|a| matches!(
            a,
            SchedulerAction::GrantError { id: 5, error } if error.reason == WaitReason::QueueFull
        )));
    }

    #[test]
    fn classify_request_and_learned_adopt_preserve_multi_tenant_and_reload_invariants() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.a]
core = "a"
[models.b]
core = "b"
[keys.gateway]
token = "gw"
band = 0
[scheduler]
caller_header = "X-Flare-Caller"
classes = { interactive = 0, agent = 1, batch = 2 }
"#,
        )
        .unwrap();

        // Listed gateway key (band 0) can lower to band 2 via class header and forward `X-Flare-Caller`.
        let (band, caller) = classify_request(
            &cat.scheduler,
            Some("gateway"),
            None,
            Some("batch"),
            Some("user-42"),
        );
        assert_eq!(band, 2);
        assert_eq!(caller, "user-42");

        // Unlisted key (default_band = 1) CANNOT escalate to band 0 via `"interactive"` and cannot spoof `X-Flare-Caller`!
        let (band2, caller2) = classify_request(
            &cat.scheduler,
            Some("guest"),
            None,
            Some("interactive"),
            Some("spoofed"),
        );
        assert_eq!(band2, 1);
        assert_eq!(caller2, "guest");

        // Learned swap costs and failure backoffs survive `learned()` -> `adopt()` across reload.
        let mut s1 = TurnsScheduler::from_catalogue(&cat);
        let t0 = Instant::now();
        s1.on_request(req(1, "a", 0, "gateway"), t0);
        s1.on_swap_done("a", 1, SwapOutcome::Ready, t0 + Duration::from_secs(3));
        s1.on_serve_done("a", "gateway", false, t0 + Duration::from_secs(4));
        s1.on_request(req(2, "b", 0, "gateway"), t0 + Duration::from_secs(20));
        s1.set_worker_state("a", WorkerRuntimeState::Sleeping(2));
        s1.on_swap_done("b", 2, SwapOutcome::Ready, t0 + Duration::from_secs(26));

        let learned = s1.learned(t0 + Duration::from_secs(26));
        let mut s2 = TurnsScheduler::from_catalogue(&cat);
        s2.adopt(learned, |id| Some(id.to_owned()));
        assert_eq!(
            s2.swap_cost_from(&["a".to_owned()], "b"),
            Duration::from_secs(6)
        );
        assert_eq!(s2.report(t0 + Duration::from_secs(26)).swaps, 1);
    }
}
