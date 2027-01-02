// SPDX-License-Identifier: Apache-2.0
//! Asynchronous HTTP/1.1 + HTTP/2 multi-model swap server, streaming SSE proxy, pre-first-token
//! preemption hold-writer, and `TurnsScheduler` event-loop actor.

use crate::swap::{
    alias_group::{
        ALIAS_GROUP_DOWN_DURATION, AliasGroupRouter, HEADER_ALIAS_GROUP, HEADER_ANSWERED_BY,
        format_model_not_found_body, rewrite_json_model_field,
    },
    config::SwapCatalogue,
    observability::SwapMetrics,
    timings::{
        SseTimingsScanner, extract_timings_from_json_bytes, is_sse_comments_only,
        maybe_inject_synthesized_timings,
    },
    turns::{
        AdmissionRejection, NotLoadedError, RequestId, RunTracker, SchedulerAction,
        SchedulerReport, SwapOutcome, SwapRequest, SwapScheduler, WaitError, WorkerRuntimeState,
        classify_request, is_loaded_only,
    },
    worker::{FlareWorkerManager, WorkerBackend},
};
use bytes::Bytes;
use http::{HeaderMap, HeaderValue, Method, Request, Response, StatusCode};
use http_body_util::{BodyExt, Full, Limited};
use hyper::{
    body::{Body, Frame, Incoming},
    service::service_fn,
};
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::{TokioExecutor, TokioIo},
    server::conn::auto::Builder as AutoServerBuilder,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    io,
    net::SocketAddr,
    path::PathBuf,
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::{
    net::TcpListener,
    sync::{mpsc, oneshot, watch},
};

/// Streamed HTTP response body backed by a bounded `tokio::sync::mpsc::Receiver` or an immediate
/// buffered `Bytes` payload.
pub enum SwapBody {
    Buffered(Full<Bytes>),
    Stream(mpsc::Receiver<Result<Frame<Bytes>, io::Error>>),
}

impl Body for SwapBody {
    type Data = Bytes;
    type Error = io::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match &mut *self {
            Self::Buffered(full) => Pin::new(full)
                .poll_frame(cx)
                .map_err(|never| match never {}),
            Self::Stream(rx) => rx.poll_recv(cx),
        }
    }
}

fn json_response(status: StatusCode, body: impl Into<Bytes>) -> Response<SwapBody> {
    Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, "application/json")
        .body(SwapBody::Buffered(Full::new(body.into())))
        .unwrap()
}

fn text_response(
    status: StatusCode,
    content_type: &'static str,
    body: impl Into<Bytes>,
) -> Response<SwapBody> {
    Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, content_type)
        .body(SwapBody::Buffered(Full::new(body.into())))
        .unwrap()
}

enum ActorCmd {
    SubmitRequest {
        req: SwapRequest,
        admit_tx: oneshot::Sender<Result<(), AdmissionRejection>>,
        grant_tx: oneshot::Sender<Result<String, GrantFailure>>,
        preempt_tx: Option<oneshot::Sender<()>>,
    },
    CancelRequest {
        id: RequestId,
    },
    ServeDone {
        model: String,
        caller: String,
        loaded_only: bool,
    },
    SwapFinished {
        model: String,
        generation: u64,
        outcome: SwapOutcome,
    },
    WarmHome {
        home: String,
        answering: String,
        forced_band: Option<usize>,
    },
    Unload {
        targets: Vec<String>,
        reply: oneshot::Sender<Vec<String>>,
    },
    Report {
        reply: oneshot::Sender<Option<SchedulerReport>>,
    },
    Shutdown {
        reply: oneshot::Sender<()>,
    },
}

#[derive(Clone, Debug)]
enum GrantFailure {
    Wait(WaitError),
    NotLoaded(NotLoadedError),
}

struct WaiterChannels {
    grant_tx: Option<oneshot::Sender<Result<String, GrantFailure>>>,
    preempt_tx: Option<oneshot::Sender<()>>,
}

/// Running multi-model swap server handle.
pub struct SwapServerHandle {
    local_addr: SocketAddr,
    shutdown_tx: watch::Sender<bool>,
    actor_tx: mpsc::UnboundedSender<ActorCmd>,
    join: Option<tokio::task::JoinHandle<()>>,
}

impl SwapServerHandle {
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub async fn shutdown(mut self) {
        let (tx, rx) = oneshot::channel();
        let _ = self.actor_tx.send(ActorCmd::Shutdown { reply: tx });
        let _ = rx.await;
        let _ = self.shutdown_tx.send(true);
        if let Some(handle) = self.join.take() {
            let _ = handle.await;
        }
    }
}

struct ResolvedAuth {
    master_key: Option<String>,
    /// Token -> key name declared in `[keys.<name>]`.
    named_tokens: BTreeMap<String, String>,
}

impl ResolvedAuth {
    fn from_catalogue(cat: &SwapCatalogue) -> Result<Self, String> {
        let master_key = match (&cat.listen.api_key, &cat.listen.api_key_file) {
            (Some(k), _) => Some(k.clone()),
            (None, Some(path)) => {
                let raw = fs::read_to_string(path)
                    .map_err(|e| format!("listen.api_key_file ({}): {e}", path.display()))?;
                let trimmed = raw.trim().to_owned();
                (!trimmed.is_empty()).then_some(trimmed)
            }
            (None, None) => None,
        };
        let mut named_tokens = BTreeMap::new();
        for (name, entry) in &cat.keys {
            let tok = match (&entry.token, &entry.token_file) {
                (Some(t), _) => t.clone(),
                (None, Some(path)) => fs::read_to_string(path)
                    .map_err(|e| format!("keys.{name}.token_file ({}): {e}", path.display()))?
                    .trim()
                    .to_owned(),
                (None, None) => continue,
            };
            if !tok.is_empty() {
                named_tokens.insert(tok, name.clone());
            }
        }
        Ok(Self {
            master_key,
            named_tokens,
        })
    }

    fn requires_auth(&self) -> bool {
        self.master_key.is_some() || !self.named_tokens.is_empty()
    }

    /// Authenticate request headers (`Authorization: Bearer` and/or `x-api-key`). Returns
    /// `Ok(Some(key_name))` for a named key, `Ok(None)` for master key or unauthenticated server,
    /// and `Err(())` when credentials are missing, malformed, conflicting, or invalid.
    fn authorize(&self, headers: &HeaderMap) -> Result<Option<String>, ()> {
        let mut presented: Vec<&str> = Vec::new();
        for val in headers.get_all(http::header::AUTHORIZATION) {
            let s = val.to_str().map_err(|_| ())?.trim();
            let Some(rest) = s.strip_prefix("Bearer ").or_else(|| s.strip_prefix("bearer ")) else {
                return Err(());
            };
            let tok = rest.trim();
            if tok.is_empty() {
                return Err(());
            }
            presented.push(tok);
        }
        for val in headers.get_all("x-api-key") {
            let tok = val.to_str().map_err(|_| ())?.trim();
            if tok.is_empty() {
                return Err(());
            }
            presented.push(tok);
        }

        if !self.requires_auth() {
            let first = presented.first().copied();
            return Ok(first.and_then(|t| self.named_tokens.get(t).cloned()));
        }

        if presented.is_empty() {
            return Err(());
        }
        let mut matched_key_name: Option<String> = None;
        for tok in presented {
            if let Some(name) = self.named_tokens.get(tok) {
                if let Some(prev) = &matched_key_name
                    && prev != name
                {
                    return Err(());
                }
                matched_key_name = Some(name.clone());
            } else if self.master_key.as_deref() == Some(tok) {
                // Valid master serving key.
            } else {
                return Err(());
            }
        }
        Ok(matched_key_name)
    }
}

struct SharedServerState {
    catalogue: SwapCatalogue,
    auth: ResolvedAuth,
    router: AliasGroupRouter,
    workers: Arc<dyn WorkerBackend>,
    metrics: Arc<SwapMetrics>,
    actor_tx: mpsc::UnboundedSender<ActorCmd>,
    proxy_client: Client<HttpConnector, Full<Bytes>>,
    next_req_id: AtomicU64,
    cached_report: Mutex<Option<(SchedulerReport, Instant)>>,
}

/// Multi-model turn-based swap server entry point.
pub struct SwapServer;

impl SwapServer {
    /// Run `flare swap` synchronously on an owned multi-thread Tokio runtime until `stop` becomes
    /// `true`.
    pub fn serve_until_stopped(
        catalogue: SwapCatalogue,
        flare_binary: PathBuf,
        global_config_path: Option<PathBuf>,
        stop: &'static std::sync::atomic::AtomicBool,
    ) -> Result<(), String> {
        let rt = tokio::runtime::Builder::new_multi_thread()
            .enable_io()
            .enable_time()
            .thread_name("flare-swap")
            .build()
            .map_err(|e| format!("failed to initialize Tokio runtime: {e}"))?;
        rt.block_on(async move {
            let handle = Self::start(catalogue, flare_binary, global_config_path).await?;
            eprintln!("flare swap listening on http://{}", handle.local_addr());
            while !stop.load(Ordering::Relaxed) {
                tokio::time::sleep(Duration::from_millis(100)).await;
            }
            handle.shutdown().await;
            Ok(())
        })
    }

    /// Start `flare swap` with child `flare run` / endpoint lifecycle management.
    pub async fn start(
        catalogue: SwapCatalogue,
        flare_binary: PathBuf,
        global_config_path: Option<PathBuf>,
    ) -> Result<SwapServerHandle, String> {
        let model_ids: Vec<&str> = catalogue.models.keys().map(String::as_str).collect();
        let metrics = Arc::new(SwapMetrics::new(model_ids));
        let workers = Arc::new(FlareWorkerManager::new(
            catalogue.clone(),
            flare_binary,
            global_config_path,
            metrics.clone(),
        )?);
        Self::start_with_backend(catalogue, workers, metrics).await
    }

    /// Start `flare swap` with a custom `WorkerBackend` (used by live server and deterministic tests).
    pub async fn start_with_backend(
        catalogue: SwapCatalogue,
        workers: Arc<dyn WorkerBackend>,
        metrics: Arc<SwapMetrics>,
    ) -> Result<SwapServerHandle, String> {
        let auth = ResolvedAuth::from_catalogue(&catalogue)?;
        let bind_addr = SocketAddr::new(catalogue.listen.host, catalogue.listen.port);
        let listener = TcpListener::bind(bind_addr)
            .await
            .map_err(|e| format!("cannot bind {bind_addr}: {e}"))?;
        let local_addr = listener
            .local_addr()
            .map_err(|e| format!("cannot read bound address: {e}"))?;

        let (actor_tx, actor_rx) = mpsc::unbounded_channel();
        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(Duration::from_secs(3)));
        connector.set_nodelay(true);
        let proxy_client = Client::builder(TokioExecutor::new()).build(connector);

        let shared = Arc::new(SharedServerState {
            catalogue: catalogue.clone(),
            auth,
            router: AliasGroupRouter::new(catalogue.clone()),
            workers: workers.clone(),
            metrics,
            actor_tx: actor_tx.clone(),
            proxy_client,
            next_req_id: AtomicU64::new(1),
            cached_report: Mutex::new(None),
        });

        tokio::spawn(run_scheduler_actor(
            catalogue.clone(),
            workers.clone(),
            actor_tx.clone(),
            actor_rx,
            shared.clone(),
        ));

        // Trigger background preload for any model configured with `preload = true`.
        for (model_id, entry) in &catalogue.models {
            if entry.preload {
                let _ = actor_tx.send(ActorCmd::WarmHome {
                    home: model_id.clone(),
                    answering: String::new(),
                    forced_band: Some(0),
                });
            }
        }

        let (shutdown_tx, mut shutdown_rx) = watch::channel(false);
        let server_shared = shared.clone();
        let join = tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = shutdown_rx.changed() => {
                        if *shutdown_rx.borrow() {
                            break;
                        }
                    }
                    accept_res = listener.accept() => {
                        let Ok((stream, _peer)) = accept_res else {
                            continue;
                        };
                        let _ = stream.set_nodelay(true);
                        let state = server_shared.clone();
                        tokio::spawn(async move {
                            let svc = service_fn(move |req: Request<Incoming>| {
                                let state = state.clone();
                                async move {
                                    Ok::<_, std::convert::Infallible>(handle_http_request(state, req).await)
                                }
                            });
                            let builder = AutoServerBuilder::new(TokioExecutor::new());
                            let _ = builder.serve_connection(TokioIo::new(stream), svc).await;
                        });
                    }
                }
            }
        });

        Ok(SwapServerHandle {
            local_addr,
            shutdown_tx,
            actor_tx,
            join: Some(join),
        })
    }
}

async fn run_scheduler_actor(
    catalogue: SwapCatalogue,
    workers: Arc<dyn WorkerBackend>,
    actor_tx: mpsc::UnboundedSender<ActorCmd>,
    mut actor_rx: mpsc::UnboundedReceiver<ActorCmd>,
    shared: Arc<SharedServerState>,
) {
    let mut scheduler = SwapScheduler::from_catalogue(&catalogue);
    let mut waiters: BTreeMap<RequestId, WaiterChannels> = BTreeMap::new();
    let mut swap_cancels: BTreeMap<u64, oneshot::Sender<()>> = BTreeMap::new();
    let has_any_ttl = catalogue.global_ttl.is_some()
        || catalogue.models.values().any(|m| m.ttl.is_some_and(|d| !d.is_zero()));
    let mut ttl_interval = tokio::time::interval(Duration::from_secs(1));
    ttl_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        // Refresh cached report snapshot for lock-free / fast alias-group inspection.
        let now = Instant::now();
        if let Some(rep) = scheduler.report(now) {
            *shared
                .cached_report
                .lock()
                .unwrap_or_else(|e| e.into_inner()) = Some((rep, now));
        }

        let next_deadline = scheduler.next_tick();

        tokio::select! {
            biased;
            cmd_opt = actor_rx.recv() => {
                let Some(cmd) = cmd_opt else {
                    break;
                };
                let now = Instant::now();
                match cmd {
                    ActorCmd::SubmitRequest { req, admit_tx, grant_tx, preempt_tx } => {
                        let id = req.id;
                        waiters.insert(id, WaiterChannels {
                            grant_tx: Some(grant_tx),
                            preempt_tx,
                        });
                        let actions = scheduler.on_request(req, now);
                        let mut admit_tx = Some(admit_tx);
                        for act in &actions {
                            match act {
                                SchedulerAction::Admit { .. } => {
                                    if let Some(tx) = admit_tx.take() {
                                        let _ = tx.send(Ok(()));
                                    }
                                }
                                SchedulerAction::RejectAdmission { rejection, .. } => {
                                    waiters.remove(&id);
                                    if let Some(tx) = admit_tx.take() {
                                        let _ = tx.send(Err(rejection.clone()));
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(tx) = admit_tx.take() {
                            let _ = tx.send(Ok(()));
                        }
                        dispatch_actions(
                            actions,
                            &mut scheduler,
                            &mut waiters,
                            &mut swap_cancels,
                            &workers,
                            &actor_tx,
                        );
                    }
                    ActorCmd::CancelRequest { id } => {
                        waiters.remove(&id);
                        let actions = scheduler.on_cancel(id, now);
                        dispatch_actions(
                            actions,
                            &mut scheduler,
                            &mut waiters,
                            &mut swap_cancels,
                            &workers,
                            &actor_tx,
                        );
                    }
                    ActorCmd::ServeDone { model, caller, loaded_only } => {
                        let actions = scheduler.on_serve_done(&model, &caller, loaded_only, now);
                        dispatch_actions(
                            actions,
                            &mut scheduler,
                            &mut waiters,
                            &mut swap_cancels,
                            &workers,
                            &actor_tx,
                        );
                    }
                    ActorCmd::SwapFinished { model, generation, outcome } => {
                        swap_cancels.remove(&generation);
                        // Sync all worker states in case victims transitioned to Sleeping or Stopped.
                        for (id, st) in workers.all_states() {
                            scheduler.set_worker_state(&id, st);
                        }
                        let actions = scheduler.on_swap_done(&model, generation, outcome, now);
                        dispatch_actions(
                            actions,
                            &mut scheduler,
                            &mut waiters,
                            &mut swap_cancels,
                            &workers,
                            &actor_tx,
                        );
                    }
                    ActorCmd::WarmHome { home, answering, forced_band } => {
                        if scheduler.worker_state(&home) == Some(WorkerRuntimeState::Ready) {
                            continue;
                        }
                        if let Some((evict, _, blocked)) = scheduler.preview_eviction(&home)
                            && (blocked || (!answering.is_empty() && evict.contains(&answering)))
                        {
                            continue;
                        }
                        let warm_id = u64::MAX - (now.elapsed().as_nanos() as u64 % 1_000_000);
                        let (grant_tx, grant_rx) = oneshot::channel();
                        waiters.insert(warm_id, WaiterChannels {
                            grant_tx: Some(grant_tx),
                            preempt_tx: None,
                        });
                        let actions = scheduler.on_request(SwapRequest {
                            id: warm_id,
                            model: home,
                            band: forced_band.unwrap_or(catalogue.scheduler.default_band),
                            caller: String::new(),
                            bytes: 0,
                            first_arrived: None,
                            loaded_only: false,
                            run: None,
                        }, now);
                        dispatch_actions(
                            actions,
                            &mut scheduler,
                            &mut waiters,
                            &mut swap_cancels,
                            &workers,
                            &actor_tx,
                        );
                        let tx_done = actor_tx.clone();
                        tokio::spawn(async move {
                            if let Ok(Ok(granted_model)) = grant_rx.await {
                                let _ = tx_done.send(ActorCmd::ServeDone {
                                    model: granted_model,
                                    caller: String::new(),
                                    loaded_only: true,
                                });
                            }
                        });
                    }
                    ActorCmd::Unload { targets, reply } => {
                        let resolved: Vec<String> = if targets.is_empty() {
                            catalogue.models.keys().cloned().collect()
                        } else {
                            targets
                        };
                        let actions = scheduler.on_unload(&resolved, Duration::from_secs(30), now);
                        dispatch_actions(
                            actions,
                            &mut scheduler,
                            &mut waiters,
                            &mut swap_cancels,
                            &workers,
                            &actor_tx,
                        );
                        let _ = reply.send(resolved);
                    }
                    ActorCmd::Report { reply } => {
                        let _ = reply.send(scheduler.report(now));
                    }
                    ActorCmd::Shutdown { reply } => {
                        let actions = scheduler.on_shutdown();
                        dispatch_actions(
                            actions,
                            &mut scheduler,
                            &mut waiters,
                            &mut swap_cancels,
                            &workers,
                            &actor_tx,
                        );
                        workers.shutdown_all();
                        let _ = reply.send(());
                        break;
                    }
                }
            }
            _ = async {
                match next_deadline {
                    Some(instant) => tokio::time::sleep_until(tokio::time::Instant::from_std(instant)).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                let actions = scheduler.on_tick(Instant::now());
                dispatch_actions(
                    actions,
                    &mut scheduler,
                    &mut waiters,
                    &mut swap_cancels,
                    &workers,
                    &actor_tx,
                );
            }
            _ = ttl_interval.tick(), if has_any_ttl => {
                let now = Instant::now();
                let mut idle_expired = Vec::new();
                for id in catalogue.models.keys() {
                    let Some(ttl) = catalogue.effective_ttl(id) else {
                        continue;
                    };
                    if scheduler.worker_state(id) == Some(WorkerRuntimeState::Ready)
                        && scheduler.in_flight(id) == 0
                        && scheduler
                            .last_active(id)
                            .is_some_and(|last| now.saturating_duration_since(last) >= ttl)
                    {
                        idle_expired.push(id.clone());
                    }
                }
                if !idle_expired.is_empty() {
                    let actions = scheduler.on_unload(&idle_expired, Duration::from_secs(30), now);
                    dispatch_actions(
                        actions,
                        &mut scheduler,
                        &mut waiters,
                        &mut swap_cancels,
                        &workers,
                        &actor_tx,
                    );
                }
            }
        }
    }
}

fn dispatch_actions(
    actions: Vec<SchedulerAction>,
    scheduler: &mut SwapScheduler,
    waiters: &mut BTreeMap<RequestId, WaiterChannels>,
    swap_cancels: &mut BTreeMap<u64, oneshot::Sender<()>>,
    workers: &Arc<dyn WorkerBackend>,
    actor_tx: &mpsc::UnboundedSender<ActorCmd>,
) {
    for action in actions {
        match action {
            SchedulerAction::Admit { .. }
            | SchedulerAction::RejectAdmission { .. }
            | SchedulerAction::QueuePosition { .. } => {}
            SchedulerAction::RejectNotLoaded { id, error } => {
                if let Some(mut ch) = waiters.remove(&id)
                    && let Some(tx) = ch.grant_tx.take()
                {
                    let _ = tx.send(Err(GrantFailure::NotLoaded(error)));
                }
            }
            SchedulerAction::GrantServe { id, model } => {
                if let Some(ch) = waiters.get_mut(&id) {
                    if let Some(tx) = ch.grant_tx.take() {
                        if tx.send(Ok(model.clone())).is_err() {
                            // Caller disconnected right at grant boundary: release the slot immediately.
                            let _ = actor_tx.send(ActorCmd::ServeDone {
                                model,
                                caller: String::new(),
                                loaded_only: true,
                            });
                            waiters.remove(&id);
                        } else if ch.preempt_tx.is_none() {
                            waiters.remove(&id);
                        }
                    }
                }
            }
            SchedulerAction::GrantError { id, error } => {
                if let Some(mut ch) = waiters.remove(&id)
                    && let Some(tx) = ch.grant_tx.take()
                {
                    let _ = tx.send(Err(GrantFailure::Wait(error)));
                }
            }
            SchedulerAction::PreemptRequest { id, .. } => {
                if let Some(mut ch) = waiters.remove(&id)
                    && let Some(tx) = ch.preempt_tx.take()
                {
                    let _ = tx.send(());
                }
            }
            SchedulerAction::StartSwap {
                model,
                generation,
                evict,
            } => {
                for v in &evict {
                    scheduler.set_worker_state(v, WorkerRuntimeState::Stopping);
                }
                scheduler.set_worker_state(&model, WorkerRuntimeState::Starting);
                let (cancel_tx, mut cancel_rx) = oneshot::channel();
                swap_cancels.insert(generation, cancel_tx);

                let workers_clone = workers.clone();
                let tx_clone = actor_tx.clone();
                tokio::spawn(async move {
                    let swap_fut = async {
                        for victim in &evict {
                            if let Err(e) = workers_clone.sleep_or_stop(victim, None).await {
                                return SwapOutcome::Failed(format!(
                                    "cannot free capacity from {victim}: {e}"
                                ));
                            }
                        }
                        workers_clone.start_or_wake(&model).await
                    };
                    tokio::select! {
                        _ = &mut cancel_rx => {}
                        outcome = swap_fut => {
                            let _ = tx_clone.send(ActorCmd::SwapFinished {
                                model,
                                generation,
                                outcome,
                            });
                        }
                    }
                });
            }
            SchedulerAction::CancelSwap { generation, .. } => {
                if let Some(tx) = swap_cancels.remove(&generation) {
                    let _ = tx.send(());
                }
            }
            SchedulerAction::StopModels { models, timeout } => {
                for m in &models {
                    scheduler.set_worker_state(m, WorkerRuntimeState::Stopping);
                }
                let workers_clone = workers.clone();
                let tx_clone = actor_tx.clone();
                tokio::spawn(async move {
                    for m in models {
                        let _ = workers_clone.sleep_or_stop(&m, Some(timeout)).await;
                        // Trigger an empty ServeDone-free reconciliation via Report/SwapFinished sync.
                        let _ = tx_clone.send(ActorCmd::SwapFinished {
                            model: m,
                            generation: 0,
                            outcome: SwapOutcome::Busy,
                        });
                    }
                });
            }
        }
    }
}

async fn handle_http_request(
    state: Arc<SharedServerState>,
    req: Request<Incoming>,
) -> Response<SwapBody> {
    let method = req.method().clone();
    let path = req.uri().path().to_owned();
    let query = req.uri().query().unwrap_or("").to_owned();

    // Unauthenticated health and Prometheus metrics endpoints (matching `helios/src/server.rs`).
    if method == Method::GET && path == "/health" {
        let snaps = state.workers.snapshots();
        let ready = snaps
            .iter()
            .filter(|w| w.state == WorkerRuntimeState::Ready)
            .count();
        let sleeping = snaps
            .iter()
            .filter(|w| matches!(w.state, WorkerRuntimeState::Sleeping(_)))
            .count();
        return json_response(
            StatusCode::OK,
            json!({
                "status": "ok",
                "models_ready": ready,
                "models_sleeping": sleeping,
                "models_total": snaps.len(),
            })
            .to_string(),
        );
    }

    if method == Method::GET && path == "/metrics" {
        let rep = fetch_live_report(&state).await;
        let snaps = state.workers.snapshots();
        let wants_json = query.split('&').any(|kv| kv == "format=json")
            || (!query.split('&').any(|kv| kv == "format=prometheus")
                && req
                    .headers()
                    .get(http::header::ACCEPT)
                    .and_then(|v| v.to_str().ok())
                    .is_some_and(|acc| acc.starts_with("application/json")));
        if query
            .split('&')
            .any(|kv| kv.starts_with("format=") && kv != "format=json" && kv != "format=prometheus")
        {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({"error":{"message":"invalid format query parameter","type":"invalid_request_error","code":null}}).to_string(),
            );
        }
        return if wants_json {
            json_response(
                StatusCode::OK,
                state.metrics.render_json(rep.as_ref(), &snaps).to_string(),
            )
        } else {
            text_response(
                StatusCode::OK,
                "text/plain; version=0.0.4; charset=utf-8",
                state.metrics.render_prometheus(rep.as_ref(), &snaps),
            )
        };
    }

    // Authenticate all discovery, scheduler, administration, and inference routes.
    let Ok(authenticated_key_name) = state.auth.authorize(req.headers()) else {
        return json_response(
            StatusCode::UNAUTHORIZED,
            json!({
                "error": {
                    "message": "Invalid or missing API key.",
                    "type": "authentication_error",
                    "param": null,
                    "code": "invalid_api_key"
                }
            })
            .to_string(),
        );
    };

    if method == Method::GET && (path == "/v1/scheduler" || path == "/api/scheduler") {
        return match fetch_live_report(&state).await {
            Some(rep) => json_response(
                StatusCode::OK,
                serde_json::to_vec(&rep).unwrap_or_default(),
            ),
            None => json_response(
                StatusCode::NOT_FOUND,
                json!({
                    "error": {
                        "message": "active scheduler policy does not produce a turn report",
                        "type": "not_found_error",
                        "param": null,
                        "code": "scheduler_report_unavailable"
                    }
                })
                .to_string(),
            ),
        };
    }

    if method == Method::GET && path == "/v1/models" {
        return json_response(StatusCode::OK, state.workers.list_models_json().to_string());
    }

    if method == Method::GET
        && let Some(raw_model) = path.strip_prefix("/v1/models/")
        && !raw_model.is_empty()
    {
        let decoded = percent_decode(raw_model);
        return match state.workers.get_model_json(&decoded) {
            Some(card) => json_response(StatusCode::OK, card.to_string()),
            None => json_response(
                StatusCode::NOT_FOUND,
                format_model_not_found_body(&path, &decoded),
            ),
        };
    }

    if method == Method::POST
        && (path == "/v1/models/unload" || path.starts_with("/v1/models/unload/"))
    {
        let targets = if let Some(rest) = path.strip_prefix("/v1/models/unload/")
            && !rest.is_empty()
        {
            let decoded = percent_decode(rest);
            let Some(canonical) = state.catalogue.resolve_model_id(&decoded) else {
                return json_response(
                    StatusCode::NOT_FOUND,
                    format_model_not_found_body(&path, &decoded),
                );
            };
            vec![canonical.to_owned()]
        } else {
            Vec::new()
        };
        let (tx, rx) = oneshot::channel();
        let _ = state.actor_tx.send(ActorCmd::Unload { targets, reply: tx });
        let unloaded = rx.await.unwrap_or_default();
        return json_response(
            StatusCode::OK,
            json!({ "unloaded": unloaded }).to_string(),
        );
    }

    proxy_inference_request(state, req, authenticated_key_name).await
}

async fn fetch_live_report(state: &SharedServerState) -> Option<SchedulerReport> {
    let (tx, rx) = oneshot::channel();
    if state.actor_tx.send(ActorCmd::Report { reply: tx }).is_err() {
        return None;
    }
    let rep = rx.await.ok().flatten();
    if let Some(r) = &rep {
        *state
            .cached_report
            .lock()
            .unwrap_or_else(|e| e.into_inner()) = Some((r.clone(), Instant::now()));
    }
    rep
}

async fn proxy_inference_request(
    state: Arc<SharedServerState>,
    req: Request<Incoming>,
    authenticated_key_name: Option<String>,
) -> Response<SwapBody> {
    let (parts, incoming_body) = req.into_parts();
    let path = parts.uri.path().to_owned();
    let max_bytes = state.catalogue.listen.max_body_bytes as usize;
    let body_bytes = match Limited::new(incoming_body, max_bytes).collect().await {
        Ok(collected) => collected.to_bytes(),
        Err(err) => {
            let msg = err.to_string();
            let too_large = msg.contains("length limit exceeded");
            let status = if too_large {
                StatusCode::PAYLOAD_TOO_LARGE
            } else {
                StatusCode::BAD_REQUEST
            };
            let code = if too_large {
                "request_too_large"
            } else {
                "invalid_request_error"
            };
            return json_response(
                status,
                json!({"error":{"message":msg,"type":"invalid_request_error","param":null,"code":code}}).to_string(),
            );
        }
    };

    let content_type = parts
        .headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("");
    let is_json = content_type.is_empty()
        || content_type
            .to_ascii_lowercase()
            .contains("application/json");

    let queried_model = match extract_requested_model(&parts, &body_bytes, is_json) {
        Ok(Some(m)) => m,
        Ok(None) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({
                    "error": {
                        "message": "request must specify a non-empty string `model`",
                        "type": "invalid_request_error",
                        "param": "model",
                        "code": null
                    }
                })
                .to_string(),
            );
        }
        Err(bad_msg) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({
                    "error": {
                        "message": bad_msg,
                        "type": "invalid_request_error",
                        "param": null,
                        "code": null
                    }
                })
                .to_string(),
            );
        }
    };

    let auth_header_str = parts
        .headers
        .get(http::header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let band_header_val = parts
        .headers
        .get(&state.catalogue.scheduler.band_header)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let caller_header_val = state
        .catalogue
        .scheduler
        .caller_header
        .as_deref()
        .and_then(|h| parts.headers.get(h))
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);

    let mut force_primary_only = false;
    let mut excluded_models: Vec<String> = Vec::new();
    let mut last_held_error_resp: Option<Response<SwapBody>> = None;

    loop {
        let now = Instant::now();
        let worker_states = state.workers.all_states();
        let cached_rep = state
            .cached_report
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let rep_ref = cached_rep.as_ref().map(|(r, at)| (r, *at));

        let decision = match state.router.resolve(
            &queried_model,
            auth_header_str.as_deref(),
            is_json.then_some(body_bytes.as_ref()),
            force_primary_only,
            &excluded_models,
            &worker_states,
            rep_ref,
            now,
        ) {
            Ok(Some(dec)) => dec,
            Ok(None) => {
                return json_response(
                    StatusCode::NOT_FOUND,
                    format_model_not_found_body(&path, &queried_model),
                );
            }
            Err(unavail) => {
                if let Some(held) = last_held_error_resp {
                    return held;
                }
                let retry_secs = unavail
                    .retry_after
                    .as_secs()
                    .max(1)
                    .min(ALIAS_GROUP_DOWN_DURATION.as_secs().max(3600));
                let mut resp = json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({
                        "error": {
                            "message": unavail.message,
                            "type": "server_error",
                            "param": null,
                            "code": "model_unavailable"
                        }
                    })
                    .to_string(),
                );
                if let Ok(hv) = HeaderValue::from_str(&retry_secs.to_string()) {
                    resp.headers_mut().insert(http::header::RETRY_AFTER, hv);
                }
                if let Ok(hv) = HeaderValue::from_str(&unavail.group) {
                    resp.headers_mut().insert(HEADER_ALIAS_GROUP, hv);
                }
                return resp;
            }
        };

        if let Some(home) = &decision.warm_home {
            let _ = state.actor_tx.send(ActorCmd::WarmHome {
                home: home.clone(),
                answering: decision.target_model.clone(),
                forced_band: decision.forced_band,
            });
        }

        let outbound_body = if let Some(new_model) = &decision.rewrite_model_to
            && is_json
            && !body_bytes.is_empty()
        {
            match rewrite_json_model_field(&body_bytes, new_model) {
                Ok(rewritten) => Bytes::from(rewritten),
                Err(err) => {
                    state
                        .router
                        .release_reservation(&decision.target_model, decision.reservation_token);
                    return json_response(
                        StatusCode::BAD_REQUEST,
                        json!({"error":{"message":err,"type":"invalid_request_error"}}).to_string(),
                    );
                }
            }
        } else {
            body_bytes.clone()
        };

        let (band, caller) = classify_request(
            &state.catalogue.scheduler,
            authenticated_key_name.as_deref(),
            decision.forced_band,
            band_header_val.as_deref(),
            caller_header_val.as_deref(),
        );
        let loaded_only = is_loaded_only(
            &state.catalogue.scheduler,
            authenticated_key_name.as_deref(),
            decision.any_model_group,
            band_header_val.as_deref(),
        );

        let echo_model = (decision.alias_group.is_none() && queried_model != decision.target_model)
            .then_some(queried_model.as_str());
        let attempt_res = execute_scheduled_attempt(
            &state,
            &parts,
            outbound_body,
            &decision.target_model,
            echo_model,
            band,
            &caller,
            loaded_only,
        )
        .await;

        state
            .router
            .release_reservation(&decision.target_model, decision.reservation_token);

        match attempt_res {
            AttemptOutcome::Delivered(mut resp) => {
                if let Some(group_name) = &decision.alias_group {
                    if let Ok(hv) = HeaderValue::from_str(group_name) {
                        resp.headers_mut().insert(HEADER_ALIAS_GROUP, hv);
                    }
                    if let Ok(hv) = HeaderValue::from_str(&decision.target_model) {
                        resp.headers_mut().insert(HEADER_ANSWERED_BY, hv);
                    }
                }
                return resp;
            }
            AttemptOutcome::OverflowCopyRefused(resp) if decision.overflow_secondary => {
                force_primary_only = true;
                excluded_models.push(decision.target_model.clone());
                last_held_error_resp = Some(resp);
                continue;
            }
            AttemptOutcome::OverflowCopyRefused(resp) => return resp,
            AttemptOutcome::BackendUnavailable { reason, response }
                if decision.alias_group.is_some() =>
            {
                state
                    .router
                    .mark_down(&decision.target_model, reason, Instant::now());
                excluded_models.push(decision.target_model.clone());
                last_held_error_resp = Some(response);
                continue;
            }
            AttemptOutcome::BackendUnavailable { response, .. } => return response,
        }
    }
}

enum AttemptOutcome {
    Delivered(Response<SwapBody>),
    OverflowCopyRefused(Response<SwapBody>),
    BackendUnavailable {
        reason: String,
        response: Response<SwapBody>,
    },
}

#[allow(clippy::too_many_arguments)]
async fn execute_scheduled_attempt(
    state: &Arc<SharedServerState>,
    parts: &http::request::Parts,
    outbound_body: Bytes,
    target_model: &str,
    echo_model: Option<&str>,
    band: usize,
    caller: &str,
    loaded_only: bool,
) -> AttemptOutcome {
    let preempt_cfg = state.catalogue.scheduler.preempt;
    let preemptible = !preempt_cfg.after.is_zero()
        && band > 0
        && (outbound_body.len() as u64) <= preempt_cfg.max_body_bytes;
    let max_replays = if preemptible {
        preempt_cfg.max_replays
    } else {
        0
    };
    let first_arrival = Instant::now();

    for replay_idx in 0.. {
        let req_id = state.next_req_id.fetch_add(1, Ordering::Relaxed);
        let tracker = (preemptible && replay_idx < max_replays)
            .then(|| RunTracker::new(req_id, band, replay_idx));
        let (admit_tx, admit_rx) = oneshot::channel();
        let (grant_tx, grant_rx) = oneshot::channel();
        let (preempt_tx, mut preempt_rx) = oneshot::channel();

        let swap_req = SwapRequest {
            id: req_id,
            model: target_model.to_owned(),
            band,
            caller: caller.to_owned(),
            bytes: outbound_body.len() as u64,
            first_arrived: (replay_idx > 0).then_some(first_arrival),
            loaded_only,
            run: tracker.clone(),
        };

        if state
            .actor_tx
            .send(ActorCmd::SubmitRequest {
                req: swap_req,
                admit_tx,
                grant_tx,
                preempt_tx: tracker.is_some().then_some(preempt_tx),
            })
            .is_err()
        {
            return AttemptOutcome::BackendUnavailable {
                reason: "scheduler stopped".into(),
                response: json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error":{"message":"swap scheduler is shutting down","type":"server_error","code":"restarting"}}).to_string(),
                ),
            };
        }

        // Cancel cleanup guard if the client drops its HTTP connection while waiting in queue.
        struct QueueCancelGuard {
            tx: mpsc::UnboundedSender<ActorCmd>,
            id: RequestId,
            active: bool,
        }
        impl Drop for QueueCancelGuard {
            fn drop(&mut self) {
                if self.active {
                    let _ = self.tx.send(ActorCmd::CancelRequest { id: self.id });
                }
            }
        }
        let mut cancel_guard = QueueCancelGuard {
            tx: state.actor_tx.clone(),
            id: req_id,
            active: true,
        };

        match admit_rx.await {
            Ok(Ok(())) => {}
            Ok(Err(AdmissionRejection::ModelNotFound(m))) => {
                cancel_guard.active = false;
                return AttemptOutcome::Delivered(json_response(
                    StatusCode::NOT_FOUND,
                    format_model_not_found_body(parts.uri.path(), &m),
                ));
            }
            Ok(Err(AdmissionRejection::NotLoaded(err))) => {
                cancel_guard.active = false;
                return AttemptOutcome::Delivered(not_loaded_response(&err));
            }
            Err(_) => {
                cancel_guard.active = false;
                return AttemptOutcome::Delivered(json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error":{"message":"scheduler unavailable","type":"server_error","code":"restarting"}}).to_string(),
                ));
            }
        }

        let granted_model = match grant_rx.await {
            Ok(Ok(m)) => {
                cancel_guard.active = false;
                m
            }
            Ok(Err(GrantFailure::NotLoaded(err))) => {
                cancel_guard.active = false;
                return AttemptOutcome::Delivered(not_loaded_response(&err));
            }
            Ok(Err(GrantFailure::Wait(wait_err))) => {
                cancel_guard.active = false;
                let resp = wait_error_response(&wait_err);
                if matches!(
                    wait_err.reason,
                    crate::swap::turns::WaitReason::StartFailed
                        | crate::swap::turns::WaitReason::ModelUnavailable
                ) {
                    return AttemptOutcome::BackendUnavailable {
                        reason: wait_err.to_string(),
                        response: resp,
                    };
                }
                return AttemptOutcome::Delivered(resp);
            }
            Err(_) => {
                cancel_guard.active = false;
                return AttemptOutcome::Delivered(json_response(
                    StatusCode::SERVICE_UNAVAILABLE,
                    json!({"error":{"message":"scheduler closed","type":"server_error","code":"restarting"}}).to_string(),
                ));
            }
        };

        // RAII guard guaranteeing `ServeDone` fires even if upstream connection or client drops.
        struct ServeDoneGuard {
            tx: mpsc::UnboundedSender<ActorCmd>,
            model: String,
            caller: String,
            loaded_only: bool,
            disarmed: bool,
        }
        impl Drop for ServeDoneGuard {
            fn drop(&mut self) {
                if !self.disarmed {
                    let _ = self.tx.send(ActorCmd::ServeDone {
                        model: self.model.clone(),
                        caller: self.caller.clone(),
                        loaded_only: self.loaded_only,
                    });
                }
            }
        }
        let mut serve_guard = ServeDoneGuard {
            tx: state.actor_tx.clone(),
            model: granted_model.clone(),
            caller: caller.to_owned(),
            loaded_only,
            disarmed: false,
        };

        let Some((base_url, worker_bearer)) = state.workers.endpoint_for(&granted_model) else {
            state.metrics.record_request_failed(&granted_model);
            return AttemptOutcome::BackendUnavailable {
                reason: "worker endpoint missing".into(),
                response: json_response(
                    StatusCode::BAD_GATEWAY,
                    json!({"error":{"message":"worker endpoint missing","type":"server_error","code":"model_unavailable"}}).to_string(),
                ),
            };
        };

        let path_and_query = parts
            .uri
            .path_and_query()
            .map_or(parts.uri.path(), |pq| pq.as_str());
        let Ok(upstream_uri) = format!("{base_url}{path_and_query}").parse::<http::Uri>() else {
            state.metrics.record_request_failed(&granted_model);
            return AttemptOutcome::Delivered(json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                json!({"error":{"message":"invalid upstream URI","type":"server_error"}}).to_string(),
            ));
        };

        let mut builder = Request::builder()
            .method(parts.method.clone())
            .uri(upstream_uri);
        for (name, val) in &parts.headers {
            if is_hop_by_hop_header(name.as_str())
                || name == http::header::HOST
                || name == http::header::CONTENT_LENGTH
                || (worker_bearer.is_some()
                    && (name == http::header::AUTHORIZATION || name == "x-api-key"))
            {
                continue;
            }
            builder = builder.header(name, val);
        }
        if let Some(tok) = &worker_bearer {
            builder = builder.header(http::header::AUTHORIZATION, format!("Bearer {tok}"));
        }
        let upstream_req = builder.body(Full::new(outbound_body.clone())).unwrap();
        let forward_started = Instant::now();

        let upstream_res = tokio::select! {
            res = state.proxy_client.request(upstream_req) => Some(res),
            _ = &mut preempt_rx, if tracker.is_some() => None,
        };

        let Some(upstream_res) = upstream_res else {
            // Preempted before upstream headers arrived! Drop `serve_guard` to emit `ServeDone`
            // and loop to replay transparently.
            if let Some(tr) = &tracker {
                tr.mark_done();
            }
            drop(serve_guard);
            continue;
        };

        let mut upstream_resp = match upstream_res {
            Ok(r) => r,
            Err(err) => {
                if let Some(tr) = &tracker {
                    if tr.is_preempted() {
                        tr.mark_done();
                        drop(serve_guard);
                        continue;
                    }
                    tr.mark_done();
                }
                state.metrics.record_request_failed(&granted_model);
                return AttemptOutcome::BackendUnavailable {
                    reason: format!("upstream connect/read failed: {err}"),
                    response: json_response(
                        StatusCode::BAD_GATEWAY,
                        json!({"error":{"message":format!("upstream worker unreachable: {err}"),"type":"server_error","code":"model_unavailable"}}).to_string(),
                    ),
                };
            }
        };

        let status = upstream_resp.status();
        let is_sse = upstream_resp
            .headers()
            .get(http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .is_some_and(|ct| ct.to_ascii_lowercase().starts_with("text/event-stream"));

        // Overflow secondary refusal before first byte (`400` or `413`): buffer and fall back to primary!
        if status == StatusCode::BAD_REQUEST || status == StatusCode::PAYLOAD_TOO_LARGE {
            let err_bytes = upstream_resp
                .into_body()
                .collect()
                .await
                .map(|c| c.to_bytes())
                .unwrap_or_default();
            if let Some(tr) = &tracker {
                let _ = tr.commit();
                tr.mark_done();
            }
            return AttemptOutcome::OverflowCopyRefused(rebuild_buffered_response(
                status,
                &HeaderMap::new(),
                err_bytes,
            ));
        }

        if !is_sse {
            // Buffered response: wait for body (still preemptible until body arrives if tracker is active!).
            let collected = tokio::select! {
                res = upstream_resp.body_mut().collect() => Some(res),
                _ = &mut preempt_rx, if tracker.is_some() => None,
            };
            let Some(collected) = collected else {
                if let Some(tr) = &tracker {
                    tr.mark_done();
                }
                drop(serve_guard);
                continue;
            };
            if let Some(tr) = &tracker {
                if !tr.commit() {
                    tr.mark_done();
                    drop(serve_guard);
                    continue;
                }
                tr.mark_done();
            }
            let first_byte_elapsed = forward_started.elapsed();
            let raw_bytes = match collected {
                Ok(c) => c.to_bytes(),
                Err(e) => {
                    state.metrics.record_request_failed(&granted_model);
                    return AttemptOutcome::Delivered(json_response(
                        StatusCode::BAD_GATEWAY,
                        json!({"error":{"message":format!("upstream body error: {e}"),"type":"server_error"}}).to_string(),
                    ));
                }
            };

            if status == StatusCode::BAD_GATEWAY || status == StatusCode::SERVICE_UNAVAILABLE {
                if is_machine_away_503(status, &raw_bytes) {
                    state.metrics.record_request_failed(&granted_model);
                    return AttemptOutcome::BackendUnavailable {
                        reason: "worker unavailable".into(),
                        response: rebuild_buffered_response(
                            status,
                            upstream_resp.headers(),
                            raw_bytes,
                        ),
                    };
                }
            }

            let (mut final_bytes, timings) = if status.is_success() {
                if state.catalogue.listen.synthesize_missing_timings {
                    match maybe_inject_synthesized_timings(
                        &raw_bytes,
                        first_byte_elapsed,
                        Duration::ZERO,
                    ) {
                        Some((b, t)) => (Bytes::from(b), Some(t)),
                        None => {
                            let t = extract_timings_from_json_bytes(&raw_bytes);
                            (raw_bytes, t)
                        }
                    }
                } else {
                    let t = extract_timings_from_json_bytes(&raw_bytes);
                    (raw_bytes, t)
                }
            } else {
                (raw_bytes, None)
            };
            if status.is_success()
                && let Some(alias) = echo_model
            {
                final_bytes = maybe_echo_json_model_field(final_bytes, alias);
            }

            if status.is_success() {
                state
                    .metrics
                    .record_request_completed(&granted_model, timings);
            } else {
                state.metrics.record_request_failed(&granted_model);
            }
            return AttemptOutcome::Delivered(rebuild_buffered_response(
                status,
                upstream_resp.headers(),
                final_bytes,
            ));
        }

        // Streaming SSE response (`text/event-stream`):
        // If preemptible (`tracker.is_some()`), hold response return and drop `: keep-alive`
        // comment chunks until the first real SSE data frame commits `RunTracker`!
        let mut first_committed_chunk: Option<Bytes> = None;
        if let Some(tr) = &tracker {
            let mut should_replay = false;
            loop {
                let next_frame = tokio::select! {
                    f = upstream_resp.body_mut().frame() => Some(f),
                    _ = &mut preempt_rx => None,
                };
                let Some(frame_opt) = next_frame else {
                    tr.mark_done();
                    should_replay = true;
                    break;
                };
                match frame_opt {
                    Some(Ok(frame)) => {
                        if let Ok(data) = frame.into_data() {
                            if is_sse_comments_only(&data) {
                                if tr.is_preempted() {
                                    tr.mark_done();
                                    should_replay = true;
                                    break;
                                }
                                continue;
                            }
                            if !tr.commit() {
                                tr.mark_done();
                                should_replay = true;
                                break;
                            }
                            first_committed_chunk = Some(data);
                            break;
                        }
                    }
                    Some(Err(_)) | None => {
                        if !tr.commit() {
                            tr.mark_done();
                            should_replay = true;
                            break;
                        }
                        break;
                    }
                }
            }
            if should_replay || tr.is_preempted() {
                drop(serve_guard);
                continue;
            }
        }

        // Once committed, stream all SSE chunks directly to the caller and hand `serve_guard` +
        // `SseTimingsScanner` to the background pump task!
        serve_guard.disarmed = true;
        let actor_tx_stream = state.actor_tx.clone();
        let metrics_stream = state.metrics.clone();
        let model_stream = granted_model.clone();
        let caller_stream = caller.to_owned();
        let resp_headers = upstream_resp.headers().clone();
        let mut body_stream = upstream_resp.into_body();
        let (chunk_tx, chunk_rx) = mpsc::channel::<Result<Frame<Bytes>, io::Error>>(32);

        let echo_stream = echo_model.map(str::to_owned);
        tokio::spawn(async move {
            let _pump_guard = ServeDoneGuard {
                tx: actor_tx_stream,
                model: model_stream.clone(),
                caller: caller_stream,
                loaded_only,
                disarmed: false,
            };
            let mut scanner = SseTimingsScanner::new();
            let mut client_cancelled = false;

            if let Some(initial) = first_committed_chunk {
                scanner.push_chunk(&initial);
                let out_chunk = match echo_stream.as_deref() {
                    Some(alias) => maybe_echo_sse_model_field(initial, alias),
                    None => initial,
                };
                if chunk_tx.send(Ok(Frame::data(out_chunk))).await.is_err() {
                    client_cancelled = true;
                }
            }

            if !client_cancelled {
                while let Some(frame_res) = body_stream.frame().await {
                    match frame_res {
                        Ok(frame) => {
                            if let Some(data_ref) = frame.data_ref() {
                                scanner.push_chunk(data_ref);
                            }
                            let out_frame = match (echo_stream.as_deref(), frame.into_data()) {
                                (Some(alias), Ok(data)) => {
                                    Frame::data(maybe_echo_sse_model_field(data, alias))
                                }
                                (_, Ok(data)) => Frame::data(data),
                                (_, Err(other)) => other,
                            };
                            if chunk_tx.send(Ok(out_frame)).await.is_err() {
                                client_cancelled = true;
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = chunk_tx
                                .send(Err(io::Error::other(err.to_string())))
                                .await;
                            metrics_stream.record_request_failed(&model_stream);
                            if let Some(tr) = &tracker {
                                tr.mark_done();
                            }
                            return;
                        }
                    }
                }
            }

            if let Some(tr) = &tracker {
                tr.mark_done();
            }
            let timings = scanner.finish();
            if client_cancelled {
                metrics_stream.record_request_cancelled(&model_stream);
            } else {
                metrics_stream.record_request_completed(&model_stream, timings);
            }
        });

        let mut builder = Response::builder().status(status);
        for (name, val) in &resp_headers {
            if !is_hop_by_hop_header(name.as_str()) && name != http::header::CONTENT_LENGTH {
                builder = builder.header(name, val);
            }
        }
        builder = builder.header("X-Accel-Buffering", "no");
        return AttemptOutcome::Delivered(builder.body(SwapBody::Stream(chunk_rx)).unwrap());
    }
    unreachable!()
}

fn maybe_echo_json_model_field(bytes: Bytes, alias: &str) -> Bytes {
    let Ok(mut val) = serde_json::from_slice::<Value>(&bytes) else {
        return bytes;
    };
    let Some(obj) = val.as_object_mut() else {
        return bytes;
    };
    if !obj.get("model").is_some_and(Value::is_string) {
        return bytes;
    }
    obj.insert("model".to_owned(), Value::String(alias.to_owned()));
    serde_json::to_vec(&val).map_or(bytes, Bytes::from)
}

fn maybe_echo_sse_model_field(chunk: Bytes, alias: &str) -> Bytes {
    let Ok(text) = std::str::from_utf8(&chunk) else {
        return chunk;
    };
    if !text.contains("\"model\"") {
        return chunk;
    }
    let mut out = String::with_capacity(text.len() + 32);
    let mut changed = false;
    for chunk_line in text.split_inclusive('\n') {
        let trimmed = chunk_line.trim_end_matches(['\r', '\n']);
        let suffix = &chunk_line[trimmed.len()..];
        if let Some(json_str) = trimmed.strip_prefix("data: ")
            && json_str.starts_with('{')
            && let Ok(mut val) = serde_json::from_str::<Value>(json_str)
            && let Some(obj) = val.as_object_mut()
            && obj.get("model").is_some_and(Value::is_string)
        {
            obj.insert("model".to_owned(), Value::String(alias.to_owned()));
            if let Ok(rewritten) = serde_json::to_string(&val) {
                out.push_str("data: ");
                out.push_str(&rewritten);
                out.push_str(suffix);
                changed = true;
                continue;
            }
        }
        out.push_str(chunk_line);
    }
    if changed {
        Bytes::from(out)
    } else {
        chunk
    }
}

fn rebuild_buffered_response(
    status: StatusCode,
    headers: &HeaderMap,
    bytes: Bytes,
) -> Response<SwapBody> {
    let mut builder = Response::builder().status(status);
    for (name, val) in headers {
        if !is_hop_by_hop_header(name.as_str()) && name != http::header::CONTENT_LENGTH {
            builder = builder.header(name, val);
        }
    }
    if !headers.contains_key(http::header::CONTENT_TYPE) {
        builder = builder.header(http::header::CONTENT_TYPE, "application/json");
    }
    builder.body(SwapBody::Buffered(Full::new(bytes))).unwrap()
}

fn not_loaded_response(err: &NotLoadedError) -> Response<SwapBody> {
    json_response(
        StatusCode::CONFLICT,
        json!({
            "error": {
                "message": err.to_string(),
                "type": "invalid_request_error",
                "param": "model",
                "code": "model_not_loaded"
            }
        })
        .to_string(),
    )
}

fn wait_error_response(err: &WaitError) -> Response<SwapBody> {
    let mut resp = json_response(
        StatusCode::SERVICE_UNAVAILABLE,
        json!({
            "error": {
                "message": err.to_string(),
                "type": "server_error",
                "param": null,
                "code": err.reason.code()
            }
        })
        .to_string(),
    );
    if let Ok(hv) = HeaderValue::from_str(&err.retry_after_header_secs().to_string()) {
        resp.headers_mut().insert(http::header::RETRY_AFTER, hv);
    }
    resp
}

fn is_machine_away_503(status: StatusCode, body: &[u8]) -> bool {
    if status == StatusCode::BAD_GATEWAY {
        return true;
    }
    if status != StatusCode::SERVICE_UNAVAILABLE {
        return false;
    }
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return false;
    };
    matches!(
        val.get("error")
            .and_then(|e| e.get("code"))
            .and_then(Value::as_str),
        Some("start_failed" | "model_unavailable")
    )
}

fn is_hop_by_hop_header(lower_or_mixed: &str) -> bool {
    matches!(
        lower_or_mixed.to_ascii_lowercase().as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}

fn extract_requested_model(
    parts: &http::request::Parts,
    body: &[u8],
    is_json: bool,
) -> Result<Option<String>, String> {
    if is_json && !body.is_empty() {
        let val: Value =
            serde_json::from_slice(body).map_err(|e| format!("malformed JSON body: {e}"))?;
        let Some(obj) = val.as_object() else {
            return Err("JSON request body must be an object".into());
        };
        if let Some(m_val) = obj.get("model") {
            if m_val.is_null() {
                return Ok(None);
            }
            let Some(s) = m_val.as_str() else {
                return Err("`model` field must be a string".into());
            };
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(None);
            }
            return Ok(Some(trimmed.to_owned()));
        }
    }
    // Check `?model=...` query parameter fallback (for example GET/DELETE or multipart).
    if let Some(q) = parts.uri.query() {
        for pair in q.split('&') {
            if let Some((k, v)) = pair.split_once('=')
                && k == "model"
            {
                let decoded = percent_decode(v);
                if !decoded.trim().is_empty() {
                    return Ok(Some(decoded.trim().to_owned()));
                }
            }
        }
    }
    // Multipart `name="model"` simple scan fallback (for `/v1/audio/transcriptions` or `/v1/images/edits`).
    if !is_json
        && let Some(m) = extract_multipart_model_field(body)
    {
        return Ok(Some(m));
    }
    Ok(None)
}

fn extract_multipart_model_field(body: &[u8]) -> Option<String> {
    let marker = b"name=\"model\"";
    let pos = body.windows(marker.len()).position(|w| w == marker)?;
    let after = &body[pos + marker.len()..];
    let sep_pos = after
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .map(|i| (i, 4))
        .or_else(|| after.windows(2).position(|w| w == b"\n\n").map(|i| (i, 2)))?;
    let val_start = &after[sep_pos.0 + sep_pos.1..];
    let end = val_start
        .iter()
        .position(|&b| b == b'\r' || b == b'\n')
        .unwrap_or(val_start.len());
    let text = std::str::from_utf8(&val_start[..end]).ok()?.trim();
    (!text.is_empty()).then(|| text.to_owned())
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(h), Some(l)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2]))
        {
            out.push((h << 4) | l);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hyper::server::conn::http1;
    use std::sync::atomic::AtomicU8;

    struct MockEngine {
        addr: SocketAddr,
        sleep_state: Arc<AtomicU8>,
        sleeps: Arc<AtomicU64>,
        wakes: Arc<AtomicU64>,
    }

    async fn spawn_mock_flare_engine(
        model_id: &'static str,
        prefill_hold_ms: u64,
    ) -> MockEngine {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        // Start in VMM sleep level 2 so `flare swap` exercises `/v1/wake_up` and `/v1/sleep`!
        let sleep_state = Arc::new(AtomicU8::new(2));
        let sleeps = Arc::new(AtomicU64::new(0));
        let wakes = Arc::new(AtomicU64::new(0));

        let ss = sleep_state.clone();
        let sl_cnt = sleeps.clone();
        let wk_cnt = wakes.clone();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let ss = ss.clone();
                let sl_cnt = sl_cnt.clone();
                let wk_cnt = wk_cnt.clone();
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<Incoming>| {
                        let ss = ss.clone();
                        let sl_cnt = sl_cnt.clone();
                        let wk_cnt = wk_cnt.clone();
                        async move {
                            let path = req.uri().path().to_owned();
                            let query = req.uri().query().unwrap_or("").to_owned();
                            match (req.method(), path.as_str()) {
                                (&Method::GET, "/health") => {
                                    let lvl = ss.load(Ordering::SeqCst);
                                    let body = if lvl == 0 {
                                        json!({"status":"ok"})
                                    } else {
                                        json!({"status":"sleeping","level":lvl})
                                    };
                                    Ok::<_, std::convert::Infallible>(
                                        Response::builder()
                                            .status(StatusCode::OK)
                                            .header("content-type", "application/json")
                                            .body(SwapBody::Buffered(Full::new(Bytes::from(
                                                body.to_string(),
                                            ))))
                                            .unwrap(),
                                    )
                                }
                                (&Method::GET, "/v1/models") => {
                                    let body = json!({
                                        "object": "list",
                                        "data": [{
                                            "id": model_id,
                                            "object": "model",
                                            "root": model_id,
                                            "max_model_len": 131072
                                        }]
                                    });
                                    Ok(Response::builder()
                                        .status(StatusCode::OK)
                                        .header("content-type", "application/json")
                                        .body(SwapBody::Buffered(Full::new(Bytes::from(
                                            body.to_string(),
                                        ))))
                                        .unwrap())
                                }
                                (&Method::POST, "/v1/sleep") => {
                                    let lvl = if query.contains("level=1") { 1 } else { 2 };
                                    ss.store(lvl, Ordering::SeqCst);
                                    sl_cnt.fetch_add(1, Ordering::SeqCst);
                                    Ok(Response::builder()
                                        .status(StatusCode::OK)
                                        .header("content-type", "application/json")
                                        .body(SwapBody::Buffered(Full::new(Bytes::from(
                                            json!({"is_sleeping":true,"level":lvl}).to_string(),
                                        ))))
                                        .unwrap())
                                }
                                (&Method::POST, "/v1/wake_up") => {
                                    ss.store(0, Ordering::SeqCst);
                                    wk_cnt.fetch_add(1, Ordering::SeqCst);
                                    Ok(Response::builder()
                                        .status(StatusCode::OK)
                                        .header("content-type", "application/json")
                                        .body(SwapBody::Buffered(Full::new(Bytes::from(
                                            json!({"is_sleeping":false}).to_string(),
                                        ))))
                                        .unwrap())
                                }
                                (&Method::POST, "/v1/chat/completions") => {
                                    let bytes = req
                                        .into_body()
                                        .collect()
                                        .await
                                        .unwrap()
                                        .to_bytes();
                                    let val: Value = serde_json::from_slice(&bytes).unwrap();
                                    let echoed_model = val["model"].as_str().unwrap().to_owned();
                                    let stream = val
                                        .get("stream")
                                        .and_then(Value::as_bool)
                                        .unwrap_or(false);

                                    if stream {
                                        let (tx, rx) = mpsc::channel(8);
                                        tokio::spawn(async move {
                                            let _ = tx
                                                .send(Ok(Frame::data(Bytes::from_static(
                                                    b": keep-alive\n\n",
                                                ))))
                                                .await;
                                            if prefill_hold_ms > 0 {
                                                tokio::time::sleep(Duration::from_millis(
                                                    prefill_hold_ms,
                                                ))
                                                .await;
                                            }
                                            let chunk1 = format!(
                                                "data: {}\n\n",
                                                json!({
                                                    "id": "cmpl-1",
                                                    "object": "chat.completion.chunk",
                                                    "model": echoed_model,
                                                    "choices": [{"index":0,"delta":{"content":"Hi!"},"finish_reason":null}]
                                                })
                                            );
                                            if tx.send(Ok(Frame::data(Bytes::from(chunk1)))).await.is_err() {
                                                return;
                                            }
                                            let chunk2 = format!(
                                                "data: {}\n\ndata: [DONE]\n\n",
                                                json!({
                                                    "id": "cmpl-1",
                                                    "object": "chat.completion.chunk",
                                                    "model": echoed_model,
                                                    "choices": [{"index":0,"delta":{},"finish_reason":"stop"}],
                                                    "usage": {"prompt_tokens":25,"completion_tokens":6,"total_tokens":31},
                                                    "timings": {
                                                        "cache_n": 10,
                                                        "prompt_n": 15,
                                                        "prompt_ms": 15.0,
                                                        "prompt_per_token_ms": 1.0,
                                                        "prompt_per_second": 1000.0,
                                                        "predicted_n": 6,
                                                        "predicted_ms": 50.0,
                                                        "predicted_per_token_ms": 10.0,
                                                        "predicted_per_second": 100.0
                                                    }
                                                })
                                            );
                                            let _ = tx.send(Ok(Frame::data(Bytes::from(chunk2)))).await;
                                        });
                                        Ok(Response::builder()
                                            .status(StatusCode::OK)
                                            .header("content-type", "text/event-stream")
                                            .body(SwapBody::Stream(rx))
                                            .unwrap())
                                    } else {
                                        if prefill_hold_ms > 0 {
                                            tokio::time::sleep(Duration::from_millis(
                                                prefill_hold_ms,
                                            ))
                                            .await;
                                        }
                                        let resp = json!({
                                            "id": "cmpl-1",
                                            "object": "chat.completion",
                                            "model": echoed_model,
                                            "choices": [{"index":0,"message":{"role":"assistant","content":"Hello"},"finish_reason":"stop"}],
                                            "usage": {"prompt_tokens":30,"completion_tokens":10,"total_tokens":40},
                                            "timings": {
                                                "cache_n": 20,
                                                "prompt_n": 10,
                                                "prompt_ms": 5.0,
                                                "prompt_per_token_ms": 0.5,
                                                "prompt_per_second": 2000.0,
                                                "predicted_n": 10,
                                                "predicted_ms": 90.0,
                                                "predicted_per_token_ms": 10.0,
                                                "predicted_per_second": 100.0,
                                                "draft_n": 8,
                                                "draft_n_accepted": 7
                                            }
                                        });
                                        Ok(Response::builder()
                                            .status(StatusCode::OK)
                                            .header("content-type", "application/json")
                                            .body(SwapBody::Buffered(Full::new(Bytes::from(
                                                resp.to_string(),
                                            ))))
                                            .unwrap())
                                    }
                                }
                                _ => Ok(Response::builder()
                                    .status(StatusCode::NOT_FOUND)
                                    .body(SwapBody::Buffered(Full::new(Bytes::from_static(
                                        b"{}",
                                    ))))
                                    .unwrap()),
                            }
                        }
                    });
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });

        MockEngine {
            addr,
            sleep_state,
            sleeps,
            wakes,
        }
    }

    async fn http_call(
        client: &Client<HttpConnector, Full<Bytes>>,
        method: Method,
        url: &str,
        headers: &[(&str, &str)],
        body: &'static str,
    ) -> (StatusCode, HeaderMap, Bytes) {
        let mut builder = Request::builder().method(method).uri(url);
        for &(k, v) in headers {
            builder = builder.header(k, v);
        }
        let req = builder
            .body(Full::new(Bytes::from_static(body.as_bytes())))
            .unwrap();
        let resp = client.request(req).await.unwrap();
        let status = resp.status();
        let hdrs = resp.headers().clone();
        let bytes = resp.into_body().collect().await.unwrap().to_bytes();
        (status, hdrs, bytes)
    }

    #[tokio::test]
    async fn end_to_end_turn_swap_wake_sleep_alias_groups_timings_and_metrics() {
        let eng_a = spawn_mock_flare_engine("qwen-core", 0).await;
        let eng_b = spawn_mock_flare_engine("glimmer-core", 0).await;

        let cat = SwapCatalogue::from_toml_str(&format!(
            r#"
[listen]
host = "127.0.0.1"
port = 0

[models.qwen]
endpoint = "http://{}"
aliases = ["coder"]
sleep_level = "2"

[models.glimmer]
endpoint = "http://{}"
aliases = ["glim"]
sleep_level = "1"

[alias_groups.coding]
models = ["qwen", "glimmer"]
balance = "loaded"

[keys.farm]
token = "farm-secret"
band = 0
wake_classes = ["interactive"]

[scheduler]
min_turn = "50ms"
idle_release_by_band = ["20ms", "40ms", "60ms"]
quick_release = "10ms"
classes = {{ interactive = 0, batch = 2 }}
"#,
            eng_a.addr, eng_b.addr
        ))
        .unwrap();

        let metrics = Arc::new(SwapMetrics::new(["qwen", "glimmer"]));
        let workers = Arc::new(
            FlareWorkerManager::new(cat.clone(), PathBuf::from("flare"), None, metrics.clone())
                .unwrap()
                .with_fast_intervals(),
        );
        let handle = SwapServer::start_with_backend(cat, workers, metrics)
            .await
            .unwrap();
        let base = format!("http://{}", handle.local_addr());
        let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());

        // 1. Unauthenticated `/health` succeeds, while unauthenticated `/v1/models` returns 401.
        let (st, _, _) = http_call(&client, Method::GET, &format!("{base}/health"), &[], "").await;
        assert_eq!(st, StatusCode::OK);
        let (st, _, _) =
            http_call(&client, Method::GET, &format!("{base}/v1/models"), &[], "").await;
        assert_eq!(st, StatusCode::UNAUTHORIZED);

        let auth = [("Authorization", "Bearer farm-secret")];

        // 2. Unknown model returns protocol-exact OpenAI 404 and Anthropic 404 without waking!
        let (st, _, b_oai) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[
                ("Authorization", "Bearer farm-secret"),
                ("Content-Type", "application/json"),
            ],
            r#"{"model":"nonexistent","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(
            serde_json::from_slice::<Value>(&b_oai).unwrap()["error"]["code"],
            "model_not_found"
        );
        let (st, _, b_anth) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/messages"),
            &[
                ("x-api-key", "farm-secret"),
                ("Content-Type", "application/json"),
            ],
            r#"{"model":"nonexistent","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(st, StatusCode::NOT_FOUND);
        assert_eq!(
            serde_json::from_slice::<Value>(&b_anth).unwrap()["error"]["type"],
            "not_found_error"
        );
        assert_eq!(eng_a.wakes.load(Ordering::SeqCst), 0);

        // 3. `wake_classes`: `farm` sending `batch` to unloaded `qwen` gets 409 `model_not_loaded`!
        let (st, _, b_409) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[
                ("Authorization", "Bearer farm-secret"),
                ("X-Flare-Request-Class", "batch"),
                ("Content-Type", "application/json"),
            ],
            r#"{"model":"coder","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(st, StatusCode::CONFLICT);
        assert_eq!(
            serde_json::from_slice::<Value>(&b_409).unwrap()["error"]["code"],
            "model_not_loaded"
        );

        // 4. Interactive request to declared alias `"coder"` wakes `qwen`, preserves `"coder"` echo,
        // and preserves `#551` `timings`!
        let (st, _, b_chat) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[
                ("Authorization", "Bearer farm-secret"),
                ("X-Flare-Request-Class", "interactive"),
                ("Content-Type", "application/json"),
            ],
            r#"{"model":"coder","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let chat_json: Value = serde_json::from_slice(&b_chat).unwrap();
        assert_eq!(chat_json["model"], "coder");
        assert_eq!(chat_json["timings"]["cache_n"], 20);
        assert_eq!(chat_json["timings"]["prompt_n"], 10);
        assert_eq!(chat_json["timings"]["predicted_n"], 10);
        assert_eq!(eng_a.wakes.load(Ordering::SeqCst), 1);

        // 5. Streaming SSE request to `"glim"` sleeps `qwen` (level 2), wakes `glimmer`, and streams
        // SSE chunks with terminal `timings`!
        let (st, _, b_sse) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[
                ("Authorization", "Bearer farm-secret"),
                ("X-Flare-Request-Class", "interactive"),
                ("Content-Type", "application/json"),
            ],
            r#"{"model":"glim","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        let sse_text = String::from_utf8_lossy(&b_sse);
        assert!(sse_text.contains("\"timings\""));
        assert!(sse_text.contains("data: [DONE]"));
        assert_eq!(eng_a.sleeps.load(Ordering::SeqCst), 1);
        assert_eq!(eng_a.sleep_state.load(Ordering::SeqCst), 2);
        assert_eq!(eng_b.wakes.load(Ordering::SeqCst), 1);

        // 6. Alias group `"coding"` (`balance = "loaded"`): since `glimmer` is currently loaded and
        // `qwen` is sleeping, routes immediately to `glimmer` without swapping and sets headers!
        let (st, hdrs, _) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[
                ("Authorization", "Bearer farm-secret"),
                ("X-Flare-Request-Class", "interactive"),
                ("Content-Type", "application/json"),
            ],
            r#"{"model":"coding","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(HEADER_ALIAS_GROUP).unwrap(), "coding");
        assert_eq!(hdrs.get(HEADER_ANSWERED_BY).unwrap(), "glimmer");

        // 7. Inspect `GET /v1/scheduler`, `GET /api/scheduler`, `GET /v1/models`, and `GET /metrics`!
        let (st, _, b_sched) =
            http_call(&client, Method::GET, &format!("{base}/v1/scheduler"), &auth, "").await;
        assert_eq!(st, StatusCode::OK);
        let sched_json: Value = serde_json::from_slice(&b_sched).unwrap();
        assert_eq!(sched_json["scheduler"], "turns");
        assert_eq!(sched_json["swaps"], 1);
        assert_eq!(sched_json["pairs"][0]["from"][0], "qwen");
        assert_eq!(sched_json["pairs"][0]["to"], "glimmer");

        let (st_alias, _, _) =
            http_call(&client, Method::GET, &format!("{base}/api/scheduler"), &auth, "").await;
        assert_eq!(st_alias, StatusCode::OK);

        let (st_m, _, b_prom) =
            http_call(&client, Method::GET, &format!("{base}/metrics"), &[], "").await;
        assert_eq!(st_m, StatusCode::OK);
        let prom_text = String::from_utf8_lossy(&b_prom);
        assert!(prom_text.contains("flare_scheduler_swaps_total 1"));
        assert!(prom_text.contains("flare_swap_model_sleeping{model=\"qwen\"} 1"));
        assert!(prom_text.contains("flare_swap_prompt_tokens_total{model=\"qwen\"} 10"));
        assert!(prom_text.contains("flare_swap_generated_tokens_total{model=\"glimmer\"} 16"));

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn sse_pre_first_token_preemption_holds_keepalives_and_replays_cleanly() {
        // `eng_a` holds prefill (sending only `: keep-alive`) for 250ms so `preempt` takes it back
        // at 40ms when a band-0 request arrives on `eng_b`!
        let eng_a = spawn_mock_flare_engine("qwen-slow", 250).await;
        let eng_b = spawn_mock_flare_engine("glimmer-fast", 10).await;

        let cat = SwapCatalogue::from_toml_str(&format!(
            r#"
[listen]
host = "127.0.0.1"
port = 0
[models.qwen]
endpoint = "http://{}"
sleep_level = "2"
[models.glimmer]
endpoint = "http://{}"
sleep_level = "2"
[scheduler]
min_turn = "20ms"
default_swap_cost = "10ms"
classes = {{ interactive = 0, batch = 2 }}
preempt = {{ after = "30ms", max_replays = 2 }}
"#,
            eng_a.addr, eng_b.addr
        ))
        .unwrap();

        let metrics = Arc::new(SwapMetrics::new(["qwen", "glimmer"]));
        let workers = Arc::new(
            FlareWorkerManager::new(cat.clone(), PathBuf::from("flare"), None, metrics.clone())
                .unwrap()
                .with_fast_intervals(),
        );
        let handle = SwapServer::start_with_backend(cat, workers, metrics)
            .await
            .unwrap();
        let base = format!("http://{}", handle.local_addr());
        let client_bg = Client::builder(TokioExecutor::new()).build(HttpConnector::new());
        let client_fg = Client::builder(TokioExecutor::new()).build(HttpConnector::new());

        let base_bg = base.clone();
        let bg_task = tokio::spawn(async move {
            http_call(
                &client_bg,
                Method::POST,
                &format!("{base_bg}/v1/chat/completions"),
                &[
                    ("X-Flare-Request-Class", "batch"),
                    ("Content-Type", "application/json"),
                ],
                r#"{"model":"qwen","stream":true,"messages":[{"role":"user","content":"long prefill"}]}"#,
            )
            .await
        });

        // Give `qwen` 60ms to wake and enter its 250ms `: keep-alive` prefill, past its 20ms `min_turn`.
        tokio::time::sleep(Duration::from_millis(60)).await;

        // Interactive band-0 request arrives for `glimmer` -> triggers preemption of `qwen`'s uncommitted SSE request!
        let (st_fg, _, _) = http_call(
            &client_fg,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[
                ("X-Flare-Request-Class", "interactive"),
                ("Content-Type", "application/json"),
            ],
            r#"{"model":"glimmer","messages":[{"role":"user","content":"urgent"}]}"#,
        )
        .await;
        assert_eq!(st_fg, StatusCode::OK);

        // Background SSE request replays transparently after `glimmer` finishes and delivers 200 OK with `[DONE]`!
        let (st_bg, _, body_bg) = bg_task.await.unwrap();
        assert_eq!(st_bg, StatusCode::OK);
        assert!(String::from_utf8_lossy(&body_bg).contains("data: [DONE]"));

        let (_, _, sched_bytes) =
            http_call(&client_fg, Method::GET, &format!("{base}/v1/scheduler"), &[], "").await;
        let sched_val: Value = serde_json::from_slice(&sched_bytes).unwrap();
        assert!(
            sched_val["preempted"].as_u64().unwrap() >= 1,
            "expected preempted >= 1, got {sched_val}"
        );

        handle.shutdown().await;
    }

    #[tokio::test]
    async fn overflow_copy_400_refusal_and_dead_worker_fail_over_and_manual_unload_sleeps() {
        // Spawn a secondary mock server that refuses oversized requests with HTTP 413 so `overflow`
        // replays automatically on the primary `eng_primary`!
        let eng_primary = spawn_mock_flare_engine("primary-core", 0).await;
        let refusal_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let refusal_addr = refusal_listener.local_addr().unwrap();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = refusal_listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<Incoming>| async move {
                        let (status, body) = match (req.method(), req.uri().path()) {
                            (&Method::GET, "/health") => (StatusCode::OK, r#"{"status":"ok"}"#),
                            (&Method::POST, "/v1/chat/completions") => (
                                StatusCode::PAYLOAD_TOO_LARGE,
                                r#"{"error":{"code":"context_length_exceeded"}}"#,
                            ),
                            _ => (StatusCode::OK, r#"{"is_sleeping":false}"#),
                        };
                        Ok::<_, std::convert::Infallible>(
                            Response::builder()
                                .status(status)
                                .header("content-type", "application/json")
                                .body(SwapBody::Buffered(Full::new(Bytes::from_static(
                                    body.as_bytes(),
                                ))))
                                .unwrap(),
                        )
                    });
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });

        // Reserve and immediately close a port to simulate a dead/unreachable machine in `ha-failover`.
        let dead_port = {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            l.local_addr().unwrap().port()
        };

        let cat = SwapCatalogue::from_toml_str(&format!(
            r#"
[listen]
host = "127.0.0.1"
port = 0
[pools]
gpu0 = 10
gpu1 = 10
gpu2 = 10
[models.primary]
endpoint = "http://{}"
capacities = {{ gpu0 = 10 }}
sleep_level = "2"
[models.copy]
endpoint = "http://{refusal_addr}"
capacities = {{ gpu1 = 10 }}
sleep_level = "2"
[models.dead]
endpoint = "http://127.0.0.1:{dead_port}"
capacities = {{ gpu2 = 10 }}
[alias_groups.ha-failover]
models = ["dead", "primary"]
balance = "ordered"
[alias_groups.overflow-chat]
models = ["primary", "copy"]
balance = "overflow"
spill = 1
"#,
            eng_primary.addr
        ))
        .unwrap();

        let metrics = Arc::new(SwapMetrics::new(["primary", "copy", "dead"]));
        let workers = Arc::new(
            FlareWorkerManager::new(cat.clone(), PathBuf::from("flare"), None, metrics.clone())
                .unwrap()
                .with_fast_intervals(),
        );
        // Pre-warm `copy` so it is `Ready`.
        assert_eq!(workers.start_or_wake("copy").await, SwapOutcome::Ready);
        let handle = SwapServer::start_with_backend(cat, workers, metrics)
            .await
            .unwrap();
        let base = format!("http://{}", handle.local_addr());
        let client = Client::builder(TokioExecutor::new()).build(HttpConnector::new());

        // 1. `ha-failover` tries `dead` first (unreachable -> marked down) and transparently fails
        // over to `primary`!
        let (st, hdrs, _) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[("Content-Type", "application/json")],
            r#"{"model":"ha-failover","messages":[{"role":"user","content":"hi"}]}"#,
        )
        .await;
        assert_eq!(st, StatusCode::OK);
        assert_eq!(hdrs.get(HEADER_ANSWERED_BY).unwrap(), "primary");

        // 2. Pin a conversation to `copy` via direct/spill, or force `copy` when `primary` is sleeping:
        // first unload `primary` via `POST /v1/models/unload/primary`!
        let (st_u, _, _) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/models/unload/primary"),
            &[],
            "",
        )
        .await;
        assert_eq!(st_u, StatusCode::OK);
        tokio::time::sleep(Duration::from_millis(40)).await;
        assert_eq!(eng_primary.sleep_state.load(Ordering::SeqCst), 2);

        // Now `primary` is sleeping while `copy` is Ready! `overflow-chat` tries `copy`, gets HTTP 413
        // pre-first-byte refusal, and replays onto `primary` (waking `primary` and returning 200 OK)!
        let (st_ov, hdrs_ov, _) = http_call(
            &client,
            Method::POST,
            &format!("{base}/v1/chat/completions"),
            &[("Content-Type", "application/json")],
            r#"{"model":"overflow-chat","messages":[{"role":"user","content":"too long for copy"}]}"#,
        )
        .await;
        assert_eq!(st_ov, StatusCode::OK);
        assert_eq!(hdrs_ov.get(HEADER_ANSWERED_BY).unwrap(), "primary");

        handle.shutdown().await;
    }
}
