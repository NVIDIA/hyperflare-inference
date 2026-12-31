// SPDX-License-Identifier: Apache-2.0
//! Child `flare run` supervisor and VMM `/v1/sleep` + `/v1/wake_up` HTTP lifecycle driver.

use crate::swap::{
    config::{ModelEntry, SleepPolicy, SwapCatalogue},
    observability::{SwapMetrics, WorkerSnapshot},
    turns::{SwapOutcome, WorkerRuntimeState},
};
use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Empty};
use hyper_util::{
    client::legacy::{Client, connect::HttpConnector},
    rt::TokioExecutor,
};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs,
    net::TcpListener,
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// Polling interval while waiting for `GET /health` readiness during startup or wake.
const HEALTH_POLL_INTERVAL: Duration = Duration::from_millis(100);
/// Retry interval when `POST /v1/sleep` returns HTTP `409 Conflict` while active work drains.
const SLEEP_BUSY_RETRY_INTERVAL: Duration = Duration::from_millis(250);
/// Per-attempt TCP connect timeout for control calls (`/health`, `/v1/sleep`, `/v1/wake_up`).
const CONTROL_CONNECT_TIMEOUT: Duration = Duration::from_secs(3);
/// Maximum non-timeout wake attempts before tearing down a managed sleeping child and starting cold.
const MAX_WAKE_ATTEMPTS: u32 = 3;

/// Abstract lifecycle driver interface allowing deterministic mock testing alongside live `flare run`
/// child supervision.
pub trait WorkerBackend: Send + Sync + 'static {
    fn start_or_wake<'a>(
        &'a self,
        model_id: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = SwapOutcome> + Send + 'a>>;

    fn sleep_or_stop<'a>(
        &'a self,
        model_id: &'a str,
        timeout_override: Option<Duration>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<WorkerRuntimeState, String>> + Send + 'a>>;

    fn endpoint_for(&self, model_id: &str) -> Option<(String, Option<String>)>;

    fn worker_state(&self, model_id: &str) -> WorkerRuntimeState;

    fn all_states(&self) -> BTreeMap<String, WorkerRuntimeState>;

    fn snapshots(&self) -> Vec<WorkerSnapshot>;

    fn list_models_json(&self) -> Value;

    fn get_model_json(&self, queried_name: &str) -> Option<Value>;

    fn shutdown_all(&self);
}

struct ManagedWorker {
    entry: ModelEntry,
    state: WorkerRuntimeState,
    child: Option<Child>,
    base_url: Option<String>,
    bearer_token: Option<String>,
    discovered_card: Option<Value>,
    wake_failures: u32,
    created_unix: u64,
}

/// Production lifecycle manager supervising local `flare run` child processes and/or attached
/// HTTP worker endpoints via `/v1/sleep`, `/v1/wake_up`, `/health`, and `/v1/models`.
pub struct FlareWorkerManager {
    catalogue: SwapCatalogue,
    flare_binary: PathBuf,
    global_config_path: Option<PathBuf>,
    workers: Mutex<BTreeMap<String, Arc<Mutex<ManagedWorker>>>>,
    http_client: Client<HttpConnector, Empty<Bytes>>,
    metrics: Arc<SwapMetrics>,
    poll_interval: Duration,
    sleep_retry_interval: Duration,
}

impl FlareWorkerManager {
    pub fn new(
        catalogue: SwapCatalogue,
        flare_binary: PathBuf,
        global_config_path: Option<PathBuf>,
        metrics: Arc<SwapMetrics>,
    ) -> Result<Self, String> {
        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        let mut map = BTreeMap::new();
        for (id, entry) in &catalogue.models {
            let bearer_token = match &entry.api_key_file {
                Some(path) => {
                    let raw = fs::read_to_string(path).map_err(|e| {
                        format!(
                            "models.{id}.api_key_file ({}): {e}",
                            path.display()
                        )
                    })?;
                    let trimmed = raw.trim().to_owned();
                    (!trimmed.is_empty()).then_some(trimmed)
                }
                None => None,
            };
            let base_url = entry
                .endpoint
                .as_ref()
                .map(|u| u.trim_end_matches('/').to_owned());
            map.insert(
                id.clone(),
                Arc::new(Mutex::new(ManagedWorker {
                    entry: entry.clone(),
                    state: WorkerRuntimeState::Stopped,
                    child: None,
                    base_url,
                    bearer_token,
                    discovered_card: None,
                    wake_failures: 0,
                    created_unix,
                })),
            );
        }

        let mut connector = HttpConnector::new();
        connector.set_connect_timeout(Some(CONTROL_CONNECT_TIMEOUT));
        connector.set_nodelay(true);
        let http_client = Client::builder(TokioExecutor::new()).build(connector);

        Ok(Self {
            catalogue,
            flare_binary,
            global_config_path,
            workers: Mutex::new(map),
            http_client,
            metrics,
            poll_interval: HEALTH_POLL_INTERVAL,
            sleep_retry_interval: SLEEP_BUSY_RETRY_INTERVAL,
        })
    }

    #[cfg(test)]
    pub(crate) fn with_fast_intervals(mut self) -> Self {
        self.poll_interval = Duration::from_millis(10);
        self.sleep_retry_interval = Duration::from_millis(20);
        self
    }

    fn worker_slot(&self, model_id: &str) -> Option<Arc<Mutex<ManagedWorker>>> {
        let guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(model_id).cloned()
    }

    /// Pure deterministic argv builder for a managed child `flare run` worker.
    pub fn build_child_argv(
        model_id: &str,
        entry: &ModelEntry,
        port: u16,
        global_config: Option<&Path>,
    ) -> Vec<String> {
        let mut argv = Vec::new();
        if let Some(cfg_path) = global_config {
            argv.push("--config".to_owned());
            argv.push(cfg_path.display().to_string());
        }
        argv.push("run".to_owned());
        argv.push(entry.core.clone().unwrap_or_default());
        argv.push("--host".to_owned());
        argv.push("127.0.0.1".to_owned());
        argv.push("--port".to_owned());
        argv.push(port.to_string());
        argv.push("--no-advertise".to_owned());
        argv.push("--no-wake-on-request".to_owned());

        if !entry.gpus.is_empty() {
            let joined = entry
                .gpus
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            argv.push("--gpus".to_owned());
            argv.push(joined);
        }
        if let Some(tp) = entry.tensor_parallel {
            argv.push("--tensor-parallel".to_owned());
            argv.push(tp.to_string());
        }
        if let Some(dep) = &entry.deployment {
            argv.push("--deployment".to_owned());
            argv.push(dep.clone());
        }
        if let Some(mem) = &entry.memory_limit {
            argv.push("--memory-limit".to_owned());
            argv.push(mem.clone());
        }
        if let Some(kv) = &entry.kv_cache_limit {
            argv.push("--kv-cache-limit".to_owned());
            argv.push(kv.clone());
        }
        if let Some(mc) = entry.explicit_max_concurrency {
            argv.push("--max-concurrency".to_owned());
            argv.push(mc.to_string());
        }

        // Advertise the canonical catalogue ID via single-valued `--served-model-name`; declared
        // `entry.aliases` are rewritten to `model_id` on outbound requests and echoed back in
        // JSON/SSE responses by the swap proxy so child `flare run` needs no multi-alias flag.
        argv.push("--served-model-name".to_owned());
        argv.push(model_id.to_owned());

        if let Some(key_file) = &entry.api_key_file {
            argv.push("--api-key-file".to_owned());
            argv.push(key_file.display().to_string());
        }
        argv.extend(entry.extra_args.iter().cloned());
        argv
    }

    async fn start_or_wake_inner(&self, model_id: &str) -> SwapOutcome {
        let Some(slot) = self.worker_slot(model_id) else {
            return SwapOutcome::Failed(format!("unknown model {model_id:?}"));
        };

        let (entry, mut current_state, mut base_url, bearer) = {
            let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
            // Detect unexpected child exit while asleep before attempting `/v1/wake_up`.
            if let Some(child) = w.child.as_mut()
                && let Ok(Some(_)) = child.try_wait()
            {
                w.child = None;
                w.state = WorkerRuntimeState::Stopped;
            }
            if w.state == WorkerRuntimeState::Ready {
                return SwapOutcome::Ready;
            }
            let prev = w.state;
            w.state = WorkerRuntimeState::Starting;
            (
                w.entry.clone(),
                prev,
                w.base_url.clone(),
                w.bearer_token.clone(),
            )
        };

        // Fast path: wake an existing sleeping worker via `POST /v1/wake_up`.
        if matches!(current_state, WorkerRuntimeState::Sleeping(_))
            && let Some(url) = base_url.as_deref()
        {
            match self
                .wake_sleeping_worker(model_id, &slot, &entry, url, bearer.as_deref())
                .await
            {
                Ok(()) => {
                    self.metrics.record_wake(model_id);
                    return SwapOutcome::Ready;
                }
                Err((outcome, should_cold_respawn)) => {
                    if !should_cold_respawn || entry.core.is_none() {
                        return outcome;
                    }
                    // Managed child process failed to wake repeatedly or timed out: terminate it so
                    // VRAM is deterministically released, then fall through to a fresh cold spawn.
                    self.terminate_managed_child(&slot, entry.stop_timeout).await;
                    current_state = WorkerRuntimeState::Stopped;
                    base_url = None;
                }
            }
        }

        let _ = current_state;

        // Attached `endpoint` worker: probe `/health` and wake if currently sleeping.
        if entry.core.is_none() {
            let Some(url) = base_url.as_deref() else {
                return SwapOutcome::Failed("missing endpoint URL".into());
            };
            return self
                .attach_endpoint_worker(model_id, &slot, &entry, url, bearer.as_deref())
                .await;
        }

        // Cold-spawn child `flare run`.
        let port = match entry.port {
            Some(p) => p,
            None => match allocate_ephemeral_loopback_port() {
                Ok(p) => p,
                Err(e) => {
                    let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                    w.state = WorkerRuntimeState::Stopped;
                    return SwapOutcome::Failed(format!("cannot allocate loopback port: {e}"));
                }
            },
        };
        let argv = Self::build_child_argv(
            model_id,
            &entry,
            port,
            self.global_config_path.as_deref(),
        );
        let child = match Command::new(&self.flare_binary)
            .args(&argv)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                w.state = WorkerRuntimeState::Stopped;
                return SwapOutcome::Failed(format!(
                    "failed to spawn {}: {e}",
                    self.flare_binary.display()
                ));
            }
        };

        let url = format!("http://127.0.0.1:{port}");
        {
            let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
            w.child = Some(child);
            w.base_url = Some(url.clone());
        }

        let deadline = Instant::now() + entry.startup_timeout;
        loop {
            {
                let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(c) = w.child.as_mut()
                    && let Ok(Some(status)) = c.try_wait()
                {
                    w.child = None;
                    w.state = WorkerRuntimeState::Stopped;
                    return SwapOutcome::Failed(format!(
                        "child `flare run` exited during startup with {status}"
                    ));
                }
            }
            if let Ok(ProbeHealth::Awake) = self.probe_health(&url).await {
                let card = self.fetch_worker_card(&url, bearer.as_deref()).await;
                let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                w.state = WorkerRuntimeState::Ready;
                w.wake_failures = 0;
                if let Some(c) = card {
                    w.discovered_card = Some(c);
                }
                self.metrics.record_cold_start(model_id);
                return SwapOutcome::Ready;
            }
            if Instant::now() >= deadline {
                self.terminate_managed_child(&slot, entry.stop_timeout).await;
                return SwapOutcome::Failed(format!(
                    "startup timed out after {:?}",
                    entry.startup_timeout
                ));
            }
            tokio::time::sleep(self.poll_interval).await;
        }
    }

    async fn attach_endpoint_worker(
        &self,
        model_id: &str,
        slot: &Arc<Mutex<ManagedWorker>>,
        entry: &ModelEntry,
        url: &str,
        bearer: Option<&str>,
    ) -> SwapOutcome {
        match self.probe_health(url).await {
            Ok(ProbeHealth::Awake) => {
                let card = self.fetch_worker_card(url, bearer).await;
                let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                w.state = WorkerRuntimeState::Ready;
                w.wake_failures = 0;
                if let Some(c) = card {
                    w.discovered_card = Some(c);
                }
                SwapOutcome::Ready
            }
            Ok(ProbeHealth::Sleeping(_)) => {
                match self
                    .wake_sleeping_worker(model_id, slot, entry, url, bearer)
                    .await
                {
                    Ok(()) => {
                        self.metrics.record_wake(model_id);
                        SwapOutcome::Ready
                    }
                    Err((outcome, _)) => outcome,
                }
            }
            Ok(ProbeHealth::Unhealthy(code)) => {
                let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                w.state = WorkerRuntimeState::Stopped;
                SwapOutcome::Failed(format!("worker /health answered HTTP {code}"))
            }
            Err(err) => {
                let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                w.state = WorkerRuntimeState::Stopped;
                SwapOutcome::MachineAway(err)
            }
        }
    }

    async fn wake_sleeping_worker(
        &self,
        _model_id: &str,
        slot: &Arc<Mutex<ManagedWorker>>,
        entry: &ModelEntry,
        url: &str,
        bearer: Option<&str>,
    ) -> Result<(), (SwapOutcome, bool)> {
        let wake_path = match entry.wake_mode.as_deref() {
            Some("progressive") => "/v1/wake_up?mode=progressive",
            _ => "/v1/wake_up",
        };
        let wake_url = format!("{url}{wake_path}");

        loop {
            let res = tokio::time::timeout(
                entry.startup_timeout,
                self.post_control(&wake_url, bearer),
            )
            .await;

            match res {
                Err(_) => {
                    let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                    w.state = WorkerRuntimeState::Sleeping(1);
                    return Err((
                        SwapOutcome::Failed(format!(
                            "wake timed out after {:?}",
                            entry.startup_timeout
                        )),
                        true,
                    ));
                }
                Ok(Err(transport_err)) => {
                    let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                    w.state = WorkerRuntimeState::Sleeping(1);
                    return Err((SwapOutcome::MachineAway(transport_err), false));
                }
                Ok(Ok((status, body_text))) if status.is_success() => {
                    let _ = body_text;
                    // Confirm `/health` reports `"ok"` before marking Ready.
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while Instant::now() < deadline {
                        if let Ok(ProbeHealth::Awake) = self.probe_health(url).await {
                            let card = self.fetch_worker_card(url, bearer).await;
                            let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                            w.state = WorkerRuntimeState::Ready;
                            w.wake_failures = 0;
                            if let Some(c) = card {
                                w.discovered_card = Some(c);
                            }
                            return Ok(());
                        }
                        tokio::time::sleep(self.poll_interval).await;
                    }
                    let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                    w.wake_failures += 1;
                    let tries = w.wake_failures;
                    return Err((
                        SwapOutcome::Failed(
                            "worker did not report healthy after /v1/wake_up".into(),
                        ),
                        tries >= MAX_WAKE_ATTEMPTS,
                    ));
                }
                Ok(Ok((status, body_text))) => {
                    let tries = {
                        let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
                        w.wake_failures += 1;
                        w.wake_failures
                    };
                    if tries >= MAX_WAKE_ATTEMPTS {
                        return Err((
                            SwapOutcome::Failed(format!(
                                "/v1/wake_up failed {tries} times (HTTP {status}: {body_text})"
                            )),
                            true,
                        ));
                    }
                    tokio::time::sleep(self.poll_interval).await;
                }
            }
        }
    }

    async fn sleep_or_stop_inner(
        &self,
        model_id: &str,
        timeout_override: Option<Duration>,
    ) -> Result<WorkerRuntimeState, String> {
        let Some(slot) = self.worker_slot(model_id) else {
            return Err(format!("unknown model {model_id:?}"));
        };

        let (entry, prev_state, base_url, bearer) = {
            let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
            match w.state {
                WorkerRuntimeState::Stopped => return Ok(WorkerRuntimeState::Stopped),
                WorkerRuntimeState::Sleeping(lvl) => {
                    // Verify via `/health` that a sleeping worker did not wake externally.
                    (
                        w.entry.clone(),
                        WorkerRuntimeState::Sleeping(lvl),
                        w.base_url.clone(),
                        w.bearer_token.clone(),
                    )
                }
                other => {
                    w.state = WorkerRuntimeState::Stopping;
                    (
                        w.entry.clone(),
                        other,
                        w.base_url.clone(),
                        w.bearer_token.clone(),
                    )
                }
            }
        };

        if let WorkerRuntimeState::Sleeping(_lvl) = prev_state
            && let Some(url) = base_url.as_deref()
        {
            if let Ok(ProbeHealth::Sleeping(confirmed)) = self.probe_health(url).await {
                return Ok(WorkerRuntimeState::Sleeping(confirmed));
            }
            // Engine reports awake despite local sleep state: proceed to put it to sleep again.
            slot.lock().unwrap_or_else(|e| e.into_inner()).state = WorkerRuntimeState::Stopping;
        }

        let drain_timeout = timeout_override.unwrap_or(entry.sleep_timeout);
        if entry.sleep_level != SleepPolicy::Process
            && let Some(url) = base_url.as_deref()
        {
            match self
                .try_vmm_sleep(&entry, url, bearer.as_deref(), drain_timeout)
                .await
            {
                Ok(confirmed_level) => {
                    slot.lock().unwrap_or_else(|e| e.into_inner()).state =
                        WorkerRuntimeState::Sleeping(confirmed_level);
                    self.metrics.record_sleep(model_id, confirmed_level);
                    return Ok(WorkerRuntimeState::Sleeping(confirmed_level));
                }
                Err(sleep_err) => {
                    if entry.core.is_none() {
                        slot.lock().unwrap_or_else(|e| e.into_inner()).state =
                            WorkerRuntimeState::Ready;
                        return Err(sleep_err);
                    }
                    // Managed child `flare run` fallback: terminate the process cleanly so VRAM is
                    // guaranteed free before the incoming model wakes or starts.
                }
            }
        }

        if entry.core.is_some() {
            self.terminate_managed_child(&slot, timeout_override.unwrap_or(entry.stop_timeout))
                .await;
            self.metrics.record_stop(model_id);
            Ok(WorkerRuntimeState::Stopped)
        } else {
            slot.lock().unwrap_or_else(|e| e.into_inner()).state = WorkerRuntimeState::Stopped;
            Ok(WorkerRuntimeState::Stopped)
        }
    }

    async fn try_vmm_sleep(
        &self,
        entry: &ModelEntry,
        base_url: &str,
        bearer: Option<&str>,
        drain_timeout: Duration,
    ) -> Result<u8, String> {
        let levels_to_try: &[u8] = match entry.sleep_level {
            SleepPolicy::Level1 => &[1],
            SleepPolicy::Level2 => &[2],
            SleepPolicy::Auto => &[1, 2],
            SleepPolicy::Process => return Err("process stop configured".into()),
        };

        let timeout_secs = drain_timeout.as_secs().clamp(1, 3600);
        let deadline = Instant::now() + drain_timeout + Duration::from_secs(5);

        'level_loop: for &level in levels_to_try {
            let mut query = format!("/v1/sleep?level={level}&timeout_seconds={timeout_secs}");
            if level == 1
                && let Some(backing) = &entry.sleep_backing
            {
                query.push_str(&format!("&backing={backing}"));
            }
            if let Some(warm) = entry.warm_index {
                query.push_str(&format!("&warm_index={warm}"));
            }
            let sleep_url = format!("{base_url}{query}");

            loop {
                let (status, body) = self.post_control(&sleep_url, bearer).await?;
                if status.is_success() {
                    // Verify `/health` reports `{"status":"sleeping"}`.
                    if let Ok(ProbeHealth::Sleeping(reported_lvl)) =
                        self.probe_health(base_url).await
                    {
                        return Ok(reported_lvl);
                    }
                    return Ok(level);
                }
                if status == StatusCode::CONFLICT {
                    if Instant::now() >= deadline {
                        return Err(format!(
                            "/v1/sleep timed out draining active requests (409: {body})"
                        ));
                    }
                    tokio::time::sleep(self.sleep_retry_interval).await;
                    continue;
                }
                if status == StatusCode::BAD_REQUEST && entry.sleep_level == SleepPolicy::Auto && level == 1 {
                    // Integrated unified-memory GPU rejects level 1 with HTTP 400: retry level 2.
                    continue 'level_loop;
                }
                return Err(format!("/v1/sleep answered HTTP {status}: {body}"));
            }
        }
        Err("all VMM sleep levels rejected by worker".into())
    }

    async fn terminate_managed_child(
        &self,
        slot: &Arc<Mutex<ManagedWorker>>,
        stop_timeout: Duration,
    ) {
        let child_opt = {
            let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
            w.state = WorkerRuntimeState::Stopping;
            w.child.take()
        };
        if let Some(mut child) = child_opt {
            #[cfg(unix)]
            {
                // SAFETY: `child.id()` belongs to an unawaited child process owned by `ManagedWorker`.
                unsafe {
                    let _ = libc::kill(child.id() as libc::pid_t, libc::SIGTERM);
                }
            }
            let deadline = Instant::now() + stop_timeout;
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => {
                        tokio::time::sleep(Duration::from_millis(25)).await;
                    }
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                }
            }
        }
        let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
        w.state = WorkerRuntimeState::Stopped;
        w.base_url = w.entry.endpoint.clone();
    }

    async fn probe_health(&self, base_url: &str) -> Result<ProbeHealth, String> {
        let uri: http::Uri = format!("{base_url}/health")
            .parse()
            .map_err(|e: http::uri::InvalidUri| e.to_string())?;
        let req = Request::builder()
            .method(Method::GET)
            .uri(uri)
            .body(Empty::<Bytes>::new())
            .map_err(|e| e.to_string())?;
        let resp = tokio::time::timeout(CONTROL_CONNECT_TIMEOUT, self.http_client.request(req))
            .await
            .map_err(|_| "health check timed out".to_owned())?
            .map_err(|e| e.to_string())?;
        let status = resp.status();
        let body = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| e.to_string())?
            .to_bytes();
        if !status.is_success() {
            return Ok(ProbeHealth::Unhealthy(status.as_u16()));
        }
        if let Ok(val) = serde_json::from_slice::<Value>(&body)
            && val.get("status").and_then(Value::as_str) == Some("sleeping")
        {
            let level = val
                .get("level")
                .and_then(Value::as_u64)
                .map_or(1u8, |n| n as u8);
            return Ok(ProbeHealth::Sleeping(level));
        }
        Ok(ProbeHealth::Awake)
    }

    async fn fetch_worker_card(&self, base_url: &str, bearer: Option<&str>) -> Option<Value> {
        let uri: http::Uri = format!("{base_url}/v1/models").parse().ok()?;
        let mut builder = Request::builder().method(Method::GET).uri(uri);
        if let Some(tok) = bearer {
            builder = builder.header(http::header::AUTHORIZATION, format!("Bearer {tok}"));
        }
        let req = builder.body(Empty::<Bytes>::new()).ok()?;
        let resp = tokio::time::timeout(CONTROL_CONNECT_TIMEOUT, self.http_client.request(req))
            .await
            .ok()?
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let bytes = resp.into_body().collect().await.ok()?.to_bytes();
        let parsed: Value = serde_json::from_slice(&bytes).ok()?;
        parsed
            .get("data")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .cloned()
    }

    async fn post_control(
        &self,
        full_url: &str,
        bearer: Option<&str>,
    ) -> Result<(StatusCode, String), String> {
        let uri: http::Uri = full_url
            .parse()
            .map_err(|e: http::uri::InvalidUri| e.to_string())?;
        let mut builder = Request::builder().method(Method::POST).uri(uri);
        if let Some(tok) = bearer {
            builder = builder.header(http::header::AUTHORIZATION, format!("Bearer {tok}"));
        }
        let req = builder
            .body(Empty::<Bytes>::new())
            .map_err(|e| e.to_string())?;
        let resp = self
            .http_client
            .request(req)
            .await
            .map_err(|e| e.to_string())?;
        let status = resp.status();
        let bytes = resp
            .into_body()
            .collect()
            .await
            .map_err(|e| e.to_string())?
            .to_bytes();
        let text = String::from_utf8_lossy(&bytes[..bytes.len().min(512)])
            .trim()
            .to_owned();
        Ok((status, text))
    }

    fn build_model_card(&self, model_id: &str, w: &ManagedWorker) -> Value {
        let root_name = w
            .entry
            .core
            .as_deref()
            .or(w.entry.endpoint.as_deref())
            .unwrap_or(model_id);
        let mut card = w.discovered_card.clone().unwrap_or_else(|| {
            json!({
                "id": model_id,
                "object": "model",
                "created": w.created_unix,
                "owned_by": "local",
                "root": root_name,
                "parent": null,
            })
        });
        if let Some(obj) = card.as_object_mut() {
            obj.insert("id".into(), json!(model_id));
            obj.insert(
                "flare_swap".into(),
                json!({
                    "state": w.state.as_str(),
                    "sleeping": matches!(w.state, WorkerRuntimeState::Sleeping(_)),
                    "sleep_level": w.state.sleep_level(),
                    "aliases": w.entry.aliases,
                    "max_concurrency": w.entry.max_concurrency,
                }),
            );
        }
        card
    }
}

enum ProbeHealth {
    Awake,
    Sleeping(u8),
    Unhealthy(u16),
}

fn allocate_ephemeral_loopback_port() -> std::io::Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

impl WorkerBackend for FlareWorkerManager {
    fn start_or_wake<'a>(
        &'a self,
        model_id: &'a str,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = SwapOutcome> + Send + 'a>> {
        Box::pin(self.start_or_wake_inner(model_id))
    }

    fn sleep_or_stop<'a>(
        &'a self,
        model_id: &'a str,
        timeout_override: Option<Duration>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<WorkerRuntimeState, String>> + Send + 'a>>
    {
        Box::pin(self.sleep_or_stop_inner(model_id, timeout_override))
    }

    fn endpoint_for(&self, model_id: &str) -> Option<(String, Option<String>)> {
        let slot = self.worker_slot(model_id)?;
        let w = slot.lock().unwrap_or_else(|e| e.into_inner());
        let url = w.base_url.clone()?;
        Some((url, w.bearer_token.clone()))
    }

    fn worker_state(&self, model_id: &str) -> WorkerRuntimeState {
        let Some(slot) = self.worker_slot(model_id) else {
            return WorkerRuntimeState::Stopped;
        };
        let w = slot.lock().unwrap_or_else(|e| e.into_inner());
        w.state
    }

    fn all_states(&self) -> BTreeMap<String, WorkerRuntimeState> {
        let guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .map(|(id, slot)| {
                let w = slot.lock().unwrap_or_else(|e| e.into_inner());
                (id.clone(), w.state)
            })
            .collect()
    }

    fn snapshots(&self) -> Vec<WorkerSnapshot> {
        let guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .iter()
            .map(|(id, slot)| {
                let w = slot.lock().unwrap_or_else(|e| e.into_inner());
                WorkerSnapshot {
                    model: id.clone(),
                    state: w.state,
                    endpoint: w.base_url.clone(),
                }
            })
            .collect()
    }

    fn list_models_json(&self) -> Value {
        let mut data = Vec::new();
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        {
            let guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            for (id, slot) in guard.iter() {
                let w = slot.lock().unwrap_or_else(|e| e.into_inner());
                data.push(self.build_model_card(id, &w));
            }
        }
        for (group_name, group) in &self.catalogue.alias_groups {
            if group.unlisted || self.catalogue.models.contains_key(group_name) {
                continue;
            }
            data.push(json!({
                "id": group_name,
                "object": "model",
                "created": created,
                "owned_by": "flare-swap",
                "root": group.models.first().cloned().unwrap_or_default(),
                "parent": null,
                "flare_swap": {
                    "alias_group": true,
                    "balance": group.balance.as_str(),
                    "models": group.models,
                    "description": group.description,
                }
            }));
        }
        json!({
            "object": "list",
            "data": data,
        })
    }

    fn get_model_json(&self, queried_name: &str) -> Option<Value> {
        if let Some(canonical) = self.catalogue.resolve_model_id(queried_name)
            && let Some(slot) = self.worker_slot(canonical)
        {
            let w = slot.lock().unwrap_or_else(|e| e.into_inner());
            let mut card = self.build_model_card(canonical, &w);
            if queried_name != canonical
                && let Some(obj) = card.as_object_mut()
            {
                obj.insert("id".into(), json!(queried_name));
            }
            return Some(card);
        }
        let group = self.catalogue.alias_groups.get(queried_name)?;
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs();
        Some(json!({
            "id": queried_name,
            "object": "model",
            "created": created,
            "owned_by": "flare-swap",
            "root": group.models.first().cloned().unwrap_or_default(),
            "parent": null,
            "flare_swap": {
                "alias_group": true,
                "balance": group.balance.as_str(),
                "models": group.models,
                "description": group.description,
            }
        }))
    }

    fn shutdown_all(&self) {
        let slots: Vec<Arc<Mutex<ManagedWorker>>> = {
            let guard = self.workers.lock().unwrap_or_else(|e| e.into_inner());
            guard.values().cloned().collect()
        };
        for slot in slots {
            let mut w = slot.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(mut child) = w.child.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
            w.state = WorkerRuntimeState::Stopped;
        }
    }
}

impl Drop for FlareWorkerManager {
    fn drop(&mut self) {
        self.shutdown_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::Full;
    use hyper::{server::conn::http1, service::service_fn};
    use hyper_util::rt::TokioIo;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::net::TcpListener as AsyncTcpListener;

    #[test]
    fn child_argv_enforces_no_wake_on_request_and_no_advertise_and_aliases() {
        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.qwen]
core = "Qwen/Qwen3-30B-FLARE"
aliases = ["coder", "q3"]
gpus = [0, 1]
tensor_parallel = 2
memory_limit = "30G"
max_concurrency = 8
"#,
        )
        .unwrap();
        let argv = FlareWorkerManager::build_child_argv(
            "qwen",
            &cat.models["qwen"],
            18123,
            Some(Path::new("/etc/flare/config.toml")),
        );
        assert!(argv.contains(&"--no-wake-on-request".to_owned()));
        assert!(argv.contains(&"--no-advertise".to_owned()));
        assert!(argv.windows(2).any(|w| w == ["--gpus", "0,1"]));
        assert!(argv.windows(2).any(|w| w == ["--tensor-parallel", "2"]));
        assert!(argv.windows(2).any(|w| w == ["--memory-limit", "30G"]));
        assert!(argv.windows(2).any(|w| w == ["--max-concurrency", "8"]));
        assert!(argv.windows(2).any(|w| w == ["--served-model-name", "qwen"]));
        assert_eq!(
            argv.iter().filter(|a| a.as_str() == "--served-model-name").count(),
            1
        );

        let auto_cat = SwapCatalogue::from_toml_str(
            r#"
[models.auto]
core = "Qwen/Qwen3-8B-FLARE"
"#,
        )
        .unwrap();
        let auto_argv =
            FlareWorkerManager::build_child_argv("auto", &auto_cat.models["auto"], 18124, None);
        assert!(!auto_argv.contains(&"--max-concurrency".to_owned()));
    }

    #[tokio::test]
    async fn vmm_sleep_retries_409_drain_falls_back_level1_to_level2_and_wakes() {
        let sleep_calls = Arc::new(AtomicUsize::new(0));
        let sleep_level = Arc::new(AtomicUsize::new(0)); // 0 = awake, 1 or 2 = sleeping
        let listener = AsyncTcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let sc = sleep_calls.clone();
        let sl = sleep_level.clone();
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let sc = sc.clone();
                let sl = sl.clone();
                tokio::spawn(async move {
                    let svc = service_fn(move |req: Request<hyper::body::Incoming>| {
                        let sc = sc.clone();
                        let sl = sl.clone();
                        async move {
                            let path = req.uri().path();
                            let query = req.uri().query().unwrap_or("");
                            let (status, body) = match (req.method(), path) {
                                (&Method::GET, "/health") => {
                                    let lvl = sl.load(Ordering::SeqCst);
                                    if lvl == 0 {
                                        (StatusCode::OK, json!({"status":"ok"}).to_string())
                                    } else {
                                        (
                                            StatusCode::OK,
                                            json!({"status":"sleeping","level":lvl}).to_string(),
                                        )
                                    }
                                }
                                (&Method::GET, "/v1/models") => (
                                    StatusCode::OK,
                                    json!({
                                        "object": "list",
                                        "data": [{"id": "integrated-core", "object": "model", "max_model_len": 131072}]
                                    })
                                    .to_string(),
                                ),
                                (&Method::POST, "/v1/sleep") => {
                                    let n = sc.fetch_add(1, Ordering::SeqCst);
                                    if query.contains("level=1") {
                                        // Simulate integrated unified-memory GPU rejecting level 1 with 400!
                                        (
                                            StatusCode::BAD_REQUEST,
                                            json!({"error":{"code":"unsupported_feature"}}).to_string(),
                                        )
                                    } else if n == 1 {
                                        // First level=2 call simulates in-flight drain 409 Conflict!
                                        (
                                            StatusCode::CONFLICT,
                                            json!({"error":{"message":"draining"}}).to_string(),
                                        )
                                    } else {
                                        sl.store(2, Ordering::SeqCst);
                                        (
                                            StatusCode::OK,
                                            json!({"is_sleeping":true,"level":2}).to_string(),
                                        )
                                    }
                                }
                                (&Method::POST, "/v1/wake_up") => {
                                    sl.store(0, Ordering::SeqCst);
                                    (StatusCode::OK, json!({"is_sleeping":false}).to_string())
                                }
                                _ => (StatusCode::NOT_FOUND, "{}".to_owned()),
                            };
                            Ok::<_, std::convert::Infallible>(
                                http::Response::builder()
                                    .status(status)
                                    .header("content-type", "application/json")
                                    .body(Full::new(Bytes::from(body)))
                                    .unwrap(),
                            )
                        }
                    });
                    let _ = http1::Builder::new()
                        .serve_connection(TokioIo::new(stream), svc)
                        .await;
                });
            }
        });

        let cat = SwapCatalogue::from_toml_str(&format!(
            r#"
[models.spark]
endpoint = "http://{addr}"
aliases = ["spark-alias"]
sleep_level = "auto"
[alias_groups.spark-ha]
models = ["spark"]
balance = "loaded"
"#
        ))
        .unwrap();
        let metrics = Arc::new(SwapMetrics::new(["spark"]));
        let mgr =
            FlareWorkerManager::new(cat, PathBuf::from("flare"), None, metrics.clone())
                .unwrap()
                .with_fast_intervals();

        assert_eq!(mgr.start_or_wake("spark").await, SwapOutcome::Ready);
        let card = mgr.get_model_json("spark-alias").unwrap();
        assert_eq!(card["id"], "spark-alias");
        assert_eq!(card["max_model_len"], 131072);

        // `auto` tries level=1 (gets 400), retries level=2 (gets 409 once, then 200) -> Sleeping(2)!
        let sleep_state = mgr.sleep_or_stop("spark", None).await.unwrap();
        assert_eq!(sleep_state, WorkerRuntimeState::Sleeping(2));
        assert_eq!(sleep_calls.load(Ordering::SeqCst), 3);

        let list = mgr.list_models_json();
        assert_eq!(list["data"].as_array().unwrap().len(), 2); // `spark` + `spark-ha`

        // Wake back to Ready!
        assert_eq!(mgr.start_or_wake("spark").await, SwapOutcome::Ready);
        assert_eq!(mgr.worker_state("spark"), WorkerRuntimeState::Ready);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn managed_child_process_falls_back_to_sigterm_when_vmm_sleep_unsupported() {
        let dir = tempfile::tempdir().unwrap();
        let script_path = dir.path().join("mock-flare.py");
        std::fs::write(
            &script_path,
            r#"#!/usr/bin/env python3
import http.server, json, sys

port = int(sys.argv[sys.argv.index("--port") + 1])

class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": "ok"}).encode()
            self.send_response(200)
        elif self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "non-vmm", "object": "model"}]}).encode()
            self.send_response(200)
        else:
            body = b"{}"
            self.send_response(404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def do_POST(self):
        # Reject VMM sleep with HTTP 400 unsupported_feature to exercise cold process fallback!
        body = json.dumps({"error": {"code": "unsupported_feature"}}).encode()
        self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
"#,
        )
        .unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script_path, std::fs::Permissions::from_mode(0o755)).unwrap();

        let cat = SwapCatalogue::from_toml_str(
            r#"
[models.legacy]
core = "/tmp/non-vmm.safetensors"
sleep_level = "1"
startup_timeout = "10s"
stop_timeout = "5s"
"#,
        )
        .unwrap();
        let metrics = Arc::new(SwapMetrics::new(["legacy"]));
        let mgr = FlareWorkerManager::new(cat, script_path, None, metrics.clone())
            .unwrap()
            .with_fast_intervals();

        assert_eq!(mgr.start_or_wake("legacy").await, SwapOutcome::Ready);
        assert_eq!(mgr.worker_state("legacy"), WorkerRuntimeState::Ready);

        // `/v1/sleep` returns 400 -> manager falls back to SIGTERM and reaps child cleanly to `Stopped`!
        let st = mgr.sleep_or_stop("legacy", None).await.unwrap();
        assert_eq!(st, WorkerRuntimeState::Stopped);

        // Cold respawn brings a fresh child process back to `Ready`!
        assert_eq!(mgr.start_or_wake("legacy").await, SwapOutcome::Ready);
        mgr.shutdown_all();
    }
}
