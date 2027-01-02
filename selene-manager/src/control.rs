/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Starting, serving and stopping a manager: the store's owner thread, the pool actor, the
//! Unix socket every instance on this host connects to, the optional listener for instances on
//! other hosts, and the metrics endpoint.

use crate::{
    Result, invalid,
    proto::v2::pool_server::PoolServer,
    store::{Config, Store, StoreCommand},
};
use std::{
    fs,
    io::{self, Read, Write},
    net::TcpListener,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::fs::{FileTypeExt, PermissionsExt},
    },
    path::{Path, PathBuf},
    pin::Pin,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll},
    thread,
    time::{Duration, Instant},
};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::UnixStream,
    sync::{Notify, mpsc, oneshot},
};
use tokio_stream::{StreamExt, wrappers::TcpListenerStream, wrappers::UnixListenerStream};
use tonic::transport::{
    Server,
    server::{Connected, UdsConnectInfo},
};

#[derive(Clone, Debug)]
pub(crate) struct UnixConnectInfo {
    pub uds: UdsConnectInfo,
    pub pidfd: Option<Arc<OwnedFd>>,
}

struct UnixConnection {
    stream: UnixStream,
    info: UnixConnectInfo,
}

impl UnixConnection {
    fn new(stream: UnixStream, pidfd_warning_logged: &mut bool) -> Self {
        let uds = stream.connect_info();
        let pidfd = if let Some(cred) = uds.peer_cred {
            match peer_pidfd(&stream) {
                Ok(fd) => Some(Arc::new(fd)),
                Err(error) => {
                    if cred.pid() == Some(0)
                        && !*pidfd_warning_logged
                        && cred.uid() == unsafe { libc::geteuid() }
                        && cred.gid() == unsafe { libc::getegid() }
                    {
                        *pidfd_warning_logged = true;
                        if error.raw_os_error() == Some(libc::ENOPROTOOPT) {
                            eprintln!(
                                "selene: no shared memory for a peer outside the manager's PID \
                                 namespace: SO_PEERPIDFD requires Linux 6.5+; share a PID namespace \
                                 or use --listen"
                            );
                        } else {
                            eprintln!(
                                "selene: no shared memory for a peer outside the manager's PID \
                                 namespace: SO_PEERPIDFD failed: {error}"
                            );
                        }
                    }
                    None
                }
            }
        } else {
            None
        };
        Self {
            stream,
            info: UnixConnectInfo { uds, pidfd },
        }
    }
}

fn peer_pidfd(stream: &UnixStream) -> io::Result<OwnedFd> {
    let mut fd: libc::c_int = -1;
    let mut length = std::mem::size_of_val(&fd) as libc::socklen_t;
    let result = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERPIDFD,
            (&mut fd as *mut libc::c_int).cast(),
            &mut length,
        )
    };
    if result != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

impl Connected for UnixConnection {
    type ConnectInfo = UnixConnectInfo;

    fn connect_info(&self) -> Self::ConnectInfo {
        self.info.clone()
    }
}

impl AsyncRead for UnixConnection {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for UnixConnection {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }

    fn is_write_vectored(&self) -> bool {
        self.stream.is_write_vectored()
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.stream).poll_write_vectored(cx, bufs)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

impl tonic::transport::server::Connected for Box<dyn crate::data::channel::Conn> {
    type ConnectInfo = ();
    fn connect_info(&self) {}
}

const MAX_MESSAGE: usize = 16 * 1024 * 1024;

const SHUTDOWN_BUDGET: Duration = Duration::from_secs(270);
const H2_KEEPALIVE: Duration = Duration::from_secs(10);
const H2_TIMEOUT: Duration = Duration::from_secs(20);

pub use serve as run;

/// Progress events emitted by [`serve_with_observer`] across startup and graceful shutdown.
pub trait StartupObserver: Send {
    /// Start a named startup or shutdown phase, with an optional determinate item total.
    fn begin_phase(&mut self, label: &str, total: Option<u64>);
    /// Update the active phase's detail text and optional `(completed, total)` progress.
    fn update_phase(&mut self, detail: &str, progress: Option<(u64, u64)>);
    /// Mark the active phase completed with summary `detail`.
    fn finish_phase(&mut self, detail: &str);
    /// Mark the active phase failed with `detail`.
    fn fail_phase(&mut self, detail: &str);
    /// Emit a startup warning outside active phase redraws.
    fn warn(&mut self, message: &str) {
        eprintln!("{message}");
    }
    /// Called once all listeners are adopted and the cache server is ready to accept sessions.
    fn ready(&mut self);
}

pub(crate) struct NoopObserver;

impl StartupObserver for NoopObserver {
    fn begin_phase(&mut self, _: &str, _: Option<u64>) {}
    fn update_phase(&mut self, _: &str, _: Option<(u64, u64)>) {}
    fn finish_phase(&mut self, _: &str) {}
    fn fail_phase(&mut self, _: &str) {}
    fn ready(&mut self) {}
}

/// Format a byte count using binary IEC units (`B`, `KiB`, `MiB`, `GiB`, `TiB`).
pub fn format_binary_bytes(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = KIB * 1024.0;
    const GIB: f64 = MIB * 1024.0;
    const TIB: f64 = GIB * 1024.0;
    let value = bytes as f64;
    if value >= TIB {
        format!("{:.1} TiB", value / TIB)
    } else if value >= GIB {
        format!("{:.1} GiB", value / GIB)
    } else if value >= MIB {
        format!("{:.1} MiB", value / MIB)
    } else if value >= KIB {
        format!("{:.1} KiB", value / KIB)
    } else {
        format!("{bytes} B")
    }
}

/// Stops the manager's threads and removes its socket, whether startup failed or serving
/// ended. Dropping it releases the store's instance and root locks with the owner thread.
struct Cleanup {
    deadline: Option<Instant>,
    stop: Arc<AtomicBool>,
    commands: mpsc::Sender<StoreCommand>,
    owner: Option<thread::JoinHandle<Vec<String>>>,
    tick: Option<thread::JoinHandle<()>>,
    metrics: Option<thread::JoinHandle<()>>,
    socket: PathBuf,
}

pub(crate) fn run_store_owner(
    mut store: Store,
    mut receiver: mpsc::Receiver<StoreCommand>,
    owner_stop: Arc<AtomicBool>,
    owner_error: Arc<Mutex<Option<io::Error>>>,
) -> Vec<String> {
    let mut warnings = Vec::new();
    let mut checked_regions = Instant::now();
    'outer: while let Some(mut command) = receiver.blocking_recv() {
        if !owner_stop.load(Ordering::Acquire)
            && checked_regions.elapsed() >= Duration::from_secs(1)
        {
            checked_regions = Instant::now();
            if let Err(error) = store.check_regions() {
                *owner_error.lock().unwrap() = Some(error);
                owner_stop.store(true, Ordering::Release);
            }
        }
        // Drain the batch before dispatching so queued operations are ordered by the
        // scheduler rather than by arrival.
        let mut batch = 64;
        loop {
            if let StoreCommand::Shutdown { deadline } = command {
                if !store.drain_until_collecting_warnings(deadline, &mut warnings) {
                    warnings.push(
                        "selene: shutdown deadline reached with unfinished checkpoint writes"
                            .to_owned(),
                    );
                    // A blocked kernel I/O still owns its registered buffers and the root lock.
                    thread::spawn(move || drop(store));
                    return warnings;
                }
                break 'outer;
            }
            store.handle(command);
            batch -= 1;
            if batch == 0 {
                break;
            }
            match receiver.try_recv() {
                Ok(next) => command = next,
                Err(tokio::sync::mpsc::error::TryRecvError::Empty) => break,
                Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => break 'outer,
            }
        }
        store.pump();
    }
    warnings
}

impl Cleanup {
    fn begin_shutdown(&mut self) -> Instant {
        let deadline = *self
            .deadline
            .get_or_insert_with(|| Instant::now() + SHUTDOWN_BUDGET);
        self.stop.store(true, Ordering::Release);
        deadline
    }

    fn finish(&mut self) -> Vec<String> {
        let deadline = self.begin_shutdown();
        // Unlink the socket while this process still holds the store's locks: no replacement
        // manager can have bound a new socket under the same path yet.
        let _ = fs::remove_file(&self.socket);
        // Delivery is guaranteed even when another sender is alive (the tick thread, the pool
        // or a handler task) and even with a full queue; the owner always exits, so the Store
        // and its locks are released. `serve` calls this from its own thread.
        let _ = self
            .commands
            .blocking_send(StoreCommand::Shutdown { deadline });
        // The tick thread exits when the owner closes its receiver. Metrics exits on the flag.
        if let Some(thread) = self.tick.take() {
            let _ = thread.join();
        }
        let warnings = self
            .owner
            .take()
            .and_then(|thread| thread.join().ok())
            .unwrap_or_default();
        if let Some(thread) = self.metrics.take() {
            let _ = thread.join();
        }
        warnings
    }
}

impl Drop for Cleanup {
    fn drop(&mut self) {
        for warning in self.finish() {
            eprintln!("{warning}");
        }
    }
}

/// Opens the store and serves the pool protocol until `stop` is set, then drains the claims in
/// flight, closes the sessions and releases everything.
pub fn serve(config: Config, stop: Arc<AtomicBool>) -> Result<()> {
    serve_with_observer(config, stop, NoopObserver)
}

/// Opens the store and serves the pool protocol, reporting startup and shutdown phases to
/// `observer`.
pub fn serve_with_observer(
    config: Config,
    stop: Arc<AtomicBool>,
    mut observer: impl StartupObserver + 'static,
) -> Result<()> {
    observer.begin_phase("Validate configuration", None);
    if let Err(error) = config.validate() {
        observer.fail_phase("invalid configuration");
        return Err(error);
    }
    let (h2_keepalive, h2_timeout) = (H2_KEEPALIVE, H2_TIMEOUT);
    #[cfg(any(test, feature = "test-support"))]
    let (h2_keepalive, h2_timeout) = config.h2_keepalive.unwrap_or((h2_keepalive, h2_timeout));
    // Validate TLS and network authentication token before anything is started or accepted:
    // a configuration error must not leave an accepting listener behind.
    let tls = match server_tls(&config) {
        Ok(tls) => tls,
        Err(error) => {
            observer.fail_phase("TLS configuration failed");
            return Err(error);
        }
    };
    let auth_token = match server_auth_token(&config) {
        Ok(token) => token,
        Err(error) => {
            observer.fail_phase("auth token failed");
            return Err(error);
        }
    };
    let mut mode_summary = format!("pool {}", config.name);
    if config.listen.is_some() {
        let transport = if config.tls_cert.is_some() {
            "TLS"
        } else if config.rdma_enabled() {
            "TCP+RDMA"
        } else {
            "TCP"
        };
        let auth = match (config.tls_client_ca.is_some(), config.auth_token_file.is_some()) {
            (true, true) => "mTLS+token",
            (true, false) => "mTLS",
            (false, true) => "token",
            (false, false) => "unauthenticated",
        };
        mode_summary.push_str(&format!(" · UDS + {transport} ({auth})"));
    } else {
        mode_summary.push_str(" · local UDS");
    }
    observer.finish_phase(&mode_summary);
    for warning in config.startup_warnings() {
        observer.warn(&warning);
    }
    #[cfg(any(test, feature = "test-support"))]
    let limits = config.limits.clone();
    #[cfg(not(any(test, feature = "test-support")))]
    let limits = flare_selene::shared::Limits::default();
    let drain_wait = Duration::from_millis(u64::from(limits.max_claim_deadline_ms) + 2000)
        .min(Duration::from_secs(240));
    let store = Store::open_with_observer(config.clone(), &mut observer)?;
    observer.begin_phase("Start cache server", None);
    let regions = Arc::new(store.regions());
    let directory = match socket_directory(&config.socket) {
        Some(directory) => directory,
        None => {
            observer.fail_phase("invalid socket directory");
            return Err(invalid("socket directory"));
        }
    };
    if let Err(error) = prepare_socket_directory(directory) {
        observer.fail_phase("socket directory failed");
        return Err(error);
    }
    if config.socket.exists() {
        let meta = match fs::symlink_metadata(&config.socket) {
            Ok(meta) => meta,
            Err(error) => {
                observer.fail_phase("socket check failed");
                return Err(error);
            }
        };
        if !meta.file_type().is_socket() {
            observer.fail_phase("socket path is not a socket");
            return Err(invalid("socket path is not a socket"));
        }
        if std::os::unix::net::UnixStream::connect(&config.socket).is_ok() {
            observer.fail_phase("socket already in use");
            return Err(invalid("socket is already in use"));
        }
        if let Err(error) = fs::remove_file(&config.socket) {
            observer.fail_phase("stale socket removal failed");
            return Err(error);
        }
    }
    // The runtime exists, and its signal handling is registered, before the socket does: a
    // termination signal during startup then waits for the server instead of killing the
    // process by default disposition.
    let runtime = match tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            observer.fail_phase("runtime creation failed");
            return Err(error);
        }
    };
    let (mut terminate, mut interrupt) = match runtime.block_on(async {
        Ok::<_, io::Error>((
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())?,
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::interrupt())?,
        ))
    }) {
        Ok(signals) => signals,
        Err(error) => {
            observer.fail_phase("signal registration failed");
            return Err(error);
        }
    };
    let (commands, receiver) = mpsc::channel::<StoreCommand>(64);
    store.set_wakeup(commands.clone());
    // Instances on other hosts copy through the data channel, which binds before the
    // pool exists so a taken port fails startup.
    let data_address = match config.data_address() {
        Ok(address) => address,
        Err(error) => {
            observer.fail_phase("invalid data listener address");
            return Err(error);
        }
    };
    let (channel, channel_events) = match data_address {
        Some(address) => {
            let listener = match std::net::TcpListener::bind(address) {
                Ok(listener) => listener,
                Err(error) => {
                    observer.fail_phase("data listener bind failed");
                    return Err(error);
                }
            };
            let local_addr = match listener.local_addr() {
                Ok(local_addr) => local_addr,
                Err(error) => {
                    observer.fail_phase("data listener address failed");
                    return Err(error);
                }
            };
            let rdma = match rdma_device(&config, &regions, local_addr.ip()) {
                Ok(rdma) => rdma,
                Err(error) => {
                    observer.fail_phase("RDMA device open failed");
                    return Err(error);
                }
            };
            let (hub, events) = match crate::data::channel::Hub::start(
                runtime.handle(),
                listener,
                regions.clone(),
                tls.clone(),
                flare_selene::shared::MAX_WINDOW_PAGES,
                rdma,
            ) {
                Ok(started) => started,
                Err(error) => {
                    observer.fail_phase("data hub start failed");
                    return Err(error);
                }
            };
            (Some(hub), Some(events))
        }
        None => (None, None),
    };
    // The pool actor runs on the runtime; its sessions arrive through the gRPC service.
    let (shm, staging_arena) = store.pool_view();
    let pool_config = crate::pool::PoolConfig {
        name: config.name.clone(),
        limits,
        encryption: if config.tls_cert.is_some() {
            crate::proto::v2::Encryption::Tls
        } else {
            crate::proto::v2::Encryption::Plaintext
        },
        transports: pool_transports(&config),
        channel: channel.clone(),
        regions: Some(regions.clone()),
        held: store.held_flag(),
    };
    let (pool_core, pool_handle, pool_events) =
        crate::pool::Core::new(pool_config, shm, staging_arena, Some(commands.clone()));
    let pool_service = crate::pool::PoolService::with_auth(pool_handle.clone(), auth_token);
    let pool_task = runtime.spawn(pool_core.run(pool_events));
    if let Some(mut events) = channel_events {
        let pool_events = pool_handle.events.clone();
        runtime.spawn(async move {
            while let Some(event) = events.recv().await {
                if pool_events
                    .send(crate::pool::core::Event::Channel(event))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        });
    }
    // Bind every listener before any thread starts, so a startup failure leaves no threads
    // and no locks behind; the guard below also removes the socket it creates.
    let metrics_address = config.metrics.map(|address| address.to_string());
    let metrics_listener = match bind_metrics(metrics_address.as_deref()) {
        Ok(listener) => listener,
        Err(error) => {
            observer.fail_phase("metrics listener bind failed");
            return Err(error);
        }
    };
    let bound_metrics_addr = metrics_listener
        .as_ref()
        .and_then(|l| l.local_addr().ok());
    let network_listener = match config.listen {
        Some(address) => {
            let listener = match std::net::TcpListener::bind(address) {
                Ok(listener) => listener,
                Err(error) => {
                    observer.fail_phase("network listener bind failed");
                    return Err(error);
                }
            };
            if let Err(error) = listener.set_nonblocking(true) {
                observer.fail_phase("network listener setup failed");
                return Err(error);
            }
            Some(listener)
        }
        None => None,
    };
    let bound_listen_addr = network_listener
        .as_ref()
        .and_then(|l| l.local_addr().ok());
    let listener = match std::os::unix::net::UnixListener::bind(&config.socket) {
        Ok(listener) => listener,
        Err(error) => {
            observer.fail_phase("Unix socket bind failed");
            return Err(invalid(format!(
                "cannot bind socket {} in {}: {error}",
                config.socket.display(),
                directory.display()
            )));
        }
    };
    let mut cleanup = Cleanup {
        deadline: None,
        stop: stop.clone(),
        commands: commands.clone(),
        owner: None,
        tick: None,
        metrics: None,
        socket: config.socket.clone(),
    };
    if let Err(error) = fs::set_permissions(&config.socket, fs::Permissions::from_mode(0o660)) {
        observer.fail_phase("socket permissions failed");
        return Err(error);
    }
    if let Err(error) = listener.set_nonblocking(true) {
        observer.fail_phase("Unix listener setup failed");
        return Err(error);
    }
    if let Some(listener) = metrics_listener {
        cleanup.metrics = Some(serve_metrics(
            listener,
            commands.clone(),
            pool_handle.shared.clone(),
            stop.clone(),
        ));
    }
    let region_error = Arc::new(Mutex::new(None));
    let owner_error = region_error.clone();
    let owner_stop = stop.clone();
    cleanup.owner = Some(thread::spawn(move || {
        run_store_owner(store, receiver, owner_stop, owner_error)
    }));
    let stop_notice = Arc::new(Notify::new());
    let tick_notice = stop_notice.clone();
    let tick_commands = commands.clone();
    let tick_stop = stop.clone();
    cleanup.tick = Some(thread::spawn(move || {
        let mut notified = false;
        loop {
            if tick_stop.load(Ordering::Acquire) && !notified {
                tick_notice.notify_one();
                notified = true;
            }
            thread::sleep(Duration::from_millis(10));
            if matches!(
                tick_commands.try_send(StoreCommand::Tick),
                Err(mpsc::error::TrySendError::Closed(_))
            ) {
                break;
            }
        }
    }));
    let mut server_detail = format!("unix:{}", config.socket.display());
    if let Some(addr) = bound_listen_addr {
        let scheme = if config.tls_cert.is_some() { "tls" } else { "tcp" };
        server_detail.push_str(&format!(" · {scheme}://{addr}"));
    }
    if let Some(addr) = bound_metrics_addr {
        server_detail.push_str(&format!(" · metrics http://{addr}/metrics"));
    }
    let observer = Arc::new(Mutex::new(observer));
    let ready_observer = observer.clone();
    let drain_observer = observer.clone();
    let startup_completed = Arc::new(AtomicBool::new(false));
    let ready_flag = startup_completed.clone();
    let shutdown_phase_started = Arc::new(AtomicBool::new(false));
    let drain_started_flag = shutdown_phase_started.clone();
    let shutdown = &mut cleanup;
    // The network listener outlives the stop request until the pool has drained its claims.
    let serve_stop = Arc::new(Notify::new());
    let network_stop = serve_stop.clone();
    let result = runtime.block_on(async move {
        let listener = match tokio::net::UnixListener::from_std(listener) {
            Ok(listener) => listener,
            Err(error) => {
                let mut obs = ready_observer.lock().unwrap_or_else(|e| e.into_inner());
                obs.fail_phase("Unix listener setup failed");
                return Err(error);
            }
        };
        let mut pidfd_warning_logged = false;
        let incoming = UnixListenerStream::new(listener).map(move |stream| {
            stream.map(|stream| UnixConnection::new(stream, &mut pidfd_warning_logged))
        });
        let mut builder = Server::builder()
            .http2_keepalive_interval(Some(h2_keepalive))
            .http2_keepalive_timeout(Some(h2_timeout));
        let service = PoolServer::new(pool_service)
            .max_decoding_message_size(MAX_MESSAGE)
            .max_encoding_message_size(MAX_MESSAGE);
        let server = builder.clone().add_service(service.clone());
        let network_task = match network_listener {
            Some(listener) => {
                let listener = match tokio::net::TcpListener::from_std(listener) {
                    Ok(listener) => listener,
                    Err(error) => {
                        let mut obs = ready_observer.lock().unwrap_or_else(|e| e.into_inner());
                        obs.fail_phase("network listener setup failed");
                        return Err(error);
                    }
                };
                Some(tokio::spawn(async move {
                    let (accepted, incoming) =
                        mpsc::channel::<io::Result<Box<dyn crate::data::channel::Conn>>>(64);
                    let accept = accept_network_streams(
                        TcpListenerStream::new(listener),
                        accepted,
                        tls,
                        NETWORK_ACCEPT_BACKOFF,
                        |stream| stream.set_nodelay(true),
                    );
                    let server = builder
                        .add_service(service)
                        .serve_with_incoming(tokio_stream::wrappers::ReceiverStream::new(incoming));
                    tokio::select! {
                        result = server => result
                            .map_err(|error| invalid(format!("network server: {error}"))),
                        result = accept => result,
                        _ = network_stop.notified() => Ok(()),
                    }
                }))
            }
            None => None,
        };
        {
            let mut obs = ready_observer.lock().unwrap_or_else(|e| e.into_inner());
            obs.finish_phase(&server_detail);
            obs.ready();
            ready_flag.store(true, Ordering::Release);
        }
        let server = server.serve_with_incoming(incoming);
        // A stop request first lets the pool finish the claims in flight, then closes
        // its sessions; only then do the listeners stop.
        let drain = {
            let events = pool_handle.events.clone();
            let drain_observer = drain_observer.clone();
            let drain_started_flag = drain_started_flag.clone();
            async move {
                tokio::select! {
                    _ = terminate.recv() => {}
                    _ = interrupt.recv() => {}
                    _ = stop_notice.notified() => {}
                }
                {
                    let mut obs = drain_observer.lock().unwrap_or_else(|e| e.into_inner());
                    obs.begin_phase("Shut down cache server", None);
                    obs.update_phase("draining active claims", None);
                    drain_started_flag.store(true, Ordering::Release);
                }
                let deadline = shutdown.begin_shutdown();
                let claim_deadline = deadline.min(Instant::now() + drain_wait);
                let _ = tokio::time::timeout_at(claim_deadline.into(), async {
                    let (done, finished) = oneshot::channel();
                    if events
                        .send(crate::pool::core::Event::Shutdown { done })
                        .await
                        .is_ok()
                    {
                        let _ = finished.await;
                    }
                })
                .await;
                {
                    let mut obs = drain_observer.lock().unwrap_or_else(|e| e.into_inner());
                    obs.update_phase("flushing store and releasing regions", None);
                }
            }
        };
        let local = tokio::select! {
            result = server => result
                .map_err(|error| invalid(format!("server: {error}"))),
            _ = drain => Ok(()),
        };
        // A local-server error must not leave the network listener waiting for a stop that no
        // signal will set.
        serve_stop.notify_one();
        if let Some(hub) = &channel {
            hub.shutdown();
        }
        pool_task.abort();
        if let Some(task) = network_task {
            let _ = task.await;
        }
        local
    });
    let shutdown_warnings = cleanup.finish();
    let region_err = region_error.lock().unwrap().take();
    {
        let mut obs = observer.lock().unwrap_or_else(|e| e.into_inner());
        if startup_completed.load(Ordering::Acquire) {
            if region_err.is_some() || result.is_err() {
                if !shutdown_phase_started.load(Ordering::Acquire) {
                    obs.begin_phase("Shut down cache server", None);
                }
                obs.fail_phase("stopped with error");
            } else if shutdown_phase_started.load(Ordering::Acquire) {
                obs.finish_phase("drained");
            }
        }
        for warning in shutdown_warnings {
            obs.warn(&warning);
        }
    }
    if let Some(error) = region_err {
        return Err(error);
    }
    result
    // `cleanup` stops and joins every thread and removes the socket on every path, before the
    // runtime drops.
}

/// The RDMA device the data channel offers, when `--rdma` asks for it. A manager that was asked
/// for RDMA and cannot have it does not start.
#[cfg(feature = "rdma")]
fn rdma_device(
    config: &crate::config::Config,
    regions: &Arc<crate::regions::LocalRegions>,
    local_address: std::net::IpAddr,
) -> Result<Option<Arc<dyn crate::data::channel::Rdma>>> {
    if !config.rdma_enabled() {
        return Ok(None);
    }
    let device = crate::data::ibv::Device::open(regions.clone(), local_address)
        .map_err(|error| invalid(format!("--rdma: {error}")))?;
    Ok(Some(Arc::new(device)))
}

#[cfg(not(feature = "rdma"))]
fn rdma_device(
    _: &crate::config::Config,
    _: &Arc<crate::regions::LocalRegions>,
    _: std::net::IpAddr,
) -> Result<Option<Arc<dyn crate::data::channel::Rdma>>> {
    Ok(None)
}

const NETWORK_ACCEPT_BACKOFF: Duration = Duration::from_millis(50);
const NETWORK_ACCEPT_WARN_INTERVAL: Duration = Duration::from_secs(5);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NetworkAcceptAction {
    /// Per-connection or interrupted accept error: retry immediately without stalling peers.
    Retry,
    /// Listener resource pressure or unexpected accept error: log (rate-limited) and back off
    /// without forwarding to tonic (which sleeps 1 s per error) or terminating live sessions.
    Backoff,
}

fn classify_network_accept_error(error: &io::Error) -> NetworkAcceptAction {
    match error.kind() {
        io::ErrorKind::Interrupted
        | io::ErrorKind::ConnectionAborted
        | io::ErrorKind::ConnectionReset
        | io::ErrorKind::WouldBlock => NetworkAcceptAction::Retry,
        _ => NetworkAcceptAction::Backoff,
    }
}

async fn accept_network_streams<S, F>(
    mut streams: S,
    accepted: mpsc::Sender<io::Result<Box<dyn crate::data::channel::Conn>>>,
    tls: Option<Arc<rustls::ServerConfig>>,
    backoff: Duration,
    mut configure_stream: F,
) -> io::Result<()>
where
    S: tokio_stream::Stream<Item = io::Result<tokio::net::TcpStream>> + Unpin,
    F: FnMut(&tokio::net::TcpStream) -> io::Result<()>,
{
    let handshake_permits = Arc::new(tokio::sync::Semaphore::new(64));
    let mut handshakes = tokio::task::JoinSet::new();
    let mut last_warn: Option<Instant> = None;
    while let Some(next) = streams.next().await {
        if accepted.is_closed() {
            break;
        }
        let stream = match next {
            Ok(stream) => {
                // Drop a socket that failed configuration (for example, a peer reset before
                // TCP_NODELAY) without forwarding io::Error to tonic's 1 s accept backoff.
                if configure_stream(&stream).is_err() {
                    continue;
                }
                stream
            }
            Err(error) => {
                match classify_network_accept_error(&error) {
                    NetworkAcceptAction::Retry => {}
                    NetworkAcceptAction::Backoff => {
                        let now = Instant::now();
                        if last_warn.is_none_or(|prev| {
                            now.duration_since(prev) >= NETWORK_ACCEPT_WARN_INTERVAL
                        }) {
                            eprintln!(
                                "selene: warning: the network control listener could not accept: {error}"
                            );
                            last_warn = Some(now);
                        }
                        tokio::time::sleep(backoff).await;
                    }
                }
                continue;
            }
        };
        let Ok(permit) = handshake_permits.clone().acquire_owned().await else {
            break;
        };
        let (tls, accepted) = (tls.clone(), accepted.clone());
        handshakes.spawn(async move {
            let _permit = permit;
            let conn = match tls {
                Some(config) => {
                    // Best-effort duplicate socket handle across the handshake
                    // so a rejected TLS 1.3 client certificate can half-close
                    // cleanly (FIN) instead of sending a TCP RST that discards
                    // the fatal alert when the client already piped HTTP/2.
                    // If duplication fails (e.g. under fd pressure), retain the
                    // original socket and run the TLS handshake normally.
                    let linger = {
                        use std::os::fd::AsFd;
                        stream
                            .as_fd()
                            .try_clone_to_owned()
                            .ok()
                            .map(std::net::TcpStream::from)
                            .and_then(|s| {
                                s.set_nonblocking(true).ok()?;
                                tokio::net::TcpStream::from_std(s).ok()
                            })
                    };
                    match tokio::time::timeout(
                        Duration::from_secs(5),
                        tokio_rustls::TlsAcceptor::from(config).accept(stream),
                    )
                    .await
                    {
                        Ok(Ok(stream)) => {
                            drop(linger);
                            Some(Ok(Box::new(stream) as Box<dyn crate::data::channel::Conn>))
                        }
                        // Drop failed or timed-out TLS handshakes (including
                        // rejected mTLS client certs) without forwarding io::Error
                        // to tonic's accept loop, which sleeps 1 s on unknown errors.
                        Ok(Err(_)) => {
                            if let Some(mut linger) = linger {
                                use tokio::io::{AsyncReadExt, AsyncWriteExt};
                                let _ = linger.shutdown().await;
                                let _ = tokio::time::timeout(
                                    Duration::from_millis(100),
                                    async {
                                        let mut buf = [0u8; 512];
                                        let mut drained = 0usize;
                                        while drained < 4096 {
                                            match linger.read(&mut buf).await {
                                                Ok(0) | Err(_) => break,
                                                Ok(n) => drained += n,
                                            }
                                        }
                                    },
                                )
                                .await;
                            }
                            None
                        }
                        Err(_) => None,
                    }
                }
                None => Some(Ok(Box::new(stream) as Box<dyn crate::data::channel::Conn>)),
            };
            if let Some(conn) = conn {
                let _ = accepted.send(conn).await;
            }
        });
        while handshakes.try_join_next().is_some() {}
    }
    if !accepted.is_closed() {
        while handshakes.join_next().await.is_some() {}
    }
    Ok(())
}

/// One TLS identity (and optional mTLS client CA) for the session listener and data channel,
/// validated before startup.
fn server_tls(config: &crate::config::Config) -> Result<Option<Arc<rustls::ServerConfig>>> {
    let (Some(cert), Some(key)) = (&config.tls_cert, &config.tls_key) else {
        return Ok(None);
    };
    let client_ca = config.tls_client_ca.as_deref().map(fs::read).transpose()?;
    Ok(Some(crate::data::channel::server_config(
        &fs::read(cert)?,
        &fs::read(key)?,
        client_ca.as_deref(),
    )?))
}

/// Network gRPC bearer authentication token digest, loaded and validated before startup.
fn server_auth_token(config: &crate::config::Config) -> Result<Option<[u8; 32]>> {
    let Some(path) = &config.auth_token_file else {
        return Ok(None);
    };
    let token =
        flare_selene::pool::read_auth_token(path).map_err(|error| invalid(error.to_string()))?;
    Ok(Some(token.digest()))
}

/// The data transports Hello offers. Only a manager that listens for other hosts offers any.
fn pool_transports(config: &crate::config::Config) -> Vec<crate::proto::v2::DataTransport> {
    use crate::proto::v2::DataTransport;
    if config.listen.is_none() {
        return Vec::new();
    }
    let mut transports = vec![DataTransport::Tcp];
    if config.rdma_enabled() {
        transports.push(DataTransport::Rdma);
    }
    transports
}

/// Resolves the directory containing `socket`, normalizing bare relative
/// filenames (whose `Path::parent` is `""`) to `"."`.
fn socket_directory(socket: &Path) -> Option<&Path> {
    socket.parent().map(|directory| {
        if directory.as_os_str().is_empty() {
            Path::new(".")
        } else {
            directory
        }
    })
}

/// Creates the socket's directory when it is missing. A directory that already
/// exists keeps its mode and ownership: the manager only sets the mode of a
/// directory it created, so pointing `--socket` into a host directory such as
/// `/tmp`, `/run`, or `"."` cannot change that directory's mode.
fn prepare_socket_directory(directory: &Path) -> Result<()> {
    let directory = if directory.as_os_str().is_empty() {
        Path::new(".")
    } else {
        directory
    };
    if !directory.exists() {
        fs::create_dir_all(directory)?;
        fs::set_permissions(directory, fs::Permissions::from_mode(0o770))?;
    }
    Ok(())
}

/// Bind the metrics listener before any thread exists, so a taken port fails startup while
/// the manager still owns nothing.
fn bind_metrics(address: Option<&str>) -> Result<Option<TcpListener>> {
    let Some(address) = address else {
        return Ok(None);
    };
    let listener = TcpListener::bind(address)?;
    listener.set_nonblocking(true)?;
    Ok(Some(listener))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AcceptDisposition {
    WouldBlock,
    RetryImmediate,
    RetryBackoff,
    Fatal,
}

fn classify_metrics_accept_error(error: &io::Error) -> AcceptDisposition {
    if error.kind() == io::ErrorKind::WouldBlock {
        return AcceptDisposition::WouldBlock;
    }
    if matches!(
        error.kind(),
        io::ErrorKind::Interrupted
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
    ) {
        return AcceptDisposition::RetryImmediate;
    }
    if error.kind() == io::ErrorKind::OutOfMemory {
        return AcceptDisposition::RetryBackoff;
    }
    #[cfg(unix)]
    if matches!(
        error.raw_os_error(),
        Some(
            libc::EMFILE
                | libc::ENFILE
                | libc::ENOBUFS
                | libc::ENOMEM
                | libc::EPROTO
                | libc::ENETDOWN
                | libc::EHOSTUNREACH
                | libc::ENETUNREACH
                | libc::EHOSTDOWN
                | libc::ENOPROTOOPT
                | libc::EOPNOTSUPP
        )
    ) {
        return AcceptDisposition::RetryBackoff;
    }
    #[cfg(target_os = "linux")]
    if matches!(error.raw_os_error(), Some(libc::ENONET)) {
        return AcceptDisposition::RetryBackoff;
    }
    AcceptDisposition::Fatal
}

fn serve_metrics_loop<F>(
    mut accept: F,
    commands: tokio::sync::mpsc::Sender<StoreCommand>,
    pool_metrics: &Mutex<String>,
    stop: &AtomicBool,
    backoff: Duration,
) where
    F: FnMut() -> io::Result<std::net::TcpStream>,
{
    let mut store_text = String::new();
    while !stop.load(Ordering::Acquire) {
        match accept() {
            Ok(mut stream) => {
                let _ = stream.set_read_timeout(Some(Duration::from_millis(100)));
                let _ = stream.set_write_timeout(Some(Duration::from_millis(100)));
                let mut request = [0; 1024];
                let count = stream.read(&mut request).unwrap_or(0);
                let (status, body) = if request[..count].starts_with(b"GET /metrics ") {
                    ("200 OK", {
                        // The owner builds the store's text at scrape time; if it does
                        // not answer within 1 s, the last text is served again.
                        let (reply, text) = std::sync::mpsc::channel();
                        if let Some(fresh) = commands
                            .try_send(StoreCommand::Metrics { reply })
                            .ok()
                            .and_then(|()| text.recv_timeout(Duration::from_secs(1)).ok())
                        {
                            store_text = fresh;
                        }
                        let mut body = store_text.clone();
                        body.push_str(&pool_metrics.lock().unwrap());
                        body
                    })
                } else {
                    ("404 Not Found", String::new())
                };
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: text/plain; version=0.0.4\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
            }
            Err(error) => match classify_metrics_accept_error(&error) {
                AcceptDisposition::WouldBlock => thread::sleep(Duration::from_millis(5)),
                AcceptDisposition::RetryImmediate => {}
                AcceptDisposition::RetryBackoff => {
                    eprintln!("selene: warning: the metrics listener could not accept: {error}");
                    if !backoff.is_zero() {
                        thread::sleep(backoff);
                    }
                }
                AcceptDisposition::Fatal => {
                    eprintln!(
                        "selene: warning: the metrics listener stopped after accept error: {error}"
                    );
                    break;
                }
            },
        }
    }
}

fn serve_metrics(
    listener: TcpListener,
    commands: tokio::sync::mpsc::Sender<StoreCommand>,
    pool: Arc<crate::pool::Shared>,
    stop: Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    thread::spawn(move || {
        serve_metrics_loop(
            || listener.accept().map(|(stream, _)| stream),
            commands,
            &pool.metrics,
            &stop,
            Duration::from_millis(50),
        );
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deployment_grace_exceeds_the_shutdown_budget() {
        assert!(Duration::from_secs(300) > SHUTDOWN_BUDGET);
        assert!(
            include_str!("../deploy/selene.service")
                .lines()
                .any(|l| l == "TimeoutStopSec=300s")
        );
        for compose in [
            include_str!("../deploy/compose.yaml"),
            include_str!("../deploy/compose-network.yaml"),
        ] {
            assert!(compose.lines().any(|l| l.trim() == "stop_grace_period: 5m"));
        }
    }

    #[tokio::test]
    async fn network_accept_drops_nodelay_errors_and_backs_off_without_forwarding_to_tonic() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        for kind in [
            io::ErrorKind::Interrupted,
            io::ErrorKind::ConnectionAborted,
            io::ErrorKind::ConnectionReset,
            io::ErrorKind::WouldBlock,
        ] {
            assert_eq!(
                classify_network_accept_error(&io::Error::new(kind, "transient")),
                NetworkAcceptAction::Retry,
                "{kind:?} must retry immediately"
            );
        }
        for raw in [libc::EMFILE, libc::ENFILE, libc::ENOMEM, libc::ENOBUFS] {
            assert_eq!(
                classify_network_accept_error(&io::Error::from_raw_os_error(raw)),
                NetworkAcceptAction::Backoff,
                "errno {raw} must back off instead of busy-spinning"
            );
        }
        assert_eq!(
            classify_network_accept_error(&io::Error::new(io::ErrorKind::OutOfMemory, "oom")),
            NetworkAcceptAction::Backoff
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let (bad_client, bad_server) = tokio::join!(
            tokio::net::TcpStream::connect(addr),
            listener.accept(),
        );
        let mut bad_client = bad_client.unwrap();
        let (bad_server, _) = bad_server.unwrap();

        let (good_client, good_server) = tokio::join!(
            tokio::net::TcpStream::connect(addr),
            listener.accept(),
        );
        let mut good_client = good_client.unwrap();
        let (good_server, _) = good_server.unwrap();

        let (accepted, mut incoming) =
            mpsc::channel::<io::Result<Box<dyn crate::data::channel::Conn>>>(64);
        let items = vec![
            Err(io::Error::new(
                io::ErrorKind::ConnectionReset,
                "peer reset during accept",
            )),
            Err(io::Error::from_raw_os_error(libc::EMFILE)),
            Ok(bad_server),
            Ok(good_server),
        ];
        let mut configured = 0usize;
        let backoff = Duration::from_millis(20);
        let started = Instant::now();
        accept_network_streams(
            tokio_stream::iter(items),
            accepted,
            None,
            backoff,
            |stream| {
                configured += 1;
                if configured == 1 {
                    return Err(io::Error::from_raw_os_error(libc::ENOTCONN));
                }
                stream.set_nodelay(true)
            },
        )
        .await
        .unwrap();
        let elapsed = started.elapsed();

        assert!(
            elapsed >= Duration::from_millis(15),
            "EMFILE accept error must back off rather than busy-spinning (elapsed={elapsed:?})"
        );
        assert!(
            elapsed < Duration::from_millis(500),
            "accept errors must not stall behind tonic's 1 s error sleep (elapsed={elapsed:?})"
        );
        assert_eq!(configured, 2);

        // The socket whose set_nodelay failed must have been dropped without reaching tonic.
        let mut bad_buf = [0u8; 8];
        let n = bad_client.read(&mut bad_buf).await.unwrap();
        assert_eq!(n, 0, "dropped socket must close cleanly");

        // Only the healthy connection must arrive on tonic's incoming channel — zero Err items.
        let mut delivered = incoming
            .recv()
            .await
            .expect("healthy connection delivered")
            .expect("no accept/set_nodelay error forwarded to tonic");
        assert!(
            incoming.recv().await.is_none(),
            "no unexpected error or extra connection forwarded to tonic"
        );
        good_client.write_all(b"ping").await.unwrap();
        let mut buf = [0u8; 4];
        delivered.read_exact(&mut buf).await.unwrap();
        assert_eq!(&buf, b"ping");

        // Closing the receiver must stop the accept loop promptly without sleeping on EMFILE.
        let (closed_tx, closed_rx) =
            mpsc::channel::<io::Result<Box<dyn crate::data::channel::Conn>>>(1);
        drop(closed_rx);
        let closed_start = Instant::now();
        accept_network_streams(
            tokio_stream::iter(vec![Err(io::Error::from_raw_os_error(libc::EMFILE))]),
            closed_tx,
            None,
            Duration::from_secs(5),
            |stream| stream.set_nodelay(true),
        )
        .await
        .unwrap();
        assert!(
            closed_start.elapsed() < Duration::from_millis(200),
            "closed receiver must exit immediately without waiting for backoff"
        );
    }

    #[tokio::test]
    async fn unix_connect_info_watches_visible_pid_when_supported() {
        let path =
            std::env::temp_dir().join(format!("selene-peer-pidfd-{}.sock", std::process::id()));
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        let client = UnixStream::connect(&path).await.unwrap();
        let (stream, _) = listener.accept().await.unwrap();
        fs::remove_file(path).unwrap();
        let pidfd_supported = match peer_pidfd(&stream) {
            Err(error) if error.raw_os_error() == Some(libc::ENOPROTOOPT) => {
                eprintln!("SO_PEERPIDFD unavailable; checking the visible-pid fallback");
                false
            }
            result => {
                let pidfd = result.unwrap();
                assert_ne!(
                    unsafe { libc::fcntl(pidfd.as_raw_fd(), libc::F_GETFD) } & libc::FD_CLOEXEC,
                    0
                );
                true
            }
        };
        let mut warning_logged = false;
        let connection = UnixConnection::new(stream, &mut warning_logged);
        let info = connection.connect_info();
        assert_eq!(
            info.uds.peer_cred.unwrap().pid(),
            Some(std::process::id() as i32)
        );
        assert!(info.uds.peer_addr.is_some());
        assert_eq!(info.pidfd.is_some(), pidfd_supported);
        assert!(!warning_logged);
        drop(client);
    }

    #[test]
    fn cleanup_shuts_down_a_stalled_owner_with_a_full_queue() {
        use std::sync::atomic::AtomicBool as Flag;
        use std::sync::mpsc as std_mpsc;

        let base = std::env::temp_dir().join(format!("selene-cleanup-{}", std::process::id()));
        let mut config = crate::store::Config::new(
            base.join("records"),
            base.join("run/m.sock"),
            64 * 1024,
            64 << 20,
        );
        config.name = format!("selene-cleanup-{}", std::process::id());
        config.staging = 8 << 20;
        let shm = config.shm_directory().unwrap();
        let store = crate::store::Store::open(config.clone()).unwrap();
        fs::create_dir_all(config.socket.parent().unwrap()).unwrap();
        let listener = std::os::unix::net::UnixListener::bind(&config.socket).unwrap();
        let socket = config.socket.clone();
        let worker_socket = socket.clone();
        let root = config.root.clone().unwrap();
        let (commands, mut receiver) = mpsc::channel::<StoreCommand>(1);
        let (gate_tx, gate_rx) = std_mpsc::channel::<()>();
        let (gated_tx, gated_rx) = std_mpsc::channel::<()>();
        let (removed_tx, removed_rx) = std_mpsc::channel::<bool>();
        let mut cleanup = Cleanup {
            deadline: None,
            stop: Arc::new(Flag::new(false)),
            commands: commands.clone(),
            owner: None,
            tick: None,
            metrics: None,
            socket: socket.clone(),
        };
        let before_signal = Instant::now();
        let signal_deadline = cleanup.begin_shutdown();
        assert!(signal_deadline >= before_signal + Duration::from_secs(270));
        assert!(signal_deadline <= Instant::now() + Duration::from_secs(270));
        cleanup.owner = Some(thread::spawn(move || {
            let mut store = Some(store);
            let mut gated = false;
            while let Some(command) = receiver.blocking_recv() {
                if let StoreCommand::Shutdown { deadline } = command {
                    assert_eq!(deadline, signal_deadline);
                    let _ = removed_tx.send(!worker_socket.exists());
                    break;
                }
                if !gated {
                    // Hold the queue full until the test releases this thread.
                    gated = true;
                    let _ = gated_tx.send(());
                    let _ = gate_rx.recv_timeout(Duration::from_secs(10));
                }
            }
            drop(store.take());
            Vec::new()
        }));
        // The owner holds the first command, so the second one fills the queue and keeps it
        // full for longer than a bounded retry would wait.
        commands.try_send(StoreCommand::Tick).unwrap();
        gated_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("the owner took the first command");
        commands.try_send(StoreCommand::Tick).unwrap();
        drop(commands);
        let finished = Arc::new(Flag::new(false));
        let flag = finished.clone();
        let worker = thread::spawn(move || {
            drop(cleanup);
            flag.store(true, Ordering::Release);
        });
        thread::sleep(Duration::from_millis(150));
        gate_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        while !finished.load(Ordering::Acquire) {
            assert!(
                std::time::Instant::now() < deadline,
                "cleanup did not finish: the owner never saw Shutdown"
            );
            thread::sleep(Duration::from_millis(10));
        }
        worker.join().unwrap();
        assert_eq!(
            removed_rx.recv_timeout(Duration::from_secs(5)),
            Ok(true),
            "the socket is removed before the store drops"
        );
        assert!(!socket.exists());
        assert!(
            crate::disk::RootLock::acquire(&root).is_ok(),
            "the owner released the root lock"
        );
        drop(listener);
        let _ = std::fs::remove_dir_all(base);
        let _ = std::fs::remove_dir_all(shm);
    }

    #[test]
    fn observer_emits_warnings_outside_phases_and_fails_on_pool_lock_contention() {
        #[derive(Debug, Clone, PartialEq, Eq)]
        enum Event {
            Begin(String),
            Finish(String),
            Fail(String),
            Warn { active: Option<String>, message: String },
            Ready,
        }

        struct RecordingObserver {
            active: Option<String>,
            events: Arc<Mutex<Vec<Event>>>,
            ready_tx: Option<std::sync::mpsc::Sender<()>>,
        }

        impl StartupObserver for RecordingObserver {
            fn begin_phase(&mut self, label: &str, _: Option<u64>) {
                assert!(
                    self.active.is_none(),
                    "phase {label:?} began while {:?} was still active",
                    self.active
                );
                self.active = Some(label.to_owned());
                self.events.lock().unwrap().push(Event::Begin(label.to_owned()));
            }

            fn update_phase(&mut self, _: &str, _: Option<(u64, u64)>) {
                assert!(self.active.is_some(), "update_phase called without active phase");
            }

            fn finish_phase(&mut self, _: &str) {
                let label = self
                    .active
                    .take()
                    .expect("finish_phase called without active phase");
                self.events.lock().unwrap().push(Event::Finish(label));
            }

            fn fail_phase(&mut self, _: &str) {
                let label = self
                    .active
                    .take()
                    .expect("fail_phase called without active phase");
                self.events.lock().unwrap().push(Event::Fail(label));
            }

            fn warn(&mut self, message: &str) {
                self.events.lock().unwrap().push(Event::Warn {
                    active: self.active.clone(),
                    message: message.to_owned(),
                });
            }

            fn ready(&mut self) {
                assert!(self.active.is_none(), "ready called while phase active");
                self.events.lock().unwrap().push(Event::Ready);
                if let Some(tx) = self.ready_tx.take() {
                    let _ = tx.send(());
                }
            }
        }

        let id = std::process::id();
        let name = format!("selene-obs-{id}");
        let base = std::env::temp_dir().join(&name);
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(base.join("run")).unwrap();
        let socket1 = base.join("run/one.sock");
        let socket2 = base.join("run/two.sock");
        let mut config1 = Config::dram_only(socket1.clone(), 64 * 1024);
        config1.name = name.clone();
        config1.staging = 8 << 20;
        let shm = config1.shm_directory().unwrap();
        let name_lock = Path::new(crate::local::SHM_ROOT).join(format!("{name}.lock"));

        // First instance starts cleanly and reaches `ready`.
        let events1 = Arc::new(Mutex::new(Vec::new()));
        let (ready1_tx, ready1_rx) = std::sync::mpsc::channel();
        let stop1 = Arc::new(AtomicBool::new(false));
        let stop1_worker = stop1.clone();
        let obs1 = RecordingObserver {
            active: None,
            events: events1.clone(),
            ready_tx: Some(ready1_tx),
        };
        let cfg1 = config1.clone();
        let server1 = thread::spawn(move || serve_with_observer(cfg1, stop1_worker, obs1));
        ready1_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("first manager reached ready");

        // Second instance with the same pool name fails inside `Acquire pool lock`.
        let mut config2 = Config::dram_only(socket2, 64 * 1024);
        config2.name = name.clone();
        config2.staging = 8 << 20;
        let events2 = Arc::new(Mutex::new(Vec::new()));
        let obs2 = RecordingObserver {
            active: None,
            events: events2.clone(),
            ready_tx: None,
        };
        let err = serve_with_observer(config2, Arc::new(AtomicBool::new(false)), obs2)
            .expect_err("duplicate pool name must fail");
        assert!(err.to_string().contains("already in use"), "{err}");
        let ev2 = events2.lock().unwrap().clone();
        assert!(
            ev2.contains(&Event::Fail("Acquire pool lock".to_owned())),
            "expected Acquire pool lock failure in {ev2:?}"
        );
        assert!(!ev2.contains(&Event::Ready), "must not report ready on failure");

        // Stop first instance cleanly.
        stop1.store(true, Ordering::Release);
        server1.join().unwrap().unwrap();
        let ev1 = events1.lock().unwrap().clone();
        let start_finish = ev1
            .iter()
            .position(|e| e == &Event::Finish("Start cache server".to_owned()))
            .expect("Start cache server finished");
        let ready_pos = ev1
            .iter()
            .position(|e| e == &Event::Ready)
            .expect("Ready emitted");
        assert!(start_finish < ready_pos, "ready must follow Start cache server finish: {ev1:?}");

        // Restart on the same instance with stale debris to verify region reuse and reclaim
        // notices are emitted strictly outside active phases.
        fs::write(shm.join("generation.tmp"), b"debris").unwrap();
        let events3 = Arc::new(Mutex::new(Vec::new()));
        let (ready3_tx, ready3_rx) = std::sync::mpsc::channel();
        let stop3 = Arc::new(AtomicBool::new(false));
        let stop3_worker = stop3.clone();
        let obs3 = RecordingObserver {
            active: None,
            events: events3.clone(),
            ready_tx: Some(ready3_tx),
        };
        let server3 = thread::spawn(move || serve_with_observer(config1, stop3_worker, obs3));
        ready3_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("restarted manager reached ready");
        stop3.store(true, Ordering::Release);
        server3.join().unwrap().unwrap();

        let ev3 = events3.lock().unwrap().clone();
        let shm_finish = ev3
            .iter()
            .position(|e| e == &Event::Finish("Open shared memory".to_owned()))
            .expect("Open shared memory finished");
        let mut saw_reclaim = false;
        let mut saw_reuse = false;
        for (idx, event) in ev3.iter().enumerate() {
            if let Event::Warn { active, message } = event {
                assert!(
                    active.is_none(),
                    "warning emitted inside active phase {active:?}: {message}"
                );
                if message.contains("reclaimed stale instance") {
                    assert!(idx > shm_finish, "reclaim warning before Open shared memory finish");
                    saw_reclaim = true;
                }
                if message.contains("reused its shared regions") {
                    assert!(idx > shm_finish, "reuse warning before Open shared memory finish");
                    saw_reuse = true;
                }
            }
        }
        assert!(saw_reclaim, "expected stale reclaim notice in {ev3:?}");
        assert!(saw_reuse, "expected region reuse notice in {ev3:?}");

        let _ = fs::remove_dir_all(base);
        let _ = fs::remove_dir_all(shm);
        let _ = fs::remove_file(name_lock);
    }

    #[test]
    fn metrics_accept_error_classification_and_transient_recovery() {
        assert_eq!(
            classify_metrics_accept_error(&io::Error::from(io::ErrorKind::WouldBlock)),
            AcceptDisposition::WouldBlock
        );
        for kind in [
            io::ErrorKind::Interrupted,
            io::ErrorKind::ConnectionAborted,
            io::ErrorKind::ConnectionReset,
        ] {
            assert_eq!(
                classify_metrics_accept_error(&io::Error::from(kind)),
                AcceptDisposition::RetryImmediate
            );
        }
        assert_eq!(
            classify_metrics_accept_error(&io::Error::from(io::ErrorKind::OutOfMemory)),
            AcceptDisposition::RetryBackoff
        );
        #[cfg(unix)]
        for errno in [libc::EMFILE, libc::ENFILE, libc::ENOBUFS, libc::ENOMEM, libc::EPROTO] {
            assert_eq!(
                classify_metrics_accept_error(&io::Error::from_raw_os_error(errno)),
                AcceptDisposition::RetryBackoff
            );
        }
        assert_eq!(
            classify_metrics_accept_error(&io::Error::from(io::ErrorKind::InvalidInput)),
            AcceptDisposition::Fatal
        );

        // Verify the serving loop survives injected transient accept errors and serves
        // a subsequent /metrics scrape cleanly.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();

        let (commands, _rx) = tokio::sync::mpsc::channel(4);
        let pool_metrics = Arc::new(Mutex::new("selene_pool_test 1\n".to_owned()));
        let stop = Arc::new(AtomicBool::new(false));
        let stop_worker = stop.clone();
        let pool_metrics_worker = pool_metrics.clone();

        let mut injected = std::collections::VecDeque::from([
            io::Error::from(io::ErrorKind::Interrupted),
            io::Error::from(io::ErrorKind::ConnectionAborted),
            io::Error::from(io::ErrorKind::ConnectionReset),
            #[cfg(unix)]
            io::Error::from_raw_os_error(libc::EMFILE),
        ]);
        let worker = thread::spawn(move || {
            serve_metrics_loop(
                || {
                    if let Some(error) = injected.pop_front() {
                        return Err(error);
                    }
                    listener.accept().map(|(stream, _)| stream)
                },
                commands,
                &pool_metrics_worker,
                &stop_worker,
                Duration::from_millis(1),
            );
        });

        let mut client = std::net::TcpStream::connect(addr).unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        client
            .write_all(b"GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut response = String::new();
        client.read_to_string(&mut response).unwrap();
        stop.store(true, Ordering::Release);
        worker.join().unwrap();

        assert!(response.starts_with("HTTP/1.1 200 OK\r\n"), "{response}");
        assert!(response.contains("selene_pool_test 1\n"), "{response}");

        // Verify a non-transient accept error still stops the loop cleanly.
        let (fatal_cmds, _fatal_rx) = tokio::sync::mpsc::channel(1);
        let fatal_metrics = Mutex::new(String::new());
        let fatal_stop = AtomicBool::new(false);
        let mut calls = 0usize;
        serve_metrics_loop(
            || {
                calls += 1;
                Err(io::Error::from(io::ErrorKind::InvalidInput))
            },
            fatal_cmds,
            &fatal_metrics,
            &fatal_stop,
            Duration::from_millis(1),
        );
        assert_eq!(calls, 1);
    }

    #[test]
    fn socket_directory_normalizes_bare_relative_socket_paths() {
        assert_eq!(
            socket_directory(Path::new("selene.sock")),
            Some(Path::new("."))
        );
        assert_eq!(
            socket_directory(Path::new("./selene.sock")),
            Some(Path::new("."))
        );
        assert_eq!(
            socket_directory(Path::new("run/selene.sock")),
            Some(Path::new("run"))
        );
        assert_eq!(
            socket_directory(Path::new("/tmp/selene.sock")),
            Some(Path::new("/tmp"))
        );
        assert_eq!(socket_directory(Path::new("/")), None);
        assert_eq!(socket_directory(Path::new("")), None);
    }

    #[test]
    fn prepare_socket_directory_handles_bare_relative_and_preserves_existing_mode() {
        let cwd_mode_before = fs::metadata(".").unwrap().permissions().mode() & 0o777;
        prepare_socket_directory(Path::new("")).unwrap();
        prepare_socket_directory(socket_directory(Path::new("selene.sock")).unwrap()).unwrap();
        assert_eq!(
            fs::metadata(".").unwrap().permissions().mode() & 0o777,
            cwd_mode_before
        );

        let base = std::env::temp_dir().join(format!("selene-sockdir-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let existing = base.join("existing");
        fs::create_dir_all(&existing).unwrap();
        fs::set_permissions(&existing, fs::Permissions::from_mode(0o755)).unwrap();
        prepare_socket_directory(&existing).unwrap();
        assert_eq!(
            fs::metadata(&existing).unwrap().permissions().mode() & 0o777,
            0o755
        );

        let missing = base.join("nested/new");
        prepare_socket_directory(&missing).unwrap();
        assert!(missing.is_dir());
        assert_eq!(
            fs::metadata(&missing).unwrap().permissions().mode() & 0o777,
            0o770
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn manager_starts_and_cleans_up_bare_relative_socket_path() {
        struct RemoveFileOnDrop(PathBuf);
        impl Drop for RemoveFileOnDrop {
            fn drop(&mut self) {
                let _ = fs::remove_file(&self.0);
            }
        }

        let bare_socket = PathBuf::from(format!(".selene-bare-{}.sock", std::process::id()));
        assert_eq!(bare_socket.parent(), Some(Path::new("")));
        let _guard = RemoveFileOnDrop(bare_socket.clone());
        let cwd_mode_before = fs::metadata(".").unwrap().permissions().mode() & 0o777;

        let base = std::env::temp_dir().join(format!("selene-bare-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let mut config = crate::store::Config::new(
            base.join("records"),
            bare_socket.clone(),
            64 * 1024,
            64 << 20,
        );
        config.name = format!("selene-bare-{}", std::process::id());
        config.staging = 8 << 20;

        let mut manager = crate::testing::Manager::open_config(config);
        manager
            .try_start()
            .expect("manager must bind bare relative socket path in current directory");
        assert!(bare_socket.exists());
        assert!(
            std::os::unix::net::UnixStream::connect(&bare_socket).is_ok(),
            "client must connect to bound bare relative socket"
        );
        assert_eq!(
            fs::metadata(".").unwrap().permissions().mode() & 0o777,
            cwd_mode_before
        );
        manager.stop();
        assert!(
            !bare_socket.exists(),
            "manager shutdown must remove bare relative socket file"
        );
    }
}
