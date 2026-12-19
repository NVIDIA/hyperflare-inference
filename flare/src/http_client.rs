/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Striped HTTP/2 and HTTP/1.1 client for Hub metadata and core content transfers.
//!
//! TLS connections negotiate `h2` first via ALPN and fall back to `http/1.1` when
//! the peer does not offer HTTP/2. Redirects are never followed automatically so
//! the caller controls hop bounds and same-origin credential isolation.

use std::{
    io,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use bytes::Bytes;
use flare_helios::server::http_connector::HttpsConnector;
use http::{HeaderMap, Request, Uri, Version};
use http_body_util::{BodyExt, Empty};
use hyper::body::Incoming;
use hyper_util::{
    client::legacy::Client,
    rt::{TokioExecutor, TokioTimer},
};

/// Maximum poll interval while waiting for the next body frame so cancellation
/// aborts stalled streams promptly without weakening the total body deadline.
const READ_POLL_QUANTUM: Duration = Duration::from_millis(200);

/// Transport error returned by `HttpClient`. Never embeds raw request URLs so
/// presigned query parameters or credentials cannot leak into logs or messages.
#[derive(Debug)]
pub enum HttpError {
    InvalidUri,
    InvalidHeader(String),
    Timeout(String),
    Transport(String),
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidUri => write!(f, "invalid request URL"),
            Self::InvalidHeader(msg) => write!(f, "invalid request header: {msg}"),
            Self::Timeout(msg) => write!(f, "{msg}"),
            Self::Transport(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for HttpError {}

impl HttpError {
    pub fn is_retryable(&self) -> bool {
        matches!(self, Self::Timeout(_) | Self::Transport(_))
    }
}

fn shared_runtime() -> &'static Arc<tokio::runtime::Runtime> {
    static RUNTIME: OnceLock<Arc<tokio::runtime::Runtime>> = OnceLock::new();
    RUNTIME.get_or_init(|| {
        Arc::new(
            tokio::runtime::Builder::new_multi_thread()
                .worker_threads(8)
                .enable_io()
                .enable_time()
                .thread_name("flare-http")
                .build()
                .expect("HTTP client runtime initialization failed"),
        )
    })
}

type HyperClient = Client<HttpsConnector, Empty<Bytes>>;

/// Striped HTTP/2 + HTTP/1.1 client safe to share across blocking worker threads.
///
/// Striping across `N` independent `hyper` pools lets concurrent range transfers
/// multiplex HTTP/2 streams across multiple TLS connections (and distinct CDN
/// edge IPs) instead of bottlenecking every stream onto one TCP flow.
pub struct HttpClient {
    runtime: Arc<tokio::runtime::Runtime>,
    clients: Vec<HyperClient>,
    next_stripe: AtomicUsize,
    response_timeout: Duration,
    body_timeout: Duration,
}

impl HttpClient {
    pub fn new(
        stripes: usize,
        connect_timeout: Duration,
        response_timeout: Duration,
        body_timeout: Duration,
    ) -> Self {
        let runtime = Arc::clone(shared_runtime());
        let stripe_count = stripes.max(1);
        let mut clients = Vec::with_capacity(stripe_count);
        for _ in 0..stripe_count {
            let connector = HttpsConnector::new(connect_timeout, false);
            let mut builder = Client::builder(TokioExecutor::new());
            // Do not enable `http2_adaptive_window`: hyper overrides explicit
            // stream and connection window sizes back to 64 KiB when enabled.
            builder
                .timer(TokioTimer::new())
                .pool_timer(TokioTimer::new())
                .pool_idle_timeout(Duration::from_secs(60))
                .pool_max_idle_per_host(16)
                .http2_initial_stream_window_size(Some(8 << 20))
                .http2_initial_connection_window_size(Some(64 << 20))
                .http2_max_frame_size(Some(256 << 10))
                .http2_keep_alive_interval(Some(Duration::from_secs(20)))
                .http2_keep_alive_timeout(Duration::from_secs(20))
                .http2_keep_alive_while_idle(true);
            clients.push(builder.build(connector));
        }
        Self {
            runtime,
            clients,
            next_stripe: AtomicUsize::new(0),
            response_timeout,
            body_timeout,
        }
    }

    /// Issue one GET request without following redirects.
    pub fn get(
        &self,
        url: &str,
        headers: &[(&str, &str)],
    ) -> Result<HttpResponse, HttpError> {
        let uri: Uri = url.parse().map_err(|_| HttpError::InvalidUri)?;
        if !matches!(uri.scheme_str(), Some("http" | "https")) || uri.authority().is_none() {
            return Err(HttpError::InvalidUri);
        }
        let mut builder = Request::builder()
            .method(http::Method::GET)
            .uri(uri)
            .header(http::header::USER_AGENT, "flare");
        for &(name, value) in headers {
            builder = builder.header(name, value);
        }
        let request = builder
            .body(Empty::<Bytes>::new())
            .map_err(|error| HttpError::InvalidHeader(error.to_string()))?;

        let stripe = self.next_stripe.fetch_add(1, Ordering::Relaxed) % self.clients.len();
        let client = self.clients[stripe].clone();
        let response_timeout = self.response_timeout;

        let response = self
            .runtime
            .block_on(async move { tokio::time::timeout(response_timeout, client.request(request)).await })
            .map_err(|_| HttpError::Timeout("HTTP response headers timed out".to_owned()))?
            .map_err(classify_hyper_error)?;

        let status = response.status().as_u16();
        let version = response.version();
        let headers = response.headers().clone();
        let body = response.into_body();
        Ok(HttpResponse {
            status,
            version,
            headers,
            body,
            runtime: Arc::clone(&self.runtime),
            body_timeout: self.body_timeout,
        })
    }
}

fn classify_hyper_error(error: hyper_util::client::legacy::Error) -> HttpError {
    if error.is_connect() {
        return HttpError::Transport("connection failed".to_owned());
    }
    if let Some(hyper_err) = std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<hyper::Error>())
        && (hyper_err.is_closed()
            || hyper_err.is_incomplete_message()
            || hyper_err.is_canceled())
    {
        return HttpError::Transport("connection closed before response completed".to_owned());
    }
    let message = error.to_string();
    if message.to_ascii_lowercase().contains("timed out") {
        HttpError::Timeout("HTTP transport timed out".to_owned())
    } else {
        // Keep transport diagnostics free of any URL details.
        HttpError::Transport("HTTP transport error".to_owned())
    }
}

pub struct HttpResponse {
    status: u16,
    version: Version,
    headers: HeaderMap,
    body: Incoming,
    runtime: Arc<tokio::runtime::Runtime>,
    body_timeout: Duration,
}

impl HttpResponse {
    pub fn status(&self) -> u16 {
        self.status
    }

    pub fn version(&self) -> Version {
        self.version
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name)?.to_str().ok()
    }

    pub fn into_reader(self) -> HttpBodyReader {
        let deadline = tokio::time::Instant::now() + self.body_timeout;
        HttpBodyReader {
            body: self.body,
            pending: Bytes::new(),
            runtime: self.runtime,
            deadline,
            done: false,
        }
    }

    pub fn read_to_string_limit(self, limit: u64) -> Result<String, HttpError> {
        let mut reader = self.into_reader();
        let mut out = Vec::new();
        let mut scratch = [0u8; 16 << 10];
        loop {
            match reader.read_poll(&mut scratch, &|| false) {
                Ok(0) => break,
                Ok(n) => {
                    if out.len() as u64 + n as u64 > limit {
                        return Err(HttpError::Transport(format!(
                            "response body exceeded {limit} byte limit"
                        )));
                    }
                    out.extend_from_slice(&scratch[..n]);
                }
                Err(error) if error.kind() == io::ErrorKind::TimedOut => {
                    return Err(HttpError::Timeout(error.to_string()));
                }
                Err(error) => return Err(HttpError::Transport(error.to_string())),
            }
        }
        String::from_utf8(out).map_err(|_| HttpError::Transport("response body is not valid UTF-8".to_owned()))
    }
}

pub struct HttpBodyReader {
    body: Incoming,
    pending: Bytes,
    runtime: Arc<tokio::runtime::Runtime>,
    deadline: tokio::time::Instant,
    done: bool,
}

impl HttpBodyReader {
    /// Read the next bytes while checking `is_cancelled` periodically so stalled
    /// transfers abort quickly on cancellation or sibling error.
    pub fn read_poll(
        &mut self,
        buf: &mut [u8],
        is_cancelled: &impl Fn() -> bool,
    ) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        if !self.pending.is_empty() {
            let take = buf.len().min(self.pending.len());
            buf[..take].copy_from_slice(&self.pending[..take]);
            let _ = self.pending.split_to(take);
            return Ok(take);
        }
        if self.done {
            return Ok(0);
        }
        loop {
            if is_cancelled() {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "cancelled"));
            }
            let now = tokio::time::Instant::now();
            if now >= self.deadline {
                return Err(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "response body deadline exceeded",
                ));
            }
            let step_deadline = (now + READ_POLL_QUANTUM).min(self.deadline);
            let next = self
                .runtime
                .block_on(async { tokio::time::timeout_at(step_deadline, self.body.frame()).await });
            match next {
                Err(_) => {
                    if tokio::time::Instant::now() >= self.deadline {
                        return Err(io::Error::new(
                            io::ErrorKind::TimedOut,
                            "response body deadline exceeded",
                        ));
                    }
                    continue;
                }
                Ok(None) => {
                    self.done = true;
                    return Ok(0);
                }
                Ok(Some(Err(error))) => {
                    return Err(io::Error::other(error.to_string()));
                }
                Ok(Some(Ok(frame))) => {
                    let Ok(mut data) = frame.into_data() else {
                        continue;
                    };
                    if data.is_empty() {
                        continue;
                    }
                    let take = buf.len().min(data.len());
                    buf[..take].copy_from_slice(&data[..take]);
                    let _ = data.split_to(take);
                    self.pending = data;
                    return Ok(take);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;

    #[test]
    fn http_client_rejects_invalid_and_unsupported_urls_without_echoing_them() {
        let client = HttpClient::new(
            2,
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_secs(5),
        );
        let secret = "super-secret-query-token";
        for url in [
            format!("ftp://example.invalid/{secret}"),
            format!("https://user:{secret}@example.invalid/file with space"),
        ] {
            let err = client.get(&url, &[]).err().unwrap();
            assert!(!err.is_retryable());
            assert!(!err.to_string().contains(secret), "{err}");
        }
    }

    #[test]
    fn http_client_streams_body_and_aborts_promptly_when_cancelled() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut req_buf = [0u8; 1024];
            let _ = io::Read::read(&mut stream, &mut req_buf);
            let _ = stream.write_all(
                b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\nConnection: close\r\n\r\nhello",
            );
            std::thread::sleep(Duration::from_secs(5));
        });

        let client = HttpClient::new(
            2,
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_secs(30),
        );
        let response = client.get(&format!("http://{addr}/slow"), &[]).unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.version(), Version::HTTP_11);
        let mut reader = response.into_reader();
        let mut buf = [0u8; 16];
        let n = reader.read_poll(&mut buf, &|| false).unwrap();
        assert_eq!(&buf[..n], b"hello");

        let cancelled = std::sync::atomic::AtomicBool::new(false);
        let start = std::time::Instant::now();
        let cancel_at = start + Duration::from_millis(120);
        let err = reader
            .read_poll(&mut buf, &|| {
                if std::time::Instant::now() >= cancel_at {
                    cancelled.store(true, Ordering::Release);
                }
                cancelled.load(Ordering::Acquire)
            })
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::Interrupted);
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "cancellation must abort well before the 5s server stall"
        );
        drop(server);
    }
}
