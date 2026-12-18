/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OTLP trace configuration, validation, transport, and bounded background batching.

use super::proto::{self, ExportTraceServiceRequest};
use crate::Result;
use bytes::Bytes;
use http::{
    HeaderName, HeaderValue, Method, Request, StatusCode, Uri, header,
    uri::Scheme,
};
use http_body_util::{BodyExt, Full};
use hyper_util::{
    client::legacy::{
        Client,
        connect::{Connected, Connection, HttpConnector},
    },
    rt::{TokioExecutor, TokioIo, TokioTimer},
};
use prost::Message;
use rustls::{ClientConfig, RootCertStore};
use rustls_pki_types::ServerName;
use std::{
    fmt,
    future::Future,
    io,
    pin::Pin,
    str::FromStr,
    sync::{
        Arc,
        atomic::{AtomicU64, AtomicUsize, Ordering},
    },
    task::{Context, Poll},
    time::{Duration, Instant},
};
use tokio::{
    net::TcpStream,
    sync::{mpsc, oneshot},
};
use tokio_rustls::TlsConnector;
use tower_service::Service;

pub const DEFAULT_OTLP_SERVICE_NAME: &str = "flare";

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
const REQUEST_TIMEOUT: Duration = Duration::from_secs(10);
const QUEUE_CAPACITY: usize = 2048;
const MAX_BATCH_SPANS: usize = 64;
const MAX_BATCH_BYTES: usize = 2 * 1024 * 1024;
pub(crate) const MAX_QUEUE_BYTES: usize = 32 * 1024 * 1024;
const MAX_RESPONSE_BODY_BYTES: usize = 64 * 1024;
const BATCH_INTERVAL: Duration = Duration::from_millis(500);
const DROPPED_LOG_INTERVAL_NS: u64 = 30_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum OtlpProtocol {
    HttpProtobuf,
    Grpc,
}

impl fmt::Display for OtlpProtocol {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HttpProtobuf => formatter.write_str("http/protobuf"),
            Self::Grpc => formatter.write_str("grpc"),
        }
    }
}

impl FromStr for OtlpProtocol {
    type Err = String;

    fn from_str(text: &str) -> std::result::Result<Self, Self::Err> {
        let normalized = text.trim().to_ascii_lowercase();
        match normalized.as_str() {
            "http/protobuf" | "http" => Ok(Self::HttpProtobuf),
            "grpc" => Ok(Self::Grpc),
            _ => Err(format!(
                "OTLP protocol {:?} must be http/protobuf, http, or grpc",
                text.trim()
            )),
        }
    }
}

pub fn parse_otlp_protocol(text: &str) -> std::result::Result<OtlpProtocol, String> {
    text.parse()
}

pub fn validate_header_pair(key: &str, value: &str) -> std::result::Result<(), String> {
    if key.is_empty() {
        return Err("OTLP trace header key must not be empty".into());
    }
    for reserved in [
        "connection",
        "content-length",
        "content-type",
        "host",
        "keep-alive",
        "proxy-connection",
        "te",
        "transfer-encoding",
        "upgrade",
    ] {
        if key.eq_ignore_ascii_case(reserved) {
            return Err(format!(
                "OTLP trace header {key:?} is reserved for the export transport"
            ));
        }
    }
    HeaderName::from_bytes(key.as_bytes())
        .map_err(|_| format!("OTLP trace header name {key:?} is not valid"))?;
    if value.bytes().any(|byte| !(0x20..=0x7e).contains(&byte)) {
        return Err(
            "OTLP trace header value must contain printable ASCII characters without control bytes"
                .into(),
        );
    }
    HeaderValue::from_str(value).map_err(|_| "OTLP trace header value is not valid".to_owned())?;
    Ok(())
}

pub fn upsert_otlp_header(
    headers: &mut Vec<(String, String)>,
    key: &str,
    value: &str,
) -> std::result::Result<(), String> {
    let key = key.trim();
    validate_header_pair(key, value)?;
    let value = value.trim_matches(' ');
    if let Some(position) = headers
        .iter()
        .position(|(existing, _): &(String, String)| existing.eq_ignore_ascii_case(key))
    {
        headers[position] = (key.to_owned(), value.to_owned());
    } else {
        headers.push((key.to_owned(), value.to_owned()));
    }
    Ok(())
}

pub fn parse_otlp_header(text: &str) -> std::result::Result<(String, String), String> {
    let (key, value) = text
        .split_once('=')
        .ok_or_else(|| "OTLP trace header must be KEY=VALUE".to_owned())?;
    let key = key.trim();
    validate_header_pair(key, value)?;
    let value = value.trim_matches(' ');
    Ok((key.to_owned(), value.to_owned()))
}

pub fn load_otlp_headers_file(
    path: &std::path::Path,
) -> std::result::Result<Vec<(String, String)>, String> {
    let contents = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read OTLP trace headers file {}: {error}", path.display()))?;
    let mut headers = Vec::new();
    for (index, line) in contents.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let header = parse_otlp_header(line)
            .map_err(|error| format!("{}:{}: {error}", path.display(), index + 1))?;
        headers.push(header);
    }
    Ok(headers)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OtlpTraceConfig {
    pub endpoint: String,
    pub protocol: Option<OtlpProtocol>,
    pub service_name: String,
    pub headers: Vec<(String, String)>,
}

#[derive(Clone, Debug)]
pub struct ResolvedOtlpConfig {
    pub endpoint: String,
    pub uri: Uri,
    pub protocol: OtlpProtocol,
    pub service_name: String,
    pub headers: Vec<(String, String)>,
}

fn parse_port(authority: &str) -> std::result::Result<Option<u16>, String> {
    let port_tail = if authority.starts_with('[') {
        let Some(end) = authority.find(']') else {
            return Err("OTLP traces endpoint has an unterminated IPv6 host".into());
        };
        &authority[end + 1..]
    } else {
        match authority.rfind(':') {
            Some(index) => &authority[index..],
            None => "",
        }
    };
    if port_tail.is_empty() {
        return Ok(None);
    }
    let Some(port_text) = port_tail.strip_prefix(':') else {
        return Err("OTLP traces endpoint has an invalid port".into());
    };
    if port_text.is_empty() || !port_text.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err("OTLP traces endpoint has an invalid port".into());
    }
    let port = port_text
        .parse::<u16>()
        .map_err(|_| "OTLP traces endpoint port is outside 1 through 65535".to_owned())?;
    if port == 0 {
        return Err("OTLP traces endpoint port is outside 1 through 65535".into());
    }
    Ok(Some(port))
}

impl OtlpTraceConfig {
    pub fn validate(&self) -> Result<ResolvedOtlpConfig> {
        let endpoint = self.endpoint.trim();
        if endpoint.is_empty() {
            return Err("OTLP traces endpoint must not be empty".into());
        }
        if endpoint.chars().any(char::is_whitespace) {
            return Err("OTLP traces endpoint must not contain whitespace".into());
        }
        let uri: Uri = endpoint
            .parse()
            .map_err(|_| crate::Error::from("invalid OTLP traces endpoint URI"))?;
        let scheme = uri
            .scheme_str()
            .map(str::to_ascii_lowercase)
            .ok_or_else(|| crate::Error::from("OTLP traces endpoint must include a scheme"))?;
        let authority = uri
            .authority()
            .ok_or_else(|| crate::Error::from("OTLP traces endpoint must include an authority"))?;
        let authority_text = authority.as_str();
        if authority_text.contains('@') {
            return Err("OTLP traces endpoint must not include userinfo".into());
        }
        uri.host()
            .filter(|host| !host.is_empty())
            .ok_or_else(|| crate::Error::from("OTLP traces endpoint must include a host"))?;
        let port = parse_port(authority_text)?;
        let path = uri.path();
        let (wire_scheme, protocol) = match scheme.as_str() {
            "http" | "https" => {
                let protocol = self.protocol.unwrap_or_else(|| {
                    if port == Some(4317) && (path.is_empty() || path == "/") {
                        OtlpProtocol::Grpc
                    } else {
                        OtlpProtocol::HttpProtobuf
                    }
                });
                (scheme.clone(), protocol)
            }
            "grpc" => {
                if self.protocol == Some(OtlpProtocol::HttpProtobuf) {
                    return Err(
                        "OTLP traces endpoint with grpc:// scheme cannot use http/protobuf".into(),
                    );
                }
                ("http".to_owned(), OtlpProtocol::Grpc)
            }
            "grpcs" => {
                if self.protocol == Some(OtlpProtocol::HttpProtobuf) {
                    return Err(
                        "OTLP traces endpoint with grpcs:// scheme cannot use http/protobuf".into(),
                    );
                }
                ("https".to_owned(), OtlpProtocol::Grpc)
            }
            other => {
                return Err(format!(
                    "unsupported OTLP traces endpoint scheme {other:?}; expected http, https, grpc, or grpcs"
                )
                .into());
            }
        };
        let grpc_path = "/opentelemetry.proto.collector.trace.v1.TraceService/Export";
        let wire_path = match protocol {
            OtlpProtocol::HttpProtobuf => {
                if path.is_empty() || path == "/" {
                    "/v1/traces".to_owned()
                } else {
                    path.to_owned()
                }
            }
            OtlpProtocol::Grpc => {
                if !path.is_empty() && path != "/" && path != grpc_path {
                    return Err(format!(
                        "OTLP gRPC traces endpoint path {path:?} is not supported; use a base endpoint or {grpc_path}"
                    )
                    .into());
                }
                grpc_path.to_owned()
            }
        };
        let path_and_query = match uri.query() {
            Some(query) => format!("{wire_path}?{query}"),
            None => wire_path.clone(),
        };
        let scheme = Scheme::try_from(wire_scheme.as_str())
            .map_err(|_| crate::Error::from("invalid resolved OTLP trace scheme"))?;
        let wire_uri = Uri::builder()
            .scheme(scheme)
            .authority(authority_text)
            .path_and_query(path_and_query)
            .build()
            .map_err(|_| crate::Error::from("invalid resolved OTLP traces endpoint URI"))?;
        let service_name = self.service_name.trim();
        if service_name.is_empty() {
            return Err("OTLP trace service name must not be empty".into());
        }
        let mut headers = Vec::new();
        for (key, value) in &self.headers {
            upsert_otlp_header(&mut headers, key, value)
                .map_err(|error| crate::Error::from(format!("invalid OTLP trace header: {error}")))?;
        }
        Ok(ResolvedOtlpConfig {
            endpoint: wire_uri.to_string(),
            uri: wire_uri,
            protocol,
            service_name: service_name.to_owned(),
            headers,
        })
    }
}

type BoxError = Box<dyn std::error::Error + Send + Sync>;

fn tls_config(protocol: OtlpProtocol) -> Arc<ClientConfig> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let mut config =
        ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions()
            .expect("TLS default protocol versions")
            .with_root_certificates(roots)
            .with_no_client_auth();
    config.alpn_protocols = match protocol {
        OtlpProtocol::HttpProtobuf => vec![b"h2".to_vec(), b"http/1.1".to_vec()],
        OtlpProtocol::Grpc => vec![b"h2".to_vec()],
    };
    Arc::new(config)
}

#[derive(Clone)]
struct OtlpConnector {
    http: HttpConnector,
    tls: TlsConnector,
    handshake_timeout: Duration,
}

impl OtlpConnector {
    fn new(protocol: OtlpProtocol, connect_timeout: Duration) -> Self {
        let mut http = HttpConnector::new();
        http.enforce_http(false);
        http.set_connect_timeout(Some(connect_timeout));
        http.set_nodelay(true);
        http.set_keepalive(Some(Duration::from_secs(30)));
        Self {
            http,
            tls: TlsConnector::from(tls_config(protocol)),
            handshake_timeout: connect_timeout,
        }
    }
}

enum MaybeTlsStream {
    Plain(TokioIo<TcpStream>),
    Tls(TokioIo<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl hyper::rt::Read for MaybeTlsStream {
    fn poll_read(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: hyper::rt::ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_read(cx, buf),
            Self::Tls(stream) => Pin::new(stream).poll_read(cx, buf),
        }
    }
}

impl hyper::rt::Write for MaybeTlsStream {
    fn poll_write(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_write(cx, buf),
            Self::Tls(stream) => Pin::new(stream).poll_write(cx, buf),
        }
    }

    fn poll_flush(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_flush(cx),
            Self::Tls(stream) => Pin::new(stream).poll_flush(cx),
        }
    }

    fn poll_shutdown(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_shutdown(cx),
            Self::Tls(stream) => Pin::new(stream).poll_shutdown(cx),
        }
    }

    fn is_write_vectored(&self) -> bool {
        match self {
            Self::Plain(stream) => stream.is_write_vectored(),
            Self::Tls(stream) => stream.is_write_vectored(),
        }
    }

    fn poll_write_vectored(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[io::IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        match self.get_mut() {
            Self::Plain(stream) => Pin::new(stream).poll_write_vectored(cx, bufs),
            Self::Tls(stream) => Pin::new(stream).poll_write_vectored(cx, bufs),
        }
    }
}

impl Connection for MaybeTlsStream {
    fn connected(&self) -> Connected {
        match self {
            Self::Plain(stream) => stream.connected(),
            Self::Tls(stream) => {
                let (_, session) = stream.inner().get_ref();
                let mut connected = Connected::new();
                if session.alpn_protocol() == Some(b"h2") {
                    connected = connected.negotiated_h2();
                }
                connected
            }
        }
    }
}

impl Service<Uri> for OtlpConnector {
    type Response = MaybeTlsStream;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = std::result::Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        self.http.poll_ready(cx).map_err(Into::into)
    }

    fn call(&mut self, uri: Uri) -> Self::Future {
        let scheme = uri.scheme_str().unwrap_or("");
        let is_https = match scheme {
            "https" => true,
            "http" => false,
            other => {
                let message = format!("unsupported URL scheme: {other}");
                return Box::pin(async move { Err(io::Error::other(message).into()) });
            }
        };
        let host = uri
            .host()
            .map(|host| host.trim_start_matches('[').trim_end_matches(']').to_owned());
        let tcp_fut = self.http.call(uri);
        let tls = self.tls.clone();
        let handshake_timeout = self.handshake_timeout;
        Box::pin(async move {
            let tcp_io = tcp_fut.await.map_err(|error| -> BoxError { Box::new(error) })?;
            if !is_https {
                return Ok(MaybeTlsStream::Plain(tcp_io));
            }
            let host = host.ok_or_else(|| io::Error::other("HTTPS URL missing host"))?;
            let server_name = ServerName::try_from(host)
                .map_err(|_| io::Error::other("invalid TLS server name"))?;
            let tls_stream = tokio::time::timeout(
                handshake_timeout,
                tls.connect(server_name, tcp_io.into_inner()),
            )
            .await
            .map_err(|_| io::Error::new(io::ErrorKind::TimedOut, "TLS handshake timed out"))??;
            Ok(MaybeTlsStream::Tls(TokioIo::new(tls_stream)))
        })
    }
}

type OtlpClient = Client<OtlpConnector, Full<Bytes>>;

struct Exporter {
    uri: Uri,
    protocol: OtlpProtocol,
    headers: Vec<(HeaderName, HeaderValue)>,
    client: OtlpClient,
}

impl Exporter {
    fn new(config: &ResolvedOtlpConfig) -> Self {
        let connector = OtlpConnector::new(config.protocol, CONNECT_TIMEOUT);
        let mut builder = Client::builder(TokioExecutor::new());
        builder
            .timer(TokioTimer::new())
            .pool_timer(TokioTimer::new())
            .pool_idle_timeout(Duration::from_secs(30));
        if config.protocol == OtlpProtocol::Grpc {
            builder.http2_only(true);
        }
        let client: OtlpClient = builder.build(connector);
        let headers = config
            .headers
            .iter()
            .map(|(key, value)| {
                (
                    HeaderName::from_bytes(key.as_bytes()).expect("validated OTLP header name"),
                    HeaderValue::from_str(value).expect("validated OTLP header value"),
                )
            })
            .collect();
        Self {
            uri: config.uri.clone(),
            protocol: config.protocol,
            headers,
            client,
        }
    }

    async fn send(&self, payload: Vec<u8>) -> std::result::Result<(), String> {
        let body_bytes = match self.protocol {
            OtlpProtocol::HttpProtobuf => Bytes::from(payload),
            OtlpProtocol::Grpc => {
                let length = u32::try_from(payload.len())
                    .map_err(|_| "OTLP trace payload exceeds the gRPC frame length".to_owned())?;
                let mut framed = Vec::with_capacity(payload.len() + 5);
                framed.push(0);
                framed.extend_from_slice(&length.to_be_bytes());
                framed.extend_from_slice(&payload);
                Bytes::from(framed)
            }
        };
        let content_type = match self.protocol {
            OtlpProtocol::HttpProtobuf => "application/x-protobuf",
            OtlpProtocol::Grpc => "application/grpc",
        };
        let mut builder = Request::builder()
            .method(Method::POST)
            .uri(self.uri.clone())
            .header(header::CONTENT_TYPE, content_type);
        if self.protocol == OtlpProtocol::Grpc {
            builder = builder.header("te", "trailers");
        }
        for (name, value) in &self.headers {
            builder = builder.header(name.clone(), value.clone());
        }
        let request = builder
            .body(Full::new(body_bytes))
            .map_err(|_| "invalid OTLP trace request".to_owned())?;
        let client = self.client.clone();
        let outcome = tokio::time::timeout(REQUEST_TIMEOUT, async move {
            let response = client
                .request(request)
                .await
                .map_err(|_| "OTLP trace export transport failed".to_owned())?;
            let status = response.status();
            let header_grpc_status = response
                .headers()
                .get("grpc-status")
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned);
            let mut body = response.into_body();
            let mut body_bytes = 0usize;
            let mut trailer_grpc_status = None;
            while let Some(frame) = body.frame().await {
                let frame = frame
                    .map_err(|_| "OTLP trace export response body failed".to_owned())?;
                if let Some(data) = frame.data_ref() {
                    body_bytes = body_bytes.saturating_add(data.len());
                    if body_bytes > MAX_RESPONSE_BODY_BYTES {
                        return Err(format!(
                            "OTLP trace export response body exceeds {} bytes",
                            MAX_RESPONSE_BODY_BYTES
                        ));
                    }
                } else if let Some(trailers) = frame.trailers_ref() {
                    trailer_grpc_status = trailers
                        .get("grpc-status")
                        .and_then(|value| value.to_str().ok())
                        .map(str::to_owned);
                }
            }
            Ok::<_, String>((status, header_grpc_status, trailer_grpc_status))
        })
        .await;
        let (status, header_grpc_status, trailer_grpc_status) = match outcome {
            Ok(Ok(parts)) => parts,
            Ok(Err(message)) => return Err(message),
            Err(_) => return Err("OTLP trace export request timed out".to_owned()),
        };
        match self.protocol {
            OtlpProtocol::HttpProtobuf => {
                if status.is_success() {
                    Ok(())
                } else {
                    Err(format!("OTLP trace export returned HTTP {}", status.as_u16()))
                }
            }
            OtlpProtocol::Grpc => {
                let grpc_status = trailer_grpc_status.or(header_grpc_status);
                if status == StatusCode::OK && grpc_status.as_deref() == Some("0") {
                    Ok(())
                } else {
                    Err(format!(
                        "OTLP gRPC trace export failed with HTTP {} and grpc-status {:?}",
                        status.as_u16(),
                        grpc_status
                    ))
                }
            }
        }
    }
}

enum ExporterMessage {
    Span(proto::Span, usize),
    Flush(oneshot::Sender<()>),
}

pub struct OtlpTracer {
    sender: mpsc::Sender<ExporterMessage>,
    queued_bytes: Arc<AtomicUsize>,
    #[cfg(test)]
    exported_spans: Arc<AtomicU64>,
    dropped_spans: Arc<AtomicU64>,
    #[cfg(test)]
    failed_exports: Arc<AtomicU64>,
    log_to_stderr: bool,
    started: Instant,
    last_dropped_log_ns: AtomicU64,
}

pub(crate) struct OtlpExporterTask {
    resolved: ResolvedOtlpConfig,
    receiver: mpsc::Receiver<ExporterMessage>,
    queued_bytes: Arc<AtomicUsize>,
    exported_spans: Arc<AtomicU64>,
    failed_exports: Arc<AtomicU64>,
    log_to_stderr: bool,
}

impl OtlpExporterTask {
    pub(crate) fn spawn(self) {
        tokio::spawn(self.run());
    }

    async fn run(self) {
        let exporter = Exporter::new(&self.resolved);
        let service_name = self.resolved.service_name.clone();
        let mut receiver = self.receiver;
        let queued_bytes = self.queued_bytes;
        let exported_spans = self.exported_spans;
        let failed_exports = self.failed_exports;
        let log_to_stderr = self.log_to_stderr;
        let started = Instant::now();
        let mut last_error_log_ns = 0u64;
        let mut batch = Vec::with_capacity(MAX_BATCH_SPANS);
        let mut batch_bytes = 0usize;
        let mut armed = false;
        let mut timer = Box::pin(tokio::time::sleep(BATCH_INTERVAL));
        loop {
            tokio::select! {
                message = receiver.recv() => match message {
                    Some(ExporterMessage::Span(span, span_bytes)) => {
                        queued_bytes.fetch_sub(span_bytes, Ordering::AcqRel);
                        if !batch.is_empty() && batch_bytes.saturating_add(span_bytes) > MAX_BATCH_BYTES {
                            flush_batch(
                                &mut batch,
                                &mut batch_bytes,
                                &mut armed,
                                &exporter,
                                &service_name,
                                &exported_spans,
                                &failed_exports,
                                log_to_stderr,
                                started,
                                &mut last_error_log_ns,
                            )
                            .await;
                        }
                        if batch.is_empty() {
                            timer.as_mut().reset(tokio::time::Instant::now() + BATCH_INTERVAL);
                            armed = true;
                        }
                        batch_bytes = batch_bytes.saturating_add(span_bytes);
                        batch.push(span);
                        if batch.len() >= MAX_BATCH_SPANS || batch_bytes >= MAX_BATCH_BYTES {
                            flush_batch(
                                &mut batch,
                                &mut batch_bytes,
                                &mut armed,
                                &exporter,
                                &service_name,
                                &exported_spans,
                                &failed_exports,
                                log_to_stderr,
                                started,
                                &mut last_error_log_ns,
                            )
                            .await;
                        }
                    }
                    Some(ExporterMessage::Flush(done)) => {
                        flush_batch(
                            &mut batch,
                            &mut batch_bytes,
                            &mut armed,
                            &exporter,
                            &service_name,
                            &exported_spans,
                            &failed_exports,
                            log_to_stderr,
                            started,
                            &mut last_error_log_ns,
                        )
                        .await;
                        let _ = done.send(());
                    }
                    None => {
                        flush_batch(
                            &mut batch,
                            &mut batch_bytes,
                            &mut armed,
                            &exporter,
                            &service_name,
                            &exported_spans,
                            &failed_exports,
                            log_to_stderr,
                            started,
                            &mut last_error_log_ns,
                        )
                        .await;
                        break;
                    }
                },
                _ = &mut timer, if armed => {
                    flush_batch(
                        &mut batch,
                        &mut batch_bytes,
                        &mut armed,
                        &exporter,
                        &service_name,
                        &exported_spans,
                        &failed_exports,
                        log_to_stderr,
                        started,
                        &mut last_error_log_ns,
                    )
                    .await;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn flush_batch(
    batch: &mut Vec<proto::Span>,
    batch_bytes: &mut usize,
    armed: &mut bool,
    exporter: &Exporter,
    service_name: &str,
    exported_spans: &Arc<AtomicU64>,
    failed_exports: &Arc<AtomicU64>,
    log_to_stderr: bool,
    started: Instant,
    last_error_log_ns: &mut u64,
) {
    *armed = false;
    if batch.is_empty() {
        *batch_bytes = 0;
        return;
    }
    let spans = std::mem::take(batch);
    *batch_bytes = 0;
    let span_count = spans.len() as u64;
    let request = ExportTraceServiceRequest {
        resource_spans: vec![proto::ResourceSpans {
            resource: Some(proto::Resource {
                attributes: vec![
                    proto::kv_str("service.name", service_name),
                    proto::kv_str("service.version", env!("CARGO_PKG_VERSION")),
                    proto::kv_str("telemetry.sdk.name", "flare-helios"),
                    proto::kv_str("telemetry.sdk.language", "rust"),
                ],
                dropped_attributes_count: 0,
            }),
            scope_spans: vec![proto::ScopeSpans {
                scope: Some(proto::InstrumentationScope {
                    name: "flare.helios.server".into(),
                    version: env!("CARGO_PKG_VERSION").into(),
                    attributes: Vec::new(),
                    dropped_attributes_count: 0,
                }),
                spans,
                schema_url: String::new(),
            }],
            schema_url: String::new(),
        }],
    };
    let payload = request.encode_to_vec();
    match exporter.send(payload).await {
        Ok(()) => {
            exported_spans.fetch_add(span_count, Ordering::Relaxed);
        }
        Err(error) => {
            let failures = failed_exports.fetch_add(1, Ordering::Relaxed) + 1;
            if log_to_stderr {
                let now = started.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                let now = now.max(1);
                if *last_error_log_ns == 0
                    || now.saturating_sub(*last_error_log_ns) >= DROPPED_LOG_INTERVAL_NS
                {
                    *last_error_log_ns = now;
                    eprintln!(
                        "OTLP trace export failed ({failures} failed batch(es) total): {error}"
                    );
                }
            }
        }
    }
}

impl OtlpTracer {
    pub(crate) fn prepare(
        resolved: ResolvedOtlpConfig,
        log_to_stderr: bool,
    ) -> (Arc<Self>, OtlpExporterTask) {
        let (sender, receiver) = mpsc::channel::<ExporterMessage>(QUEUE_CAPACITY);
        let exported_spans = Arc::new(AtomicU64::new(0));
        let dropped_spans = Arc::new(AtomicU64::new(0));
        let failed_exports = Arc::new(AtomicU64::new(0));
        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let tracer = Arc::new(Self {
            sender,
            queued_bytes: queued_bytes.clone(),
            #[cfg(test)]
            exported_spans: exported_spans.clone(),
            dropped_spans,
            #[cfg(test)]
            failed_exports: failed_exports.clone(),
            log_to_stderr,
            started: Instant::now(),
            last_dropped_log_ns: AtomicU64::new(0),
        });
        let task = OtlpExporterTask {
            resolved,
            receiver,
            queued_bytes,
            exported_spans,
            failed_exports,
            log_to_stderr,
        };
        (tracer, task)
    }

    #[cfg(test)]
    pub fn start(resolved: ResolvedOtlpConfig, log_to_stderr: bool) -> Arc<Self> {
        let (tracer, task) = Self::prepare(resolved, log_to_stderr);
        task.spawn();
        tracer
    }

    pub fn record(&self, span: proto::Span) {
        let span_bytes = span.encoded_len().saturating_add(64);
        let mut queued = self.queued_bytes.load(Ordering::Relaxed);
        loop {
            let Some(next) = queued
                .checked_add(span_bytes)
                .filter(|&bytes| bytes <= MAX_QUEUE_BYTES)
            else {
                self.record_dropped();
                return;
            };
            match self.queued_bytes.compare_exchange_weak(
                queued,
                next,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => queued = actual,
            }
        }
        if self
            .sender
            .try_send(ExporterMessage::Span(span, span_bytes))
            .is_err()
        {
            self.queued_bytes.fetch_sub(span_bytes, Ordering::AcqRel);
            self.record_dropped();
        }
    }

    fn record_dropped(&self) {
        let dropped = self.dropped_spans.fetch_add(1, Ordering::Relaxed) + 1;
        if self.log_to_stderr {
            self.log_dropped(dropped);
        }
    }

    fn log_dropped(&self, dropped: u64) {
        let now = self
            .started
            .elapsed()
            .as_nanos()
            .min(u64::MAX as u128) as u64;
        let now = now.max(1);
        let previous = self.last_dropped_log_ns.load(Ordering::Relaxed);
        if previous == 0 || now.saturating_sub(previous) >= DROPPED_LOG_INTERVAL_NS {
            if self
                .last_dropped_log_ns
                .compare_exchange(previous, now, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                eprintln!(
                    "OTLP trace span dropped: bounded export queue is full or closed ({dropped} dropped total)"
                );
            }
        }
    }

    pub async fn flush(&self, timeout: Duration) {
        let (done_tx, done_rx) = oneshot::channel();
        let _ = tokio::time::timeout(timeout, async {
            if self.sender.send(ExporterMessage::Flush(done_tx)).await.is_ok() {
                let _ = done_rx.await;
            }
        })
        .await;
    }

    #[cfg(test)]
    pub fn exported_spans(&self) -> u64 {
        self.exported_spans.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn dropped_spans(&self) -> u64 {
        self.dropped_spans.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn failed_exports(&self) -> u64 {
        self.failed_exports.load(Ordering::Relaxed)
    }
}
