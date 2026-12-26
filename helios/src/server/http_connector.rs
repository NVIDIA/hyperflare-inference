/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! HTTP and HTTPS connector shared by Helios' OTLP exporter and Flare's Hub client.

use std::{
    future::Future,
    io,
    pin::Pin,
    sync::{Arc, OnceLock},
    task::{Context, Poll},
    time::Duration,
};

use http::Uri;
use hyper_util::{
    client::legacy::connect::{Connected, Connection, HttpConnector},
    rt::TokioIo,
};
use rustls::{ClientConfig, RootCertStore};
use rustls_pki_types::ServerName;
use tokio::net::TcpStream;
use tokio_rustls::TlsConnector;
use tower_service::Service;

type BoxError = Box<dyn std::error::Error + Send + Sync>;

/// Plaintext or TLS TCP stream wrapped for `hyper` transport use.
pub enum MaybeTlsStream {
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

fn build_tls_config(roots: RootCertStore, h2_only: bool) -> Arc<ClientConfig> {
    let mut config =
        ClientConfig::builder_with_provider(Arc::new(rustls::crypto::ring::default_provider()))
            .with_safe_default_protocol_versions()
            .expect("TLS default protocol versions")
            .with_root_certificates(roots)
            .with_no_client_auth();
    config.alpn_protocols = if h2_only {
        vec![b"h2".to_vec()]
    } else {
        vec![b"h2".to_vec(), b"http/1.1".to_vec()]
    };
    Arc::new(config)
}

fn shared_tls_config(h2_only: bool) -> &'static Arc<ClientConfig> {
    static H2_AND_HTTP1: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    static H2_ONLY: OnceLock<Arc<ClientConfig>> = OnceLock::new();
    let slot = if h2_only { &H2_ONLY } else { &H2_AND_HTTP1 };
    slot.get_or_init(|| {
        let mut roots = RootCertStore::empty();
        roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
        build_tls_config(roots, h2_only)
    })
}

/// Connector supporting plaintext `http` and TLS `https` with ALPN `h2` or
/// `["h2", "http/1.1"]`.
#[derive(Clone)]
pub struct HttpsConnector {
    http: HttpConnector,
    tls: TlsConnector,
    handshake_timeout: Duration,
}

impl HttpsConnector {
    fn from_tls_config(connect_timeout: Duration, tls_config: Arc<ClientConfig>) -> Self {
        let mut http = HttpConnector::new();
        http.enforce_http(false);
        http.set_connect_timeout(Some(connect_timeout));
        http.set_nodelay(true);
        http.set_keepalive(Some(Duration::from_secs(30)));
        Self {
            http,
            tls: TlsConnector::from(tls_config),
            handshake_timeout: connect_timeout,
        }
    }

    pub fn new(connect_timeout: Duration, h2_only: bool) -> Self {
        Self::from_tls_config(connect_timeout, Arc::clone(shared_tls_config(h2_only)))
    }

    #[cfg(all(test, unix))]
    pub(crate) fn with_root_certs(
        connect_timeout: Duration,
        roots: RootCertStore,
        h2_only: bool,
    ) -> Self {
        Self::from_tls_config(connect_timeout, build_tls_config(roots, h2_only))
    }
}

impl Service<Uri> for HttpsConnector {
    type Response = MaybeTlsStream;
    type Error = BoxError;
    type Future =
        Pin<Box<dyn Future<Output = std::result::Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<std::result::Result<(), Self::Error>> {
        self.http.poll_ready(cx).map_err(Into::into)
    }

    fn call(&mut self, uri: Uri) -> Self::Future {
        let scheme = uri.scheme_str().unwrap_or("");
        let is_https = scheme.eq_ignore_ascii_case("https");
        if !is_https && !scheme.eq_ignore_ascii_case("http") {
            return Box::pin(async { Err(io::Error::other("unsupported URL scheme").into()) });
        }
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
