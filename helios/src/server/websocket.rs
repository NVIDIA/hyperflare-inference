/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Persistent WebSocket transport for `GET /v1/responses` with connection-local
//! continuation state (`previous_response_id`) dropped on disconnect.

use super::{
    HttpState, admit_generation_with_wake, check_browser_origin_headers, http, protocol::Protocol,
    responses::CachedResponse,
};
use axum::{
    extract::{
        State,
        ws::{Message, WebSocket, WebSocketUpgrade, rejection::WebSocketUpgradeRejection},
    },
    http::{HeaderMap, StatusCode, Uri},
    response::{IntoResponse, Response},
};
use futures_util::{SinkExt, StreamExt};
use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Value, json};
use std::{
    fmt,
    future::Future,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, Instant},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, watch};

/// Maximum memory retained in a single WebSocket connection's 1-entry cache for
/// `store: false` responses.
const WEBSOCKET_LOCAL_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Maximum combined memory retained across all active WebSocket connection-local caches.
pub(super) const WEBSOCKET_GLOBAL_MAX_BYTES: usize = 256 * 1024 * 1024;
const WEBSOCKET_MIN_CONNECTIONS: usize = 16;
const WEBSOCKET_MAX_CONNECTIONS: usize = 256;
pub(super) const WEBSOCKET_IDLE_TIMEOUT: Duration = Duration::from_secs(60);
pub(super) const WEBSOCKET_PING_TIMEOUT: Duration = Duration::from_secs(30);
pub(super) const WEBSOCKET_WRITE_TIMEOUT: Duration = Duration::from_secs(30);

/// Concurrency and connection-local cache byte budgets shared across WebSocket sessions.
pub(super) struct WebSocketLimits {
    slots: Arc<Semaphore>,
    #[cfg(test)]
    max_connections: usize,
    global_cache_bytes: AtomicUsize,
    global_cache_max_bytes: usize,
}

impl Default for WebSocketLimits {
    fn default() -> Self {
        Self::new(WEBSOCKET_MAX_CONNECTIONS, WEBSOCKET_GLOBAL_MAX_BYTES)
    }
}

impl WebSocketLimits {
    pub(super) fn new(max_connections: usize, global_cache_max_bytes: usize) -> Self {
        let max_connections = max_connections.max(1);
        Self {
            slots: Arc::new(Semaphore::new(max_connections)),
            #[cfg(test)]
            max_connections,
            global_cache_bytes: AtomicUsize::new(0),
            global_cache_max_bytes,
        }
    }

    pub(super) fn for_http_connections(max_http_connections: usize) -> Self {
        let max_websockets = (max_http_connections / 2)
            .clamp(WEBSOCKET_MIN_CONNECTIONS, WEBSOCKET_MAX_CONNECTIONS);
        Self::new(max_websockets, WEBSOCKET_GLOBAL_MAX_BYTES)
    }

    fn try_acquire(&self) -> std::result::Result<OwnedSemaphorePermit, ()> {
        self.slots.clone().try_acquire_owned().map_err(|_| ())
    }

    fn try_reserve_cache(&self, bytes: usize) -> bool {
        self.global_cache_bytes
            .fetch_update(Ordering::AcqRel, Ordering::Acquire, |used| {
                used.checked_add(bytes)
                    .filter(|total| *total <= self.global_cache_max_bytes)
            })
            .is_ok()
    }

    fn release_cache(&self, bytes: usize) {
        if bytes > 0 {
            self.global_cache_bytes.fetch_sub(bytes, Ordering::Release);
        }
    }

    #[cfg(test)]
    pub(super) fn active_connections(&self) -> usize {
        self.max_connections
            .saturating_sub(self.slots.available_permits())
    }

    #[cfg(test)]
    pub(super) fn cached_bytes(&self) -> usize {
        self.global_cache_bytes.load(Ordering::Acquire)
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct WebSocketTimeouts {
    pub(super) idle_timeout: Duration,
    pub(super) ping_timeout: Duration,
}

impl Default for WebSocketTimeouts {
    fn default() -> Self {
        Self {
            idle_timeout: WEBSOCKET_IDLE_TIMEOUT,
            ping_timeout: WEBSOCKET_PING_TIMEOUT,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct SocketTimeouts {
    idle_timeout: Duration,
    ping_timeout: Duration,
    write_timeout: Duration,
}

impl From<WebSocketTimeouts> for SocketTimeouts {
    fn from(timeouts: WebSocketTimeouts) -> Self {
        Self {
            idle_timeout: timeouts.idle_timeout,
            ping_timeout: timeouts.ping_timeout,
            write_timeout: WEBSOCKET_WRITE_TIMEOUT,
        }
    }
}

/// Holds one WebSocket connection's `store: false` continuation entry and accounts its
/// bytes against the server-wide WebSocket cache budget until cleared or dropped.
struct LocalCacheSlot {
    limits: Arc<WebSocketLimits>,
    entry: Option<Arc<CachedResponse>>,
    reserved_bytes: usize,
    local_max_bytes: usize,
}

impl LocalCacheSlot {
    fn new(limits: Arc<WebSocketLimits>, local_max_bytes: usize) -> Self {
        Self {
            limits,
            entry: None,
            reserved_bytes: 0,
            local_max_bytes,
        }
    }

    fn get(&self) -> Option<Arc<CachedResponse>> {
        self.entry.clone()
    }

    fn clear(&mut self) {
        let released = std::mem::take(&mut self.reserved_bytes);
        self.entry = None;
        self.limits.release_cache(released);
    }

    fn replace(&mut self, cached: Arc<CachedResponse>) {
        // Release the prior entry before checking the global budget so replacing
        // a connection's entry cannot double-count its memory.
        self.clear();
        // `store: true` entries belong exclusively to `state.responses` so deletion,
        // expiration, and eviction invalidate chaining on this socket.
        if cached.response.is_some() || cached.estimated_bytes > self.local_max_bytes {
            return;
        }
        let bytes = cached.estimated_bytes;
        if self.limits.try_reserve_cache(bytes) {
            self.reserved_bytes = bytes;
            self.entry = Some(cached);
        }
    }
}

impl Drop for LocalCacheSlot {
    fn drop(&mut self) {
        self.clear();
    }
}

pub(super) fn non_websocket_error() -> Response {
    http::error(
        Protocol::Responses,
        StatusCode::BAD_REQUEST,
        "GET /v1/responses requires a WebSocket upgrade; use POST /v1/responses for HTTP JSON or SSE",
    )
}

pub(super) async fn responses_websocket(
    State(state): State<Arc<HttpState>>,
    headers: HeaderMap,
    uri: Uri,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
) -> Response {
    responses_websocket_with_limits(
        state,
        &headers,
        uri.authority().map(axum::http::uri::Authority::as_str),
        upgrade,
        WEBSOCKET_LOCAL_MAX_BYTES,
        WebSocketTimeouts::default(),
    )
    .await
}

pub(super) async fn responses_websocket_with_limits(
    state: Arc<HttpState>,
    headers: &HeaderMap,
    uri_authority: Option<&str>,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
    timeouts: WebSocketTimeouts,
) -> Response {
    responses_websocket_with_socket_timeouts(
        state,
        headers,
        uri_authority,
        upgrade,
        local_max_bytes,
        SocketTimeouts::from(timeouts),
    )
    .await
}

async fn responses_websocket_with_socket_timeouts(
    state: Arc<HttpState>,
    headers: &HeaderMap,
    uri_authority: Option<&str>,
    upgrade: std::result::Result<WebSocketUpgrade, WebSocketUpgradeRejection>,
    local_max_bytes: usize,
    timeouts: SocketTimeouts,
) -> Response {
    // Reject cross-origin browser upgrades before completing the handshake
    // regardless of API key configuration.
    if check_browser_origin_headers(headers, uri_authority, &state.allowed_origins).is_err() {
        return http::error(
            Protocol::Responses,
            StatusCode::FORBIDDEN,
            "cross-origin WebSocket upgrade rejected; configure --allow-origin",
        );
    }
    let Ok(ws) = upgrade else {
        return non_websocket_error();
    };
    let cache_write_policy = http::parse_cache_control_write_policy(headers);
    if let Err(failure) = state.text_runtime() {
        let (status, body) = http::failure_body(&state, Protocol::Responses, failure);
        return (status, axum::Json(body)).into_response();
    }
    if !state.runtime.healthy() {
        return http::error(
            Protocol::Responses,
            StatusCode::SERVICE_UNAVAILABLE,
            "prepared model runtime is unavailable",
        );
    }
    let Ok(ws_permit) = state.websockets.try_acquire() else {
        return http::error(
            Protocol::Responses,
            StatusCode::TOO_MANY_REQUESTS,
            "maximum concurrent WebSocket connections reached",
        );
    };
    let limit = state.max_body_bytes;
    ws.max_message_size(limit)
        .max_frame_size(limit)
        .on_upgrade(move |socket| {
            serve_socket(state, socket, ws_permit, local_max_bytes, timeouts, cache_write_policy)
        })
}

fn ws_error_event(status: StatusCode, mut body: Value) -> Value {
    let error = body
        .as_object_mut()
        .and_then(|map| map.remove("error"))
        .unwrap_or(body);
    json!({
        "type": "error",
        "status": status.as_u16(),
        "error": error,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WsEventType {
    Create,
    Cancel,
    Other,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WsEnvelope {
    event_type: Option<WsEventType>,
    stream_false: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ParsedWsFrame {
    Object(WsEnvelope),
    NonObject,
}

enum EnvelopeKey {
    Type,
    Stream,
    Other,
}

impl<'de> Deserialize<'de> for EnvelopeKey {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl Visitor<'_> for KeyVisitor {
            type Value = EnvelopeKey;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON object key")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(match value {
                    "type" => EnvelopeKey::Type,
                    "stream" => EnvelopeKey::Stream,
                    _ => EnvelopeKey::Other,
                })
            }
        }
        deserializer.deserialize_str(KeyVisitor)
    }
}

struct StrictSkip;

impl<'de> Deserialize<'de> for StrictSkip {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct SkipVisitor;
        impl<'de> Visitor<'de> for SkipVisitor {
            type Value = StrictSkip;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any valid JSON value")
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(StrictSkip)
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(StrictSkip)
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(StrictSkip)
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(StrictSkip)
            }

            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(StrictSkip)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(StrictSkip)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<StrictSkip>()?.is_some() {}
                Ok(StrictSkip)
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<StrictSkip, StrictSkip>()?.is_some() {}
                Ok(StrictSkip)
            }
        }
        deserializer.deserialize_any(SkipVisitor)
    }
}

struct OptionalEventType(Option<WsEventType>);

impl<'de> Deserialize<'de> for OptionalEventType {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TypeVisitor;
        impl<'de> Visitor<'de> for TypeVisitor {
            type Value = OptionalEventType;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_str<E: de::Error>(self, value: &str) -> Result<Self::Value, E> {
                Ok(OptionalEventType(Some(match value {
                    "response.create" => WsEventType::Create,
                    "response.cancel" => WsEventType::Cancel,
                    _ => WsEventType::Other,
                })))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(OptionalEventType(None))
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(OptionalEventType(None))
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(OptionalEventType(None))
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(OptionalEventType(None))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(OptionalEventType(None))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<StrictSkip>()?.is_some() {}
                Ok(OptionalEventType(None))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<StrictSkip, StrictSkip>()?.is_some() {}
                Ok(OptionalEventType(None))
            }
        }
        deserializer.deserialize_any(TypeVisitor)
    }
}

struct IsBoolFalse(bool);

impl<'de> Deserialize<'de> for IsBoolFalse {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StreamVisitor;
        impl<'de> Visitor<'de> for StreamVisitor {
            type Value = IsBoolFalse;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any JSON value")
            }

            fn visit_bool<E: de::Error>(self, value: bool) -> Result<Self::Value, E> {
                Ok(IsBoolFalse(!value))
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(IsBoolFalse(false))
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(IsBoolFalse(false))
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(IsBoolFalse(false))
            }

            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(IsBoolFalse(false))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(IsBoolFalse(false))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<StrictSkip>()?.is_some() {}
                Ok(IsBoolFalse(false))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                while map.next_entry::<StrictSkip, StrictSkip>()?.is_some() {}
                Ok(IsBoolFalse(false))
            }
        }
        deserializer.deserialize_any(StreamVisitor)
    }
}

impl<'de> Deserialize<'de> for ParsedWsFrame {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct FrameVisitor;
        impl<'de> Visitor<'de> for FrameVisitor {
            type Value = ParsedWsFrame;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a JSON WebSocket frame")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut envelope = WsEnvelope::default();
                while let Some(key) = map.next_key::<EnvelopeKey>()? {
                    match key {
                        EnvelopeKey::Type => {
                            envelope.event_type = map.next_value::<OptionalEventType>()?.0;
                        }
                        EnvelopeKey::Stream => {
                            envelope.stream_false = map.next_value::<IsBoolFalse>()?.0;
                        }
                        EnvelopeKey::Other => {
                            let _: StrictSkip = map.next_value()?;
                        }
                    }
                }
                Ok(ParsedWsFrame::Object(envelope))
            }

            fn visit_bool<E: de::Error>(self, _: bool) -> Result<Self::Value, E> {
                Ok(ParsedWsFrame::NonObject)
            }

            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(ParsedWsFrame::NonObject)
            }

            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(ParsedWsFrame::NonObject)
            }

            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(ParsedWsFrame::NonObject)
            }

            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(ParsedWsFrame::NonObject)
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(ParsedWsFrame::NonObject)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                while seq.next_element::<StrictSkip>()?.is_some() {}
                Ok(ParsedWsFrame::NonObject)
            }
        }
        deserializer.deserialize_any(FrameVisitor)
    }
}

fn is_cancel_frame(text: &str) -> bool {
    matches!(
        serde_json::from_str::<ParsedWsFrame>(text),
        Ok(ParsedWsFrame::Object(WsEnvelope {
            event_type: Some(WsEventType::Cancel),
            ..
        }))
    )
}

async fn wait_shutdown(shutdown: &mut watch::Receiver<bool>) {
    if *shutdown.borrow() {
        return;
    }
    while shutdown.changed().await.is_ok() {
        if *shutdown.borrow() {
            return;
        }
    }
}

async fn send_message(
    socket: &mut WebSocket,
    shutdown: &mut watch::Receiver<bool>,
    write_timeout: Duration,
    message: Message,
) -> bool {
    if *shutdown.borrow() {
        return false;
    }
    tokio::select! {
        biased;
        _ = wait_shutdown(shutdown) => false,
        result = tokio::time::timeout(write_timeout, socket.send(message)) => {
            matches!(result, Ok(Ok(())))
        }
    }
}

async fn send_ws_error(
    socket: &mut WebSocket,
    shutdown: &mut watch::Receiver<bool>,
    write_timeout: Duration,
    status: StatusCode,
    body: Value,
) -> bool {
    let text = ws_error_event(status, body).to_string();
    send_message(socket, shutdown, write_timeout, Message::Text(text.into())).await
}

async fn drain_delivery_complete<S>(
    delivery: &mut S,
    socket: &mut WebSocket,
    shutdown: &mut watch::Receiver<bool>,
    write_timeout: Duration,
) -> bool
where
    S: futures_util::Stream<Item = http::Delivery> + Unpin,
{
    let drain_deadline = tokio::time::Instant::now() + write_timeout;
    loop {
        if *shutdown.borrow() {
            return false;
        }
        tokio::select! {
            biased;
            _ = wait_shutdown(shutdown) => {
                return false;
            }
            _ = tokio::time::sleep_until(drain_deadline) => {
                close_socket(socket).await;
                return false;
            }
            next = delivery.next() => {
                if matches!(next, Some(http::Delivery::Complete(_)) | None) {
                    return true;
                }
            }
        }
    }
}

async fn close_socket(socket: &mut WebSocket) {
    let _ = tokio::time::timeout(Duration::from_secs(1), socket.send(Message::Close(None))).await;
}

async fn flush_close_reply(socket: &mut WebSocket) {
    let _ = tokio::time::timeout(Duration::from_secs(1), socket.flush()).await;
}

enum ConnectedWait<T> {
    Ready(T),
    Shutdown,
    Disconnected,
}

async fn await_while_connected<F, T>(
    future: F,
    socket: &mut WebSocket,
    shutdown: &mut watch::Receiver<bool>,
    write_timeout: Duration,
    cancel_requested: &mut bool,
) -> ConnectedWait<T>
where
    F: Future<Output = T>,
{
    tokio::pin!(future);
    loop {
        if *shutdown.borrow() {
            return ConnectedWait::Shutdown;
        }
        tokio::select! {
            biased;
            _ = wait_shutdown(shutdown) => return ConnectedWait::Shutdown,
            output = &mut future => return ConnectedWait::Ready(output),
            incoming = socket.recv() => {
                match incoming {
                    None | Some(Err(_)) => return ConnectedWait::Disconnected,
                    Some(Ok(Message::Close(_))) => {
                        flush_close_reply(socket).await;
                        return ConnectedWait::Disconnected;
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if !send_message(socket, shutdown, write_timeout, Message::Pong(payload)).await {
                            return if *shutdown.borrow() {
                                ConnectedWait::Shutdown
                            } else {
                                ConnectedWait::Disconnected
                            };
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Binary(_))) => {
                        if !send_ws_error(
                            socket,
                            shutdown,
                            write_timeout,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "WebSocket frames must be UTF-8 JSON text",
                            ),
                        )
                        .await
                        {
                            return if *shutdown.borrow() {
                                ConnectedWait::Shutdown
                            } else {
                                ConnectedWait::Disconnected
                            };
                        }
                    }
                    Some(Ok(Message::Text(mid_text))) => {
                        if is_cancel_frame(mid_text.as_str()) {
                            *cancel_requested = true;
                            continue;
                        }
                        if !send_ws_error(
                            socket,
                            shutdown,
                            write_timeout,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "a response is already in progress on this WebSocket connection",
                            ),
                        )
                        .await
                        {
                            return if *shutdown.borrow() {
                                ConnectedWait::Shutdown
                            } else {
                                ConnectedWait::Disconnected
                            };
                        }
                    }
                }
            }
        }
    }
}

async fn serve_socket(
    state: Arc<HttpState>,
    mut socket: WebSocket,
    _ws_permit: OwnedSemaphorePermit,
    local_max_bytes: usize,
    timeouts: SocketTimeouts,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
) {
    let mut shutdown = state.shutdown_tx.subscribe();
    let mut local_cache = LocalCacheSlot::new(state.websockets.clone(), local_max_bytes);
    let mut awaiting_pong = false;
    let mut deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
    loop {
        if *shutdown.borrow() {
            close_socket(&mut socket).await;
            break;
        }
        let next = tokio::select! {
            biased;
            _ = wait_shutdown(&mut shutdown) => {
                close_socket(&mut socket).await;
                break;
            }
            message = socket.recv() => message,
            _ = tokio::time::sleep_until(deadline) => {
                if !awaiting_pong {
                    if !send_message(
                        &mut socket,
                        &mut shutdown,
                        timeouts.ping_timeout,
                        Message::Ping(axum::body::Bytes::new()),
                    )
                    .await
                    {
                        if *shutdown.borrow() {
                            close_socket(&mut socket).await;
                        }
                        break;
                    }
                    awaiting_pong = true;
                    deadline = tokio::time::Instant::now() + timeouts.ping_timeout;
                    continue;
                }
                close_socket(&mut socket).await;
                break;
            }
        };
        let Some(Ok(message)) = next else {
            break;
        };
        awaiting_pong = false;
        deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
        match message {
            Message::Text(text) => {
                if !handle_text_frame(
                    &state,
                    &mut socket,
                    &mut shutdown,
                    &mut local_cache,
                    timeouts,
                    cache_write_policy,
                    text.into(),
                )
                .await
                {
                    if *shutdown.borrow() {
                        close_socket(&mut socket).await;
                    }
                    break;
                }
                awaiting_pong = false;
                deadline = tokio::time::Instant::now() + timeouts.idle_timeout;
            }
            Message::Binary(_) => {
                if !send_ws_error(
                    &mut socket,
                    &mut shutdown,
                    timeouts.write_timeout,
                    StatusCode::BAD_REQUEST,
                    Protocol::Responses.error(
                        StatusCode::BAD_REQUEST,
                        "WebSocket frames must be UTF-8 JSON text",
                    ),
                )
                .await
                {
                    if *shutdown.borrow() {
                        close_socket(&mut socket).await;
                    }
                    break;
                }
            }
            Message::Ping(payload) => {
                if !send_message(
                    &mut socket,
                    &mut shutdown,
                    timeouts.write_timeout,
                    Message::Pong(payload),
                )
                .await
                {
                    if *shutdown.borrow() {
                        close_socket(&mut socket).await;
                    }
                    break;
                }
            }
            Message::Pong(_) => {}
            Message::Close(_) => {
                flush_close_reply(&mut socket).await;
                break;
            }
        }
    }
}

async fn handle_text_frame(
    state: &Arc<HttpState>,
    socket: &mut WebSocket,
    shutdown: &mut watch::Receiver<bool>,
    local_cache: &mut LocalCacheSlot,
    timeouts: SocketTimeouts,
    cache_write_policy: crate::cache::PrefixCacheWritePolicy,
    raw_bytes: axum::body::Bytes,
) -> bool {
    let envelope = match serde_json::from_slice::<ParsedWsFrame>(&raw_bytes) {
        Ok(ParsedWsFrame::Object(envelope)) => envelope,
        Ok(ParsedWsFrame::NonObject) => {
            return send_ws_error(
                socket,
                shutdown,
                timeouts.write_timeout,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "WebSocket event must be a JSON object",
                ),
            )
            .await;
        }
        Err(error) => {
            return send_ws_error(
                socket,
                shutdown,
                timeouts.write_timeout,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    format!("invalid JSON WebSocket frame: {error}"),
                ),
            )
            .await;
        }
    };
    match envelope.event_type {
        Some(WsEventType::Create) => {}
        Some(WsEventType::Cancel) => {
            return send_ws_error(
                socket,
                shutdown,
                timeouts.write_timeout,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "no response is currently in progress",
                ),
            )
            .await;
        }
        Some(WsEventType::Other) | None => {
            return send_ws_error(
                socket,
                shutdown,
                timeouts.write_timeout,
                StatusCode::BAD_REQUEST,
                Protocol::Responses.error(
                    StatusCode::BAD_REQUEST,
                    "unsupported WebSocket event type; expected response.create",
                ),
            )
            .await;
        }
    }
    if envelope.stream_false {
        return send_ws_error(
            socket,
            shutdown,
            timeouts.write_timeout,
            StatusCode::BAD_REQUEST,
            Protocol::Responses.error(
                StatusCode::BAD_REQUEST,
                "stream=false is not supported over WebSocket; WebSocket responses always stream events",
            ),
        )
        .await;
    }
    let mut cancel_requested = false;
    let ingress = match await_while_connected(
        admit_generation_with_wake(state),
        socket,
        shutdown,
        timeouts.write_timeout,
        &mut cancel_requested,
    )
    .await
    {
        ConnectedWait::Ready(Ok(permit)) => permit,
        ConnectedWait::Ready(Err((status, message))) => {
            return send_ws_error(
                socket,
                shutdown,
                timeouts.write_timeout,
                status,
                Protocol::Responses.error(status, message),
            )
            .await;
        }
        ConnectedWait::Shutdown | ConnectedWait::Disconnected => return false,
    };
    struct TouchActivityOnDrop<'a>(&'a HttpState);
    impl Drop for TouchActivityOnDrop<'_> {
        fn drop(&mut self) {
            self.0.touch_activity();
        }
    }
    let _activity_guard = TouchActivityOnDrop(state);
    state.runtime.metrics().http_requests[Protocol::Responses.request_metric(false)]
        .fetch_add(1, Ordering::Relaxed);
    let admitted_at = Instant::now();
    let mut first_response = state
        .first_response
        .observe(admitted_at, state.runtime.metrics_handle());
    let ingress_ns = super::observation::monotonic_ns();
    let started = match await_while_connected(
        http::start_generation(
            state.clone(),
            Protocol::Responses,
            http::StartMode::WebSocket,
            http::GenerationIngress {
                bytes: raw_bytes,
                encoding: "identity".into(),
                cache_write_policy,
                ingress,
                ws_local_cache: local_cache.get(),
                admitted_at,
                ingress_ns,
            },
        ),
        socket,
        shutdown,
        timeouts.write_timeout,
        &mut cancel_requested,
    )
    .await
    {
        ConnectedWait::Ready(http::StartGenerationResult::Started(started)) => started,
        ConnectedWait::Ready(http::StartGenerationResult::Error { status, body, .. }) => {
            return send_ws_error(socket, shutdown, timeouts.write_timeout, status, body).await;
        }
        ConnectedWait::Ready(http::StartGenerationResult::Count(_)) => unreachable!(),
        ConnectedWait::Shutdown | ConnectedWait::Disconnected => return false,
    };
    let http::StartedGeneration {
        id, mut delivery, ..
    } = started;
    if cancel_requested {
        drop(delivery);
        let cancelled = json!({
            "type": "response.cancelled",
            "sequence_number": 0u64,
            "response": {
                "id": id,
                "object": "response",
                "status": "cancelled",
            }
        });
        return send_message(
            socket,
            shutdown,
            timeouts.write_timeout,
            Message::Text(cancelled.to_string().into()),
        )
        .await;
    }
    // Stage connection-local cache updates until the terminal completion frame
    // has been written to the socket so mid-finish cancellation cannot publish
    // a cancelled response and the loop exits before polling socket.recv() again.
    let mut pending_cache: Option<Arc<CachedResponse>> = None;
    let mut next_sequence: u64 = 0;
    loop {
        if *shutdown.borrow() {
            drop(delivery);
            return false;
        }
        tokio::select! {
            _ = wait_shutdown(shutdown) => {
                drop(delivery);
                return false;
            }
            event = delivery.next() => {
                match event {
                    Some(http::Delivery::Cached(cached)) => {
                        pending_cache = Some(cached);
                    }
                    Some(http::Delivery::Frame(frame)) => {
                        if super::latency::stream_text(&frame.data) {
                            first_response.output();
                        }
                        if let Some(seq) = frame.data.get("sequence_number").and_then(Value::as_u64) {
                            next_sequence = seq.saturating_add(1);
                        }
                        let terminal = matches!(
                            frame.data.get("type").and_then(Value::as_str),
                            Some("response.completed" | "response.incomplete")
                        );
                        if terminal
                            && let Some(cached) = pending_cache.as_ref()
                            && cached.response.is_some()
                        {
                            state.responses.insert(cached.clone());
                        }
                        if !send_message(
                            socket,
                            shutdown,
                            timeouts.write_timeout,
                            Message::Text(frame.data.to_string().into()),
                        )
                        .await
                        {
                            drop(delivery);
                            return false;
                        }
                        if terminal {
                            if let Some(cached) = pending_cache.take() {
                                local_cache.replace(cached);
                            }
                            // Drain the trailing `Delivery::Complete` without polling
                            // `socket.recv()` so a pipelined next `response.create` stays
                            // queued for `serve_socket`.
                            let drained = drain_delivery_complete(
                                &mut delivery,
                                socket,
                                shutdown,
                                timeouts.write_timeout,
                            )
                            .await;
                            drop(delivery);
                            return drained;
                        }
                    }
                    Some(http::Delivery::Failed(error, frame)) => {
                        if state.log_to_stderr {
                            http::log_failure(&id, "websocket", &error);
                        }
                        drop(delivery);
                        return send_message(
                            socket,
                            shutdown,
                            timeouts.write_timeout,
                            Message::Text(frame.data.to_string().into()),
                        )
                        .await;
                    }
                    Some(http::Delivery::Complete(_)) | None => {
                        drop(delivery);
                        return send_ws_error(
                            socket,
                            shutdown,
                            timeouts.write_timeout,
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Protocol::Responses.error(
                                StatusCode::INTERNAL_SERVER_ERROR,
                                "response stream ended before a terminal event",
                            ),
                        )
                        .await;
                    }
                }
            }
            incoming = socket.recv() => {
                match incoming {
                    None | Some(Err(_)) => {
                        return false;
                    }
                    Some(Ok(Message::Close(_))) => {
                        drop(delivery);
                        flush_close_reply(socket).await;
                        return false;
                    }
                    Some(Ok(Message::Ping(payload))) => {
                        if !send_message(
                            socket,
                            shutdown,
                            timeouts.write_timeout,
                            Message::Pong(payload),
                        )
                        .await
                        {
                            drop(delivery);
                            return false;
                        }
                    }
                    Some(Ok(Message::Pong(_))) => {}
                    Some(Ok(Message::Binary(_))) => {
                        if !send_ws_error(
                            socket,
                            shutdown,
                            timeouts.write_timeout,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "WebSocket frames must be UTF-8 JSON text",
                            ),
                        )
                        .await
                        {
                            drop(delivery);
                            return false;
                        }
                    }
                    Some(Ok(Message::Text(mid_text))) => {
                        if is_cancel_frame(mid_text.as_str()) {
                            drop(delivery);
                            let cancelled = json!({
                                "type": "response.cancelled",
                                "sequence_number": next_sequence,
                                "response": {
                                    "id": id,
                                    "object": "response",
                                    "status": "cancelled",
                                }
                            });
                            return send_message(
                                socket,
                                shutdown,
                                timeouts.write_timeout,
                                Message::Text(cancelled.to_string().into()),
                            )
                            .await;
                        }
                        if !send_ws_error(
                            socket,
                            shutdown,
                            timeouts.write_timeout,
                            StatusCode::BAD_REQUEST,
                            Protocol::Responses.error(
                                StatusCode::BAD_REQUEST,
                                "a response is already in progress on this WebSocket connection",
                            ),
                        )
                        .await
                        {
                            drop(delivery);
                            return false;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{Router, routing::get};
    use futures_util::stream;
    use std::sync::atomic::AtomicBool;
    use tokio::sync::oneshot;
    use tokio_tungstenite::{client_async, connect_async, tungstenite::Message as ClientWsMessage};

    #[test]
    fn parsed_ws_frame_handles_envelopes_non_objects_duplicates_and_escapes() {
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"response.create","input":[{"role":"user","content":"hi"}],"extra":{"nested":[1,2,3]}}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: false,
            })
        );
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"response.create","stream":false}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: true,
            })
        );
        // Duplicate keys follow last-key-wins semantics matching serde_json::Map.
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"bad","stream":false,"type":"response.create","stream":true}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: false,
            })
        );
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"type":"response.create","stream":true,"stream":false}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Create),
                stream_false: true,
            })
        );
        // Escaped keys and values decode without DOM allocation.
        assert_eq!(
            serde_json::from_slice::<ParsedWsFrame>(
                br#"{"typ\u0065":"response.\u0063ancel","str\u0065am":"false"}"#
            )
            .unwrap(),
            ParsedWsFrame::Object(WsEnvelope {
                event_type: Some(WsEventType::Cancel),
                stream_false: false,
            })
        );
        // Non-string type and non-bool stream preserve Value::as_str / == Value::Bool(false) behavior.
        for payload in [
            br#"{"type":123,"stream":null}"#.as_slice(),
            br#"{"type":["response.create"],"stream":"false"}"#.as_slice(),
            br#"{"type":{"nested":true},"stream":0}"#.as_slice(),
            br#"{"type":null}"#.as_slice(),
        ] {
            assert_eq!(
                serde_json::from_slice::<ParsedWsFrame>(payload).unwrap(),
                ParsedWsFrame::Object(WsEnvelope {
                    event_type: None,
                    stream_false: false,
                })
            );
        }
        // Valid non-object JSON values map to NonObject rather than syntax errors.
        for payload in [
            b"[]".as_slice(),
            b"[1,{\"type\":\"response.create\"}]".as_slice(),
            b"42".as_slice(),
            b"\"response.create\"".as_slice(),
            b"true".as_slice(),
            b"null".as_slice(),
        ] {
            assert_eq!(
                serde_json::from_slice::<ParsedWsFrame>(payload).unwrap(),
                ParsedWsFrame::NonObject
            );
        }
        // Malformed JSON, lone surrogates, and out-of-range numbers still fail strictly.
        for bad in [
            b"{".as_slice(),
            b"[1,".as_slice(),
            br#"{"type":"response.cancel","extra":"\uD800"}"#.as_slice(),
            br#"{"type":"response.cancel","extra":1e999}"#.as_slice(),
            br#"["\uD800"]"#.as_slice(),
        ] {
            assert!(
                serde_json::from_slice::<ParsedWsFrame>(bad).is_err(),
                "expected strict parse error for {:?}",
                String::from_utf8_lossy(bad)
            );
        }

        assert!(is_cancel_frame(r#"{"type":"response.cancel"}"#));
        assert!(is_cancel_frame(r#"{"typ\u0065":"response.\u0063ancel"}"#));
        assert!(is_cancel_frame(
            r#"{"type":"response.create","type":"response.cancel"}"#
        ));
        assert!(!is_cancel_frame(
            r#"{"type":"response.cancel","type":"response.create"}"#
        ));
        assert!(!is_cancel_frame(
            r#"{"type":"response.cancel","extra":"\uD800"}"#
        ));
        assert!(!is_cancel_frame(r#"["response.cancel"]"#));
        assert!(!is_cancel_frame("{"));
    }

    #[tokio::test]
    async fn wait_shutdown_handles_pre_signaled_false_updates_and_drop() {
        let (tx, mut rx) = watch::channel(true);
        tokio::time::timeout(Duration::from_millis(50), wait_shutdown(&mut rx))
            .await
            .expect("pre-signaled shutdown must resolve immediately");
        drop(tx);

        let (tx, mut rx) = watch::channel(false);
        let waiter = tokio::spawn(async move {
            wait_shutdown(&mut rx).await;
        });
        tx.send(false).unwrap();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(
            !waiter.is_finished(),
            "false watch update must not trigger shutdown"
        );
        tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("true watch update must resolve wait_shutdown")
            .unwrap();

        let (tx, mut rx) = watch::channel(false);
        let waiter = tokio::spawn(async move {
            wait_shutdown(&mut rx).await;
        });
        drop(tx);
        tokio::time::timeout(Duration::from_millis(200), waiter)
            .await
            .expect("dropped watch sender must resolve wait_shutdown")
            .unwrap();
    }

    #[tokio::test]
    async fn send_message_bounds_stalled_writer_and_interrupts_on_shutdown() {
        // Case 1: Stalled reader with small TCP receive buffer hits write_timeout cleanly.
        let (done_tx, done_rx) = oneshot::channel::<bool>();
        let done_tx = Arc::new(std::sync::Mutex::new(Some(done_tx)));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let app = Router::new().route(
            "/ws",
            get({
                let done_tx = done_tx.clone();
                let shutdown_rx = shutdown_rx.clone();
                move |ws: WebSocketUpgrade| {
                    let done_tx = done_tx.clone();
                    let mut shutdown = shutdown_rx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let payload = "x".repeat(64 * 1024);
                            let mut timed_out = false;
                            for _ in 0..512 {
                                if !send_message(
                                    &mut socket,
                                    &mut shutdown,
                                    Duration::from_millis(80),
                                    Message::Text(payload.clone().into()),
                                )
                                .await
                                {
                                    timed_out = true;
                                    break;
                                }
                            }
                            if let Some(tx) = done_tx.lock().unwrap().take() {
                                let _ = tx.send(timed_out);
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let sock = tokio::net::TcpSocket::new_v4().unwrap();
        let _ = sock.set_recv_buffer_size(4096);
        let tcp = sock.connect(addr).await.unwrap();
        let (_client_ws, _) = client_async(format!("ws://{addr}/ws"), tcp).await.unwrap();
        // Hold _client_ws open without reading so TCP backpressure stalls server writes.
        let timed_out = tokio::time::timeout(Duration::from_secs(3), done_rx)
            .await
            .expect("stalled send_message must not hang past write_timeout")
            .unwrap();
        assert!(timed_out, "send_message must return false on write_timeout");
        drop(shutdown_tx);
        server_task.abort();

        // Case 2: Shutdown interrupts a genuinely in-flight blocked send_message well before 30s.
        let sent_count = Arc::new(AtomicUsize::new(0));
        let in_flight = Arc::new(AtomicBool::new(false));
        let (done_tx, done_rx) = oneshot::channel::<(bool, usize)>();
        let done_tx = Arc::new(std::sync::Mutex::new(Some(done_tx)));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let app = Router::new().route(
            "/ws",
            get({
                let sent_count = sent_count.clone();
                let in_flight = in_flight.clone();
                let done_tx = done_tx.clone();
                let shutdown_rx = shutdown_rx.clone();
                move |ws: WebSocketUpgrade| {
                    let sent_count = sent_count.clone();
                    let in_flight = in_flight.clone();
                    let done_tx = done_tx.clone();
                    let mut shutdown = shutdown_rx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let payload = "y".repeat(64 * 1024);
                            let mut interrupted = false;
                            for _ in 0..512 {
                                in_flight.store(true, Ordering::Release);
                                let ok = send_message(
                                    &mut socket,
                                    &mut shutdown,
                                    Duration::from_secs(30),
                                    Message::Text(payload.clone().into()),
                                )
                                .await;
                                in_flight.store(false, Ordering::Release);
                                if !ok {
                                    interrupted = true;
                                    break;
                                }
                                sent_count.fetch_add(1, Ordering::AcqRel);
                            }
                            if let Some(tx) = done_tx.lock().unwrap().take() {
                                let _ = tx.send((interrupted, sent_count.load(Ordering::Acquire)));
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let sock = tokio::net::TcpSocket::new_v4().unwrap();
        let _ = sock.set_recv_buffer_size(4096);
        let tcp = sock.connect(addr).await.unwrap();
        let (_client_ws, _) = client_async(format!("ws://{addr}/ws"), tcp).await.unwrap();
        // Wait until a write is actively parked in `send_message` (sent_count plateaus while in_flight).
        let stall_deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            assert!(
                tokio::time::Instant::now() < stall_deadline,
                "server write did not park on TCP backpressure"
            );
            let before = sent_count.load(Ordering::Acquire);
            if before > 0 && in_flight.load(Ordering::Acquire) {
                tokio::time::sleep(Duration::from_millis(40)).await;
                if sent_count.load(Ordering::Acquire) == before && in_flight.load(Ordering::Acquire)
                {
                    break;
                }
            } else {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        }
        let _ = shutdown_tx.send(true);
        let (interrupted, completed) = tokio::time::timeout(Duration::from_secs(2), done_rx)
            .await
            .expect("shutdown must interrupt blocked send_message well before 30s write_timeout")
            .unwrap();
        assert!(interrupted);
        assert!(completed > 0 && completed < 512);
        server_task.abort();
    }

    #[tokio::test]
    async fn await_while_connected_handles_ping_errors_cancel_close_and_shutdown() {
        // Case 1: Answers Ping, rejects concurrent Text/Binary, records response.cancel, and flushes Close reply.
        let (outcome_tx, outcome_rx) = oneshot::channel::<(&'static str, bool)>();
        let outcome_tx = Arc::new(std::sync::Mutex::new(Some(outcome_tx)));
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let app = Router::new().route(
            "/ws",
            get({
                let outcome_tx = outcome_tx.clone();
                let shutdown_rx = shutdown_rx.clone();
                move |ws: WebSocketUpgrade| {
                    let outcome_tx = outcome_tx.clone();
                    let mut shutdown = shutdown_rx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let mut cancel_requested = false;
                            let label = match await_while_connected(
                                std::future::pending::<()>(),
                                &mut socket,
                                &mut shutdown,
                                Duration::from_secs(2),
                                &mut cancel_requested,
                            )
                            .await
                            {
                                ConnectedWait::Ready(()) => "ready",
                                ConnectedWait::Shutdown => "shutdown",
                                ConnectedWait::Disconnected => "disconnected",
                            };
                            if let Some(tx) = outcome_tx.lock().unwrap().take() {
                                let _ = tx.send((label, cancel_requested));
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
        ws.send(ClientWsMessage::Ping(b"hb".to_vec().into()))
            .await
            .unwrap();
        let pong = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(pong, ClientWsMessage::Pong(b"hb".to_vec().into()));

        ws.send(ClientWsMessage::Binary(b"\x00\x01".to_vec().into()))
            .await
            .unwrap();
        let bin_err = match tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            ClientWsMessage::Text(t) => serde_json::from_str::<Value>(t.as_str()).unwrap(),
            other => panic!("expected binary error text frame, got {other:?}"),
        };
        assert_eq!(bin_err["status"], 400);
        assert!(
            bin_err["error"]["message"]
                .as_str()
                .unwrap()
                .contains("UTF-8 JSON text")
        );

        ws.send(ClientWsMessage::Text(
            r#"{"type":"response.create"}"#.into(),
        ))
        .await
        .unwrap();
        let err1 = match tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
        {
            ClientWsMessage::Text(t) => serde_json::from_str::<Value>(t.as_str()).unwrap(),
            other => panic!("expected error text frame, got {other:?}"),
        };
        assert_eq!(err1["status"], 400);
        assert!(
            err1["error"]["message"]
                .as_str()
                .unwrap()
                .contains("already in progress")
        );

        // Early response.cancel is recorded (not rejected with 400) so generation cancels cleanly on start.
        ws.send(ClientWsMessage::Text(
            r#"{"type":"response.cancel"}"#.into(),
        ))
        .await
        .unwrap();
        ws.send(ClientWsMessage::Ping(b"after-cancel".to_vec().into()))
            .await
            .unwrap();
        let pong2 = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            pong2,
            ClientWsMessage::Pong(b"after-cancel".to_vec().into())
        );

        // RFC 6455 clean close handshake: server flushes Close reply before dropping socket.
        ws.send(ClientWsMessage::Close(None)).await.unwrap();
        let close_reply = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .expect("server must flush Close reply")
            .expect("expected Close frame before EOF")
            .unwrap();
        assert!(matches!(close_reply, ClientWsMessage::Close(_)));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), outcome_rx)
                .await
                .unwrap()
                .unwrap(),
            ("disconnected", true)
        );
        server_task.abort();

        // Case 2: Shutdown interrupts pending await_while_connected immediately.
        let (outcome_tx, outcome_rx) = oneshot::channel::<&'static str>();
        let outcome_tx = Arc::new(std::sync::Mutex::new(Some(outcome_tx)));
        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let app = Router::new().route(
            "/ws",
            get({
                let outcome_tx = outcome_tx.clone();
                let shutdown_rx = shutdown_rx.clone();
                move |ws: WebSocketUpgrade| {
                    let outcome_tx = outcome_tx.clone();
                    let mut shutdown = shutdown_rx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let mut cancel_requested = false;
                            let label = match await_while_connected(
                                std::future::pending::<()>(),
                                &mut socket,
                                &mut shutdown,
                                Duration::from_secs(2),
                                &mut cancel_requested,
                            )
                            .await
                            {
                                ConnectedWait::Ready(()) => "ready",
                                ConnectedWait::Shutdown => {
                                    close_socket(&mut socket).await;
                                    "shutdown"
                                }
                                ConnectedWait::Disconnected => "disconnected",
                            };
                            if let Some(tx) = outcome_tx.lock().unwrap().take() {
                                let _ = tx.send(label);
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
        let _ = shutdown_tx.send(true);
        let close_msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(matches!(close_msg, ClientWsMessage::Close(_)));
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), outcome_rx)
                .await
                .unwrap()
                .unwrap(),
            "shutdown"
        );
        server_task.abort();
    }

    #[tokio::test]
    async fn drain_delivery_complete_bounds_stalled_stream_and_preserves_pipelined_frame() {
        // Case 1: Normal Complete drains cleanly WITHOUT consuming a pipelined next frame.
        let (draining_tx, draining_rx) = oneshot::channel::<()>();
        let draining_tx = Arc::new(std::sync::Mutex::new(Some(draining_tx)));
        let (release_tx, release_rx) = oneshot::channel::<()>();
        let release_rx = Arc::new(std::sync::Mutex::new(Some(release_rx)));
        let (result_tx, result_rx) = oneshot::channel::<(bool, Option<String>)>();
        let result_tx = Arc::new(std::sync::Mutex::new(Some(result_tx)));
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let app = Router::new().route(
            "/ws",
            get({
                let draining_tx = draining_tx.clone();
                let release_rx = release_rx.clone();
                let result_tx = result_tx.clone();
                let shutdown_rx = shutdown_rx.clone();
                move |ws: WebSocketUpgrade| {
                    let draining_tx = draining_tx.clone();
                    let release_rx = release_rx.clone();
                    let result_tx = result_tx.clone();
                    let mut shutdown = shutdown_rx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let release_rx = release_rx.lock().unwrap().take().unwrap();
                            let mut delivery = Box::pin(async_stream::stream! {
                                if let Some(tx) = draining_tx.lock().unwrap().take() {
                                    let _ = tx.send(());
                                }
                                let _ = release_rx.await;
                                yield http::Delivery::Complete(json!({}));
                            });
                            let drained = drain_delivery_complete(
                                &mut delivery,
                                &mut socket,
                                &mut shutdown,
                                Duration::from_secs(2),
                            )
                            .await;
                            let next_text = match socket.recv().await {
                                Some(Ok(Message::Text(t))) => Some(t.to_string()),
                                _ => None,
                            };
                            if let Some(tx) = result_tx.lock().unwrap().take() {
                                let _ = tx.send((drained, next_text));
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), draining_rx)
            .await
            .unwrap()
            .unwrap();
        ws.send(ClientWsMessage::Text("pipelined-next-turn".into()))
            .await
            .unwrap();
        // Give the loopback TCP packet a moment to land in the server's recv queue before releasing Complete.
        tokio::time::sleep(Duration::from_millis(20)).await;
        let _ = release_tx.send(());
        let (drained, next_text) = tokio::time::timeout(Duration::from_secs(2), result_rx)
            .await
            .unwrap()
            .unwrap();
        assert!(drained);
        assert_eq!(next_text.as_deref(), Some("pipelined-next-turn"));
        server_task.abort();

        // Case 2: Stalled post-terminal delivery stream hits write_timeout and sends a Close frame.
        let (result_tx, result_rx) = oneshot::channel::<bool>();
        let result_tx = Arc::new(std::sync::Mutex::new(Some(result_tx)));
        let (_shutdown_tx, shutdown_rx) = watch::channel(false);
        let app = Router::new().route(
            "/ws",
            get({
                let result_tx = result_tx.clone();
                let shutdown_rx = shutdown_rx.clone();
                move |ws: WebSocketUpgrade| {
                    let result_tx = result_tx.clone();
                    let mut shutdown = shutdown_rx.clone();
                    async move {
                        ws.on_upgrade(move |mut socket| async move {
                            let mut delivery = stream::pending::<http::Delivery>();
                            let drained = drain_delivery_complete(
                                &mut delivery,
                                &mut socket,
                                &mut shutdown,
                                Duration::from_millis(80),
                            )
                            .await;
                            if let Some(tx) = result_tx.lock().unwrap().take() {
                                let _ = tx.send(drained);
                            }
                        })
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server_task = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let (mut ws, _) = connect_async(format!("ws://{addr}/ws")).await.unwrap();
        let drained = tokio::time::timeout(Duration::from_secs(2), result_rx)
            .await
            .expect("stalled drain_delivery_complete must bound wait")
            .unwrap();
        assert!(!drained);
        let close_msg = tokio::time::timeout(Duration::from_secs(2), ws.next())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(matches!(close_msg, ClientWsMessage::Close(_)));
        server_task.abort();
    }
}
