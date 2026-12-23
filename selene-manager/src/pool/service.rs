/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! The gRPC `Pool` service: `Hello`, and one `Session` stream per instance process.

use super::core::{Event, OpenPeer, PoolHandle};
use crate::control::UnixConnectInfo;
use crate::proto::v2::{
    self, ClientMessage, HelloReply, HelloRequest, ServerMessage, pool_server::Pool,
};
use std::pin::Pin;
use std::sync::Arc;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc, oneshot};
use tokio_stream::{Stream, StreamExt, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming};

/// Outbound messages queued per session before it is considered stuck.
const OUTBOUND: usize = 4096;
/// Maximum concurrent open `Session` and `Rank` streams served by one pool manager.
const MAX_SESSIONS: usize = 1024;

type SessionStream = Pin<Box<dyn Stream<Item = Result<ServerMessage, Status>> + Send>>;
type RankStream = Pin<Box<dyn Stream<Item = Result<v2::RankServerMessage, Status>> + Send>>;

struct PermitStream<O> {
    inner: ReceiverStream<O>,
    done: Option<oneshot::Sender<()>>,
}

impl<O> Stream for PermitStream<O> {
    type Item = O;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let item = Pin::new(&mut self.inner).poll_next(cx);
        if matches!(item, std::task::Poll::Ready(None)) {
            self.done.take();
        }
        item
    }
}

#[derive(Clone)]
pub struct PoolService {
    handle: PoolHandle,
    session_permits: Arc<Semaphore>,
}

impl PoolService {
    pub fn new(handle: PoolHandle) -> Self {
        Self {
            handle,
            session_permits: Arc::new(Semaphore::new(MAX_SESSIONS)),
        }
    }
    async fn forward<I: Send + 'static, O: Send + 'static>(
        &self,
        permit: OwnedSemaphorePermit,
        mut inbound: Streaming<I>,
        open: impl FnOnce(mpsc::Sender<O>, oneshot::Sender<Option<u64>>) -> Event + Send,
        message: fn(u64, I) -> Event,
        closed: fn(u64) -> Event,
    ) -> Result<Response<Pin<Box<dyn Stream<Item = Result<O, Status>> + Send>>>, Status> {
        let (tx, rx) = mpsc::channel(OUTBOUND);
        let (reply, answer) = oneshot::channel();
        let events = self.handle.events.clone();
        events
            .send(open(tx, reply))
            .await
            .map_err(|_| Status::unavailable("the pool is stopped"))?;
        if let Some(id) = answer
            .await
            .map_err(|_| Status::unavailable("the pool is stopped"))?
        {
            let (done_tx, mut done_rx) = oneshot::channel::<()>();
            tokio::spawn(async move {
                let _permit = permit;
                loop {
                    tokio::select! {
                        biased;
                        _ = &mut done_rx => {
                            let _ = events.send(closed(id)).await;
                            return;
                        }
                        msg = inbound.message() => match msg {
                            Ok(Some(m)) => {
                                if events.send(message(id, m)).await.is_err() {
                                    return;
                                }
                            }
                            Ok(None) | Err(_) => {
                                let _ = events.send(closed(id)).await;
                                return;
                            }
                        }
                    }
                }
            });
            let stream = PermitStream {
                inner: ReceiverStream::new(rx),
                done: Some(done_tx),
            };
            return Ok(Response::new(Box::pin(stream.map(Ok::<_, Status>))));
        }
        Ok(Response::new(Box::pin(
            ReceiverStream::new(rx).map(Ok::<_, Status>),
        )))
    }
}

#[tonic::async_trait]
impl Pool for PoolService {
    type SessionStream = SessionStream;
    type RankStream = RankStream;

    async fn rank(
        &self,
        request: Request<Streaming<v2::RankClientMessage>>,
    ) -> Result<Response<Self::RankStream>, Status> {
        let Ok(permit) = self.session_permits.clone().try_acquire_owned() else {
            return Err(Status::resource_exhausted(
                "too many concurrent pool sessions",
            ));
        };
        let peer = peer(&request);
        let mut inbound = request.into_inner();
        let first = inbound
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("the stream ended before `attach`"))?;
        let Some(v2::rank_client_message::M::Attach(attach)) = first.m else {
            return Err(Status::invalid_argument(
                "the first message must be `attach`",
            ));
        };
        self.forward(
            permit,
            inbound,
            |tx, reply| Event::RankOpen {
                peer,
                attach: Box::new(attach),
                tx,
                reply,
            },
            |aid, message| Event::RankMessage {
                aid,
                message: Box::new(message),
            },
            |aid| Event::RankClosed { aid },
        )
        .await
    }

    async fn hello(&self, request: Request<HelloRequest>) -> Result<Response<HelloReply>, Status> {
        let shared = &self.handle.shared;
        let peer = peer(&request);
        let message = request.into_inner();
        if message.protocol != 2 {
            return Ok(Response::new(HelloReply {
                status: v2::HelloStatus::VersionMismatch as i32,
                protocol: 2,
                ..Default::default()
            }));
        }
        let same_host = peer.shared_memory(shared.uid, shared.gid);
        let readiness = *shared.readiness.lock().unwrap();
        Ok(Response::new(HelloReply {
            status: v2::HelloStatus::HelloOk as i32,
            pool_name: shared.name.clone(),
            protocol: 2,
            manager_incarnation: shared.incarnation,
            encryption: shared.encryption as i32,
            readiness: Some(readiness),
            data_transports: shared.transports.iter().map(|t| *t as i32).collect(),
            limits: Some(shared.limits.to_wire()),
            shared_memory: same_host.then(|| shared.shm.clone()),
        }))
    }

    async fn session(
        &self,
        request: Request<Streaming<ClientMessage>>,
    ) -> Result<Response<Self::SessionStream>, Status> {
        let Ok(permit) = self.session_permits.clone().try_acquire_owned() else {
            return Err(Status::resource_exhausted(
                "too many concurrent pool sessions",
            ));
        };
        let peer = peer(&request);
        let mut inbound = request.into_inner();
        let first = inbound
            .message()
            .await?
            .ok_or_else(|| Status::invalid_argument("the stream ended before `open`"))?;
        let Some(v2::client_message::M::Open(open)) = first.m else {
            return Err(Status::invalid_argument("the first message must be `open`"));
        };
        self.forward(
            permit,
            inbound,
            |tx, reply| Event::Open {
                peer,
                open: Box::new(open),
                tx,
                reply,
            },
            |sid, message| Event::Message {
                sid,
                message: Box::new(message),
            },
            |sid| Event::Closed { sid },
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arena::Arena;
    use crate::pool::core::{Core, PoolConfig};

    #[test]
    fn pool_service_session_permits_cap_at_max_sessions() {
        let (_core, handle, _rx) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(4096).unwrap(),
            None,
        );
        let svc = PoolService::new(handle);
        let mut held = Vec::new();
        for _ in 0..MAX_SESSIONS {
            held.push(svc.session_permits.clone().try_acquire_owned().unwrap());
        }
        assert!(svc.session_permits.clone().try_acquire_owned().is_err());
        drop(held.pop());
        assert!(svc.session_permits.clone().try_acquire_owned().is_ok());
    }

    #[tokio::test]
    async fn permit_stream_drop_releases_permit_when_outbound_closes() {
        let (_core, handle, _rx) = Core::new(
            PoolConfig::default(),
            v2::SharedMemory::default(),
            Arena::new(4096).unwrap(),
            None,
        );
        let svc = PoolService::new(handle);
        let permit = svc.session_permits.clone().try_acquire_owned().unwrap();
        let (tx, rx) = mpsc::channel::<ServerMessage>(1);
        let (done_tx, mut done_rx) = oneshot::channel::<()>();
        let task = tokio::spawn(async move {
            let _permit = permit;
            let _ = (&mut done_rx).await;
        });
        let mut stream = Box::pin(
            PermitStream {
                inner: ReceiverStream::new(rx),
                done: Some(done_tx),
            }
            .map(Ok::<_, Status>),
        );
        drop(tx);
        assert!(stream.next().await.is_none());
        task.await.unwrap();
        assert_eq!(svc.session_permits.available_permits(), MAX_SESSIONS);
    }
}

fn peer<T>(request: &Request<T>) -> OpenPeer {
    let info = request.extensions().get::<UnixConnectInfo>();
    let credentials = info.and_then(|info| info.uds.peer_cred);
    match credentials {
        Some(c) => OpenPeer {
            unix: true,
            pid: c.pid().unwrap_or(0) as u32,
            uid: c.uid(),
            gid: c.gid(),
            pidfd: info.and_then(|info| info.pidfd.clone()),
        },
        None => OpenPeer {
            unix: false,
            pid: 0,
            uid: 0,
            gid: 0,
            pidfd: None,
        },
    }
}
