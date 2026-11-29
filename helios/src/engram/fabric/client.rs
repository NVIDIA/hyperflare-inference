/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Serving-process side of the Engram store: one control session per table group, and the
//! miss reader that replaces the disk read under the row cache.
//!
//! A session owns the TCP control connection on a background thread: `HELLO`, the
//! queue-pair exchange, a one-second heartbeat, and reconnection with capped exponential
//! backoff. The connected queue pairs form a link that table workers borrow. A worker that
//! sees a READ fail withdraws the link and reports the store down at once; the session then
//! closes the connection and builds a new link. Workers never block on reconnection: without a
//! ready link their gather fails at once as unavailable.

use super::{
    Connect, Failure, lock, plan,
    protocol::{
        self, Hello, HelloOk, MAX_READ, Message, PlaneLayout, Receiver, RemoteTable, STORE_ABI,
        TableLayout, VERSION,
    },
    unavailable,
    verbs::{Lane, Role},
};
use crate::{
    Result,
    engram::{Plane, Stats, reader::{self, Resident}},
};
use flare_selene::shared::rdma::{Device, Region, ffi, valid_mtu};
use std::{
    io,
    net::{IpAddr, SocketAddr, TcpStream, ToSocketAddrs, UdpSocket},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

/// Most queue pairs of one session; each table group opens one session. A gather reads on
/// its table's lane only, so a session requests one lane per table up to this bound.
const LANES: u8 = 4;
/// Bound on connecting, each control exchange, and each gather's RDMA READs.
const TIMEOUT: Duration = Duration::from_secs(5);
const HEARTBEAT: Duration = Duration::from_secs(1);
const HEARTBEAT_TIMEOUT: Duration = Duration::from_secs(3);
/// Read timeout of the supervising loop, which bounds how long a withdrawn link or a stop
/// request waits to be noticed.
const POLL: Duration = Duration::from_millis(100);
const MIN_BACKOFF: Duration = Duration::from_millis(100);
const MAX_BACKOFF: Duration = Duration::from_secs(5);
/// Empty completion polls before the table worker yields its CPU.
const SPIN: u32 = 1024;
/// Bound on flushing posted READs after a failure. A READ that neither completes nor flushes
/// may still write the miss workspace, so that outcome poisons the layer.
const FLUSH: Duration = Duration::from_secs(1);

/// A malformed message is a protocol violation; every other I/O error lost the connection.
fn failure(what: &str, error: io::Error) -> Failure {
    if error.kind() == io::ErrorKind::InvalidData {
        Failure::Fatal(format!("{what}: {error}"))
    } else {
        Failure::Transient(format!("{what}: {error}"))
    }
}

/// Connected queue pairs and the registered planes they read.
struct Link {
    lanes: Vec<Mutex<Lane>>,
    tables: Vec<RemoteTable>,
    max_read: usize,
}

struct Inner {
    connect: Connect,
    address: SocketAddr,
    tables: Vec<TableLayout>,
    device: Arc<Device>,
    /// The local port's active MTU in bytes.
    mtu: u32,
    /// The ready link. A session counts as ready in its [`super::Status`] exactly while this
    /// holds a link.
    link: Mutex<Option<Arc<Link>>>,
    stop: AtomicBool,
    signal: (Mutex<()>, Condvar),
}

impl Inner {
    fn link(&self) -> Option<Arc<Link>> {
        lock(&self.link).clone()
    }

    fn is_ready(&self, link: &Arc<Link>) -> bool {
        lock(&self.link)
            .as_ref()
            .is_some_and(|ready| Arc::ptr_eq(ready, link))
    }

    /// Withdraw `link` if it is still the ready link and report the session down. A worker
    /// whose READ failed and the session thread whose connection ended may both call this for
    /// one link; only the first withdraws it.
    fn withdraw(&self, link: &Arc<Link>, reason: String) {
        let mut ready = lock(&self.link);
        if ready.as_ref().is_some_and(|ready| Arc::ptr_eq(ready, link)) {
            *ready = None;
            self.connect.status.down(true, reason);
        }
    }

    /// Sleep for `duration` unless a stop request arrives first; true when stopping.
    fn wait(&self, duration: Duration) -> bool {
        let guard = lock(&self.signal.0);
        let _ = self
            .signal
            .1
            .wait_timeout_while(guard, duration, |_| !self.stop.load(Ordering::Acquire));
        self.stop.load(Ordering::Acquire)
    }
}

/// One table group's connection to the store.
pub(crate) struct Session {
    inner: Arc<Inner>,
    thread: Option<JoinHandle<()>>,
}

/// The local address the kernel would use to reach `address`. A connected UDP socket selects
/// the route without sending a packet.
fn route(address: SocketAddr) -> io::Result<IpAddr> {
    let socket = UdpSocket::bind(if address.is_ipv4() { "0.0.0.0:0" } else { "[::]:0" })?;
    socket.connect(address)?;
    Ok(socket.local_addr()?.ip())
}

impl Session {
    /// Open the RDMA device that routes to the store and make the first connection attempt.
    /// A store that refuses this core fails here; an unreachable store leaves the session
    /// down and reconnecting.
    pub(crate) fn connect(connect: Connect, tables: &[[Plane; 2]]) -> Result<Arc<Self>> {
        let address = connect
            .address
            .to_socket_addrs()
            .map_err(|error| format!("resolve Engram store {}: {error}", connect.address))?
            .next()
            .ok_or_else(|| format!("Engram store {} has no address", connect.address))?;
        let local = route(address)
            .map_err(|error| format!("find the route to Engram store {address}: {error}"))?;
        let (device, mtu) = Device::open(local)
            .and_then(|device| device.limits().active_mtu().map(|mtu| (device, mtu)))
            .map_err(|error| format!("open the RDMA device for Engram store {address}: {error}"))?;
        let tables = tables
            .iter()
            .enumerate()
            .map(|(id, planes)| -> Result<TableLayout> {
                let layout = |plane: &Plane| -> Result<PlaneLayout> {
                    Ok(PlaneLayout {
                        row_bytes: u32::try_from(plane.row_bytes)
                            .map_err(|_| "Engram row exceeds the store protocol range")?,
                        nbytes: plane.nbytes as u64,
                    })
                };
                Ok(TableLayout {
                    id: u32::try_from(id).map_err(|_| "Engram table catalog is too large")?,
                    planes: [layout(&planes[0])?, layout(&planes[1])?],
                })
            })
            .collect::<Result<Vec<_>>>()?;
        if tables.len() > protocol::MAX_TABLES {
            return Err("Engram table catalog exceeds the store protocol limit".into());
        }
        let inner = Arc::new(Inner {
            connect,
            address,
            tables,
            device,
            mtu,
            link: Mutex::new(None),
            stop: AtomicBool::new(false),
            signal: (Mutex::new(()), Condvar::new()),
        });
        let status = inner.connect.status.clone();
        status.register();
        let connection = match establish(&inner) {
            Ok((stream, link)) => {
                let link = Arc::new(link);
                *lock(&inner.link) = Some(link.clone());
                status.up(false);
                Some((stream, link))
            }
            Err(Failure::Fatal(reason)) => {
                status.unregister(false);
                return Err(format!("Engram store {address}: {reason}").into());
            }
            Err(Failure::Transient(reason)) => {
                status.down(false, reason);
                None
            }
        };
        let ready = connection.is_some();
        let worker = inner.clone();
        let thread = thread::Builder::new()
            .name("flare-engram-store".into())
            .spawn(move || run(worker, connection))
            .map_err(|error| {
                status.unregister(ready);
                format!("start the Engram store session: {error}")
            })?;
        Ok(Arc::new(Self {
            inner,
            thread: Some(thread),
        }))
    }

    /// The ready link, an unavailable error while the store is down, or a fatal error after
    /// the store refused this core or a READ failed fatally.
    fn link(&self) -> Result<Arc<Link>> {
        if let Some(reason) = self.inner.connect.status.failure() {
            return Err(format!("embedding table store failed: {reason}").into());
        }
        self.inner.link().ok_or_else(|| {
            unavailable(format!(
                "embedding table store {} is unreachable",
                self.inner.connect.address
            ))
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.inner.stop.store(true, Ordering::Release);
        {
            let _guard = lock(&self.inner.signal.0);
            self.inner.signal.1.notify_all();
        }
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run(inner: Arc<Inner>, mut connection: Option<(TcpStream, Arc<Link>)>) {
    let status = inner.connect.status.clone();
    let mut connected = connection.is_some();
    let mut backoff = MIN_BACKOFF;
    loop {
        if let Some((stream, link)) = connection.take() {
            let reason = supervise(&inner, stream, &link);
            inner.withdraw(&link, reason);
            backoff = MIN_BACKOFF;
        }
        if inner.wait(backoff) {
            break;
        }
        match establish(&inner) {
            Ok((stream, link)) => {
                let link = Arc::new(link);
                *lock(&inner.link) = Some(link.clone());
                status.up(connected);
                connected = true;
                connection = Some((stream, link));
            }
            Err(Failure::Fatal(reason)) => {
                status.fail(reason);
                break;
            }
            Err(Failure::Transient(reason)) => {
                status.down(false, reason);
                backoff = (backoff * 2).min(MAX_BACKOFF);
            }
        }
    }
    status.unregister(lock(&inner.link).take().is_some());
}

/// Hold one connection until it fails, a worker withdraws its link, or the session stops.
fn supervise(inner: &Inner, mut stream: TcpStream, link: &Arc<Link>) -> String {
    if let Err(error) = stream.set_read_timeout(Some(POLL)) {
        return format!("control connection failed: {error}");
    }
    let mut receiver = Receiver::default();
    let mut sequence = 0u64;
    let mut sent: Option<Instant> = None;
    let mut heard = Instant::now();
    loop {
        if inner.stop.load(Ordering::Acquire) {
            let _ = protocol::write(&mut stream, &Message::Bye);
            return "session closed".into();
        }
        if !inner.is_ready(link) {
            let _ = protocol::write(&mut stream, &Message::Bye);
            return "a table worker withdrew the link after a failed READ".into();
        }
        if sent.is_none_or(|at| at.elapsed() >= HEARTBEAT) {
            if let Err(error) = protocol::write(&mut stream, &Message::Heartbeat(sequence)) {
                return format!("control connection failed: {error}");
            }
            sequence += 1;
            sent = Some(Instant::now());
        }
        match receiver.poll(&mut stream) {
            Ok(Some(Message::Heartbeat(_))) => heard = Instant::now(),
            Ok(Some(Message::Bye)) => return "the store closed the session".into(),
            Ok(Some(Message::Error { code, message })) => {
                return format!("the store reported {}: {message}", code.name());
            }
            Ok(Some(_)) => return "the store sent an unexpected control message".into(),
            Ok(None) if heard.elapsed() > HEARTBEAT_TIMEOUT => {
                return format!(
                    "no heartbeat from the store for {} ms",
                    heard.elapsed().as_millis()
                );
            }
            Ok(None) => {}
            Err(error) => return format!("control connection failed: {error}"),
        }
    }
}

/// Check a `HELLO_OK` against the request. Returns the store's READ depth and the READ size.
fn validate(ok: &HelloOk, tables: &[TableLayout], lanes: u8, mtu: u32) -> std::result::Result<(u8, usize), String> {
    if ok.abi != STORE_ABI {
        return Err(format!("the store describes its planes with ABI {}; this build reads ABI {STORE_ABI}", ok.abi));
    }
    if ok.lanes == 0 || ok.lanes > lanes {
        return Err(format!("the store confirmed {} lanes for a request of {lanes}", ok.lanes));
    }
    if ok.depth == 0 || ok.max_read_bytes == 0 {
        return Err("the store accepts no RDMA READs".into());
    }
    if !valid_mtu(ok.mtu) || ok.mtu > mtu {
        return Err(format!("the store selected path MTU {} for a port MTU of {mtu}", ok.mtu));
    }
    if ok.tables.len() != tables.len() {
        return Err(format!(
            "plane_layout_mismatch: the store returned {} tables for {} requested",
            ok.tables.len(),
            tables.len()
        ));
    }
    for (remote, local) in ok.tables.iter().zip(tables) {
        if remote.id != local.id
            || remote.planes.iter().zip(&local.planes).any(|(remote, local)| {
                remote.row_bytes != local.row_bytes
                    || remote.nbytes != local.nbytes
                    || remote.address.checked_add(remote.nbytes).is_none()
            })
        {
            return Err(format!("plane_layout_mismatch: table {} differs from this core's catalog", local.id));
        }
    }
    Ok((ok.depth, ok.max_read_bytes.min(MAX_READ) as usize))
}

fn refused(code: protocol::Code, message: &str) -> Failure {
    let reason = format!("the store refused this session ({}): {message}", code.name());
    if code.retryable() {
        Failure::Transient(reason)
    } else {
        Failure::Fatal(reason)
    }
}

/// One connection attempt: `HELLO`, validation, queue-pair exchange, and RTS on every lane.
fn establish(inner: &Inner) -> std::result::Result<(TcpStream, Link), Failure> {
    inner
        .device
        .refresh()
        .map_err(|error| Failure::Transient(format!("local RoCE interface: {error}")))?;
    let mut stream = TcpStream::connect_timeout(&inner.address, TIMEOUT)
        .map_err(|error| Failure::Transient(format!("connect to {}: {error}", inner.address)))?;
    stream
        .set_nodelay(true)
        .and_then(|()| stream.set_read_timeout(Some(TIMEOUT)))
        .and_then(|()| stream.set_write_timeout(Some(TIMEOUT)))
        .map_err(|error| Failure::Transient(format!("configure the control connection: {error}")))?;
    let lanes = session_lanes(inner.tables.len());
    let hello = Hello {
        identity: inner.connect.identity,
        rank: inner.connect.rank,
        world: inner.connect.world,
        lanes,
        mtu: inner.mtu,
        tables: inner.tables.clone(),
    };
    protocol::write(&mut stream, &Message::Hello(hello)).map_err(|e| failure("send HELLO", e))?;
    let ok = match protocol::read(&mut stream).map_err(|e| failure("read HELLO_OK", e))? {
        Message::HelloOk(ok) => ok,
        Message::Error { code, message } => return Err(refused(code, &message)),
        Message::HelloOkVersion(version) => {
            return Err(Failure::Fatal(format!(
                "the store speaks control protocol version {version}; this build speaks version {VERSION}"
            )));
        }
        _ => return Err(Failure::Fatal("the store answered HELLO with an unexpected message".into())),
    };
    let (depth, max_read) =
        validate(&ok, &inner.tables, lanes, inner.mtu).map_err(Failure::Fatal)?;
    let depth = depth.min(inner.device.limits().initiator_depth);
    let mut created = Vec::with_capacity(usize::from(ok.lanes));
    for _ in 0..ok.lanes {
        created.push(
            Lane::new(&inner.device, Role::Requester, depth)
                .map_err(|error| Failure::Transient(format!("create a queue pair: {error}")))?,
        );
    }
    let local = created.iter().map(Lane::local).collect();
    protocol::write(&mut stream, &Message::QpExchange(local))
        .map_err(|e| failure("send the queue-pair exchange", e))?;
    let peers = match protocol::read(&mut stream).map_err(|e| failure("read the queue-pair exchange", e))? {
        Message::QpExchange(peers) if peers.len() == created.len() => peers,
        Message::Error { code, message } => return Err(refused(code, &message)),
        _ => {
            return Err(Failure::Fatal(
                "the store answered the queue-pair exchange with an unexpected message".into(),
            ));
        }
    };
    for (lane, peer) in created.iter_mut().zip(&peers) {
        lane.connect(peer, ok.mtu, depth)
            .map_err(|error| Failure::Transient(format!("connect a queue pair: {error}")))?;
    }
    Ok((
        stream,
        Link {
            lanes: created.into_iter().map(Mutex::new).collect(),
            tables: ok.tables,
            max_read,
        },
    ))
}

/// Reads one table's row-cache misses from the store.
pub(crate) struct Reader {
    session: Arc<Session>,
    table: usize,
    resident_scales: Option<Resident>,
    /// Registration of the row cache's miss workspace, the only destination of READs.
    region: Option<Region>,
    reads: Vec<plan::Read>,
    stats: Arc<Stats>,
}

impl Reader {
    pub(crate) fn new(
        session: Arc<Session>,
        table: usize,
        resident_scales: Option<Resident>,
        stats: Arc<Stats>,
    ) -> Self {
        Self {
            session,
            table,
            resident_scales,
            region: None,
            reads: Vec::new(),
            stats,
        }
    }

    /// Register the row cache's miss workspace. The cache allocates and touches it before
    /// sizing and declares this reader first, so the registration is released before the
    /// workspace is freed.
    pub(crate) fn register(&mut self, workspace: &mut [u8]) -> Result<()> {
        // SAFETY: the workspace outlives this reader's registration, as documented above.
        let region = unsafe {
            Region::register(
                &self.session.inner.device,
                workspace.as_mut_ptr(),
                workspace.len(),
                ffi::ibv_access_flags::IBV_ACCESS_LOCAL_WRITE.0,
            )
        }
        .map_err(|error| {
            format!(
                "register the {}-byte Engram miss workspace for RDMA: {error}; the locked-memory limit (ulimit -l) must cover every table's miss workspace",
                workspace.len()
            )
        })?;
        self.region = Some(region);
        Ok(())
    }

    pub(crate) fn gather(&mut self, planes: &[Plane; 2], ids: &[i64], output: &mut [u8]) -> Result<()> {
        let region = self
            .region
            .as_ref()
            .ok_or("Engram store reader has no registered miss workspace")?;
        let start = (output.as_ptr() as u64)
            .checked_sub(region.address())
            .filter(|offset| offset + output.len() as u64 <= region.len() as u64)
            .ok_or("Engram miss output lies outside its registered workspace")? as usize;
        let link = self.session.link()?;
        let remote = link
            .tables
            .get(self.table)
            .ok_or("Engram store link lacks this table")?;
        let [weights, scales] = planes.map(|plane| plane.row_bytes);
        let count = ids.len();
        self.reads.clear();
        let weight_plane = plan::Plane {
            row_bytes: weights,
            rkey: remote.planes[0].rkey,
            remote: remote.planes[0].address,
            local: start,
        };
        if let Some(resident) = &self.resident_scales {
            reader::gather_resident(resident, scales, ids, &mut output[count * weights..]);
            plan::plan(ids, &[weight_plane], link.max_read, &mut self.reads)?;
        } else {
            let scale_plane = plan::Plane {
                row_bytes: scales,
                rkey: remote.planes[1].rkey,
                remote: remote.planes[1].address,
                local: start + count * weights,
            };
            plan::plan(ids, &[weight_plane, scale_plane], link.max_read, &mut self.reads)?;
        }
        execute(&self.session.inner, &link, self.table, &self.reads, region, &self.stats)
    }
}

/// Spin on an idle completion queue, yielding the CPU after [`SPIN`] empty polls.
fn idle(empty: &mut u32, progressed: bool) {
    if progressed {
        *empty = 0;
    } else if *empty >= SPIN {
        *empty = 0;
        thread::yield_now();
    } else {
        *empty += 1;
        std::hint::spin_loop();
    }
}

/// One lane per table of a session, at most [`LANES`]: [`execute`] reads each table on one
/// lane, so a further lane would carry no READ.
fn session_lanes(tables: usize) -> u8 {
    u8::try_from(tables).map_or(LANES, |tables| tables.clamp(1, LANES))
}

/// Post `reads` on the table's lane within its confirmed depth and poll them to completion on
/// the calling worker thread. On any failure the lane is moved to ERR and drained, so no READ
/// can write the workspace after this returns, and the link is withdrawn.
fn execute(
    inner: &Inner,
    link: &Arc<Link>,
    table: usize,
    reads: &[plan::Read],
    region: &Region,
    stats: &Stats,
) -> Result<()> {
    let begin = Instant::now();
    let deadline = begin + TIMEOUT;
    // A session has a lane per table up to LANES; workers mapped to one lane take turns.
    let mut lane = lock(&link.lanes[table % link.lanes.len()]);
    let (base, lkey) = (region.address(), region.lkey());
    let mut posted = 0;
    let mut failure = None;
    let mut empty = 0;
    while failure.is_none() && (posted < reads.len() || lane.outstanding() > 0) {
        let take = lane.credit().min(reads.len() - posted);
        if take > 0 {
            let (count, error) = lane.post(&reads[posted..posted + take], base, lkey);
            posted += count;
            if let Some(error) = error {
                failure = Some(Failure::Transient(format!("post RDMA READ: {error}")));
            }
        }
        match lane.poll() {
            Ok((count, error)) => {
                failure = failure.or(error);
                idle(&mut empty, count > 0);
            }
            Err(error) => failure = Some(Failure::Fatal(format!("poll RDMA completions: {error}"))),
        }
        if failure.is_none() && Instant::now() >= deadline {
            failure = Some(Failure::Transient(format!(
                "Engram store READs did not complete within {} ms",
                TIMEOUT.as_millis()
            )));
        }
    }
    if failure.is_some() && lane.outstanding() > 0 {
        // ERR flushes every posted READ; one that neither completes nor flushes may still
        // write the miss workspace, so the layer cannot continue.
        let flushed = lane.fail().is_ok() && {
            let deadline = Instant::now() + FLUSH;
            while lane.outstanding() > 0 && Instant::now() < deadline {
                let count = lane.poll().map_or(0, |(count, _)| count);
                idle(&mut empty, count > 0);
            }
            lane.outstanding() == 0
        };
        if !flushed {
            failure = Some(Failure::Fatal(format!(
                "{} READs neither completed nor flushed; the miss workspace may still be written",
                lane.outstanding()
            )));
        }
    }
    stats.fabric_reads.fetch_add(posted as u64, Ordering::Relaxed);
    stats.fabric_bytes.fetch_add(
        reads[..posted].iter().map(|read| u64::from(read.nbytes)).sum::<u64>(),
        Ordering::Relaxed,
    );
    stats
        .fabric_wait_ns
        .fetch_add(begin.elapsed().as_nanos().min(u64::MAX as u128) as u64, Ordering::Relaxed);
    match failure {
        None => Ok(()),
        Some(Failure::Transient(reason)) => {
            inner.withdraw(link, reason.clone());
            Err(unavailable(format!("embedding table store read failed: {reason}")))
        }
        Some(Failure::Fatal(reason)) => {
            inner.withdraw(link, reason.clone());
            inner.connect.status.fail(reason.clone());
            Err(format!("embedding table store read failed: {reason}").into())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engram::fabric::protocol::RemotePlane;

    fn layouts() -> Vec<TableLayout> {
        vec![TableLayout {
            id: 0,
            planes: [
                PlaneLayout { row_bytes: 256, nbytes: 256 * 64 },
                PlaneLayout { row_bytes: 8, nbytes: 8 * 64 },
            ],
        }]
    }

    fn answer() -> HelloOk {
        HelloOk {
            abi: STORE_ABI,
            mtu: 1024,
            max_read_bytes: 4 << 20,
            lanes: 2,
            depth: 16,
            tables: vec![RemoteTable {
                id: 0,
                planes: [
                    RemotePlane { rkey: 1, address: 0x1000, nbytes: 256 * 64, row_bytes: 256 },
                    RemotePlane { rkey: 2, address: 0x9000, nbytes: 8 * 64, row_bytes: 8 },
                ],
            }],
        }
    }

    #[test]
    fn hello_ok_must_match_the_requested_catalog_and_limits() {
        assert_eq!(validate(&answer(), &layouts(), 4, 4096).unwrap(), (16, MAX_READ as usize));
        let cases: [fn(&mut HelloOk); 8] = [
            |ok| ok.abi += 1,
            |ok| ok.lanes = 5,
            |ok| ok.depth = 0,
            |ok| ok.mtu = 1500,
            |ok| ok.tables.clear(),
            |ok| ok.tables[0].planes[0].nbytes -= 256,
            |ok| ok.tables[0].planes[1].row_bytes = 10,
            |ok| ok.tables[0].planes[0].address = u64::MAX,
        ];
        for (index, change) in cases.into_iter().enumerate() {
            let mut ok = answer();
            change(&mut ok);
            assert!(validate(&ok, &layouts(), 4, 4096).is_err(), "case {index}");
        }
        assert!(validate(&answer(), &layouts(), 4, 512).is_err());
    }

    #[test]
    fn a_session_requests_one_lane_per_table_up_to_the_bound() {
        assert_eq!([0, 1, 2, 4, 5, 300].map(session_lanes), [1, 1, 2, 4, 4, 4]);
    }
}
