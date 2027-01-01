/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Same-user descriptor exchange for immutable resident table planes.

use std::{
    fs::{self, File, OpenOptions},
    io,
    os::{
        fd::{AsRawFd, FromRawFd, OwnedFd},
        unix::{
            ffi::OsStrExt,
            fs::{DirBuilderExt, FileTypeExt, MetadataExt, OpenOptionsExt},
            net::{UnixListener, UnixStream},
        },
    },
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use blake2::{Blake2b512, Digest};

use super::Plane;

const POPULATION_WAIT: Duration = Duration::from_secs(300);
const RETRY_DELAY: Duration = Duration::from_millis(50);
const DISCOVERY_TIMEOUT: Duration = Duration::from_secs(5);
const PEER_TIMEOUT: Duration = Duration::from_millis(500);
// Upper bound on a single poll() wait so discovery keeps checking cancellation.
const POLL_SLICE: Duration = Duration::from_millis(100);
const PLANE_KEY_BYTES: usize = 16;
// Separators, hexadecimal plane key, PID, timestamp, publish sequence, and
// the socket extension.
const MAX_SOCKET_SUFFIX: usize =
    1 + 2 * PLANE_KEY_BYTES + 1 + 8 + 1 + 16 + 1 + 4 + ".sock".len();
// Breaks socket-name ties after a backward wall-clock step. Wrapping would
// require a process to publish 65,536 planes at an identical nanosecond.
static SOCKET_SEQUENCE: AtomicU64 = AtomicU64::new(0);

#[derive(Clone)]
pub(crate) struct SharedResident {
    directory: PathBuf,
    core_digest: [u8; 32],
}

fn private_directory(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    // SAFETY: geteuid has no arguments or preconditions.
    let uid = unsafe { libc::geteuid() };
    if !metadata.is_dir() || metadata.uid() != uid || metadata.mode() & 0o777 != 0o700 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "shared embedding directory must be owned by the serving user with mode 0700: {}",
                path.display(),
            ),
        ));
    }
    Ok(())
}

impl SharedResident {
    pub(crate) fn new(directory: &Path, core_digest: [u8; 32]) -> io::Result<Self> {
        private_directory(directory)?;
        let directory = directory.canonicalize()?;
        // SAFETY: Zero initializes sockaddr_un, including the pathname terminator.
        let address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
        let max_directory = address.sun_path.len() - 1 - MAX_SOCKET_SUFFIX;
        if directory.as_os_str().as_bytes().len() > max_directory {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "canonical shared embedding directory exceeds the {max_directory}-byte Unix socket path budget: {}",
                    directory.display()
                ),
            ));
        }
        Ok(Self {
            directory,
            core_digest,
        })
    }

    pub(super) fn plane(
        &self,
        files: &[Arc<File>],
        plane: &Plane,
        cancel: Option<&AtomicBool>,
    ) -> io::Result<PlaneDirectory> {
        let mut digest = Blake2b512::new();
        digest.update(b"flare-resident-embedding-v1");
        digest.update(self.core_digest);
        digest.update((plane.nbytes as u64).to_le_bytes());
        digest.update((plane.row_bytes as u64).to_le_bytes());
        for segment in &plane.segments {
            let metadata = files
                .get(segment.file)
                .ok_or_else(|| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        "embedding plane references an unknown file",
                    )
                })?
                .metadata()?;
            for value in [
                metadata.dev(),
                metadata.ino(),
                segment.offset,
                segment.nbytes as u64,
            ] {
                digest.update(value.to_le_bytes());
            }
        }
        let key: String = digest.finalize()[..PLANE_KEY_BYTES]
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        PlaneDirectory::lock(self.directory.join(key), cancel)
    }
}

pub(super) struct PlaneDirectory {
    path: PathBuf,
    _lock: File,
}

impl PlaneDirectory {
    #[cfg(test)]
    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    #[cfg(test)]
    fn duplicate_for_test(&self) -> io::Result<Self> {
        Ok(Self {
            path: self.path.clone(),
            _lock: self._lock.try_clone()?,
        })
    }

    fn lock(path: PathBuf, cancel: Option<&AtomicBool>) -> io::Result<Self> {
        match fs::DirBuilder::new().mode(0o700).create(&path) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
        private_directory(&path)?;
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path.join("lock"))?;
        wait_for_plane_lock(&lock, Instant::now() + POPULATION_WAIT, cancel)?;
        Ok(Self { path, _lock: lock })
    }

    pub(super) fn discover(&self, cancel: Option<&AtomicBool>) -> io::Result<Option<File>> {
        let deadline = Instant::now() + DISCOVERY_TIMEOUT;
        let mut paths = Vec::new();
        for entry in fs::read_dir(&self.path)? {
            let entry = entry?;
            let path = entry.path();
            if !path.extension().is_some_and(|ext| ext == "sock") {
                continue;
            }
            match entry.file_type() {
                Ok(kind) if kind.is_socket() => {
                    // Prefer the newest sockets: during a rolling restart the
                    // most recently published endpoint belongs to a freshly
                    // started replica, and when several endpoints are
                    // simultaneously ready the newest is served first.
                    let mtime = entry.metadata().and_then(|m| m.modified()).ok();
                    paths.push((mtime, path));
                }
                Ok(_) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        paths.sort_unstable_by(|(left_mtime, left), (right_mtime, right)| {
            right_mtime.cmp(left_mtime).then_with(|| left.cmp(right))
        });

        // One unresolved pool: candidates become pending once connected, and
        // transiently unreachable ones are re-probed on a fixed cadence while
        // the poll runs, so a wedged pending peer never prevents a recovered
        // publisher from being reached.
        let mut waiting: Vec<PathBuf> = paths.drain(..).map(|(_, path)| path).collect();
        let mut pending: Vec<(PathBuf, UnixStream)> = Vec::new();
        // Throttle reconnect attempts so an endpoint that accepts and closes
        // without publishing cannot drive an unbounded connect/receive cycle
        // while other peers keep the poll loop occupied.
        let mut next_connect = Instant::now();
        loop {
            check_cancelled(cancel)?;
            if !waiting.is_empty() && Instant::now() >= next_connect {
                let queue = std::mem::take(&mut waiting);
                let mut index = 0;
                while index < queue.len() {
                    check_cancelled(cancel)?;
                    if Instant::now() >= deadline {
                        return Err(discovery_timeout(
                            pending
                                .iter()
                                .map(|(path, _)| path)
                                .chain(queue[index..].iter())
                                .chain(waiting.iter())
                                .collect::<Vec<_>>(),
                        ));
                    }
                    let path = &queue[index];
                    match connect_nonblocking(path) {
                        Ok(stream) => {
                            check_peer_uid(&stream)?;
                            pending.push((path.clone(), stream));
                        }
                        Err(error) if error.kind() == io::ErrorKind::ConnectionRefused => {
                            // The lock excludes another loader replacing this directory entry.
                            match fs::remove_file(path) {
                                Ok(()) => {}
                                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                                Err(error) => return Err(error),
                            }
                        }
                        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                        Err(error) if peer_unavailable(&error) => waiting.push(path.clone()),
                        Err(error) => return Err(error),
                    }
                    index += 1;
                }
                next_connect = Instant::now() + RETRY_DELAY;
            }
            if pending.is_empty() {
                if waiting.is_empty() {
                    return Ok(None);
                }
                // A disconnect can race with shutdown. Recheck unresolved
                // endpoints, but never populate while one may still own the
                // table.
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    return Err(discovery_timeout(&waiting));
                }
                let until_connect = next_connect.saturating_duration_since(Instant::now());
                thread::sleep(until_connect.min(remaining).max(Duration::from_millis(1)));
                continue;
            }
            // One poll() over the whole connected set: readiness is delivered
            // by the kernel instead of searched for one peer timeout at a
            // time. The slice also bounds how long a recovered endpoint in
            // the waiting pool waits before its next throttled connect.
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(discovery_timeout(
                    waiting
                        .iter()
                        .chain(pending.iter().map(|(path, _)| path))
                        .collect::<Vec<_>>(),
                ));
            }
            let until_connect = if waiting.is_empty() {
                POLL_SLICE
            } else {
                next_connect.saturating_duration_since(Instant::now())
            };
            let slice = remaining.min(POLL_SLICE).min(until_connect);
            if slice.is_zero() {
                continue;
            }
            let mut descriptors: Vec<libc::pollfd> = pending
                .iter()
                .map(|(_, stream)| libc::pollfd {
                    fd: stream.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                })
                .collect();
            // SAFETY: Each descriptor belongs to a live socket in the
            // same vector order passed to poll.
            let ready = unsafe {
                libc::poll(
                    descriptors.as_mut_ptr(),
                    descriptors.len() as libc::nfds_t,
                    slice.as_millis().max(1) as libc::c_int,
                )
            };
            if ready < 0 {
                let error = io::Error::last_os_error();
                if error.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(error);
            }
            let mut survivors = Vec::with_capacity(pending.len());
            for ((path, stream), descriptor) in pending.into_iter().zip(descriptors) {
                if descriptor.revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) == 0 {
                    survivors.push((path, stream));
                    continue;
                }
                // Readiness was delivered by poll; bound the descriptor receive
                // by both PEER_TIMEOUT and the overall discovery deadline so
                // repeated EINTR cannot outlive either budget or ignore cancel.
                stream.set_nonblocking(false)?;
                let receive_deadline = deadline.min(Instant::now() + PEER_TIMEOUT);
                match receive_descriptor(&stream, receive_deadline, cancel) {
                    Ok(Some(file)) => return Ok(Some(file)),
                    Ok(None) => waiting.push(path),
                    Err(error) if peer_unavailable(&error) => waiting.push(path),
                    Err(error) => return Err(error),
                }
            }
            pending = survivors;
        }
    }

    pub(super) fn publish(&self, file: &File) -> io::Result<Publication> {
        let file = file.try_clone()?;
        let timestamp = u64::try_from(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_err(io::Error::other)?
                .as_nanos(),
        )
        .map_err(io::Error::other)?;
        let path = self.path.join(format!(
            "{:x}-{timestamp:x}-{:x}.sock",
            std::process::id(),
            SOCKET_SEQUENCE.fetch_add(1, Ordering::Relaxed) & 0xFFFF,
        ));
        let (wake, stop) = UnixStream::pair()?;
        let listener = UnixListener::bind(&path)?;
        if let Err(error) = listener.set_nonblocking(true) {
            let _ = fs::remove_file(&path);
            return Err(error);
        }
        let listener = Arc::new(listener);
        let worker_listener = Arc::clone(&listener);
        let worker = thread::Builder::new()
            .name("flare-embedding-share".into())
            .spawn(move || {
                if let Err(error) = serve_descriptors(&worker_listener, stop, file, |listener| {
                    listener.accept().map(|(stream, _)| stream)
                }) {
                    eprintln!("embedding descriptor listener stopped: {error}");
                }
            });
        match worker {
            Ok(worker) => Ok(Publication {
                path,
                wake,
                _listener: listener,
                worker: Some(worker),
            }),
            Err(error) => {
                let _ = fs::remove_file(&path);
                Err(error)
            }
        }
    }
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> io::Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err(io::Error::new(
            io::ErrorKind::Interrupted,
            super::reader::LOAD_CANCELLED,
        ));
    }
    Ok(())
}

fn wait_for_plane_lock(
    lock: &File,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> io::Result<()> {
    loop {
        check_cancelled(cancel)?;
        // SAFETY: File owns the live descriptor for the lock file.
        if unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if !matches!(
            error.kind(),
            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
        ) {
            return Err(error);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "timed out waiting for shared embedding plane population lock",
            ));
        }
        thread::sleep(remaining.min(RETRY_DELAY));
    }
}

fn discovery_timeout<'a>(paths: impl IntoIterator<Item = &'a PathBuf>) -> io::Error {
    let endpoints = paths
        .into_iter()
        .map(|path| path.display().to_string())
        .collect::<Vec<_>>();
    io::Error::new(
        io::ErrorKind::TimedOut,
        format!(
            "embedding descriptor discovery timed out for {}",
            endpoints.join(", ")
        ),
    )
}

fn peer_unavailable(error: &io::Error) -> bool {
    matches!(
        error.kind(),
        io::ErrorKind::WouldBlock
            | io::ErrorKind::TimedOut
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::Interrupted
    ) || error.raw_os_error() == Some(libc::EINPROGRESS)
}

fn connect_nonblocking(path: &Path) -> io::Result<UnixStream> {
    let path = path.as_os_str().as_bytes();
    // SAFETY: Zero initializes sockaddr_un, including the pathname terminator.
    let mut address: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if path.len() >= address.sun_path.len() || path.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid embedding descriptor socket path",
        ));
    }
    address.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (out, &byte) in address.sun_path.iter_mut().zip(path) {
        *out = byte as libc::c_char;
    }
    // SAFETY: socket returns a new file descriptor on success.
    let fd = unsafe {
        libc::socket(
            libc::AF_UNIX,
            libc::SOCK_STREAM | libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            0,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: Ownership transfers from the successful socket call.
    let fd = unsafe { OwnedFd::from_raw_fd(fd) };
    // SAFETY: address lives for the call and is a complete Linux Unix socket address.
    if unsafe {
        libc::connect(
            fd.as_raw_fd(),
            (&address as *const libc::sockaddr_un).cast(),
            size_of::<libc::sockaddr_un>() as libc::socklen_t,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(UnixStream::from(fd))
}

fn check_peer_uid(socket: &UnixStream) -> io::Result<()> {
    // SAFETY: Zero initializes the kernel's output structure.
    let mut credential: libc::ucred = unsafe { std::mem::zeroed() };
    let mut size = size_of::<libc::ucred>() as libc::socklen_t;
    // SAFETY: Both output pointers are writable and size describes credential.
    if unsafe {
        libc::getsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut credential as *mut libc::ucred).cast(),
            &mut size,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: geteuid has no arguments or preconditions.
    let uid = unsafe { libc::geteuid() };
    if size as usize != size_of::<libc::ucred>() || credential.uid != uid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "embedding descriptor peer must have the serving UID",
        ));
    }
    Ok(())
}

fn serve_descriptors(
    listener: &UnixListener,
    stop: UnixStream,
    file: File,
    mut accept: impl FnMut(&UnixListener) -> io::Result<UnixStream>,
) -> io::Result<()> {
    let mut descriptors = [
        libc::pollfd {
            fd: stop.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: listener.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    loop {
        // SAFETY: Both descriptors belong to live sockets and the array has two elements.
        if unsafe { libc::poll(descriptors.as_mut_ptr(), 2, -1) } < 0 {
            let error = io::Error::last_os_error();
            if error.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if error.kind() == io::ErrorKind::OutOfMemory {
                // Transient kernel pressure must not tear down the publisher
                // while the listener can still hand out descriptors.
                if publication_stopped(&mut descriptors[0])? {
                    return Ok(());
                }
                continue;
            }
            return Err(error);
        }
        if descriptors[0].revents != 0 {
            return Ok(());
        }
        if descriptors[1].revents & libc::POLLIN == 0 {
            // An error or spurious poll wakeup is not fatal: the listener may
            // still serve. Back off via the stop poll and keep the endpoint.
            if publication_stopped(&mut descriptors[0])? {
                return Ok(());
            }
            continue;
        }
        let socket = match accept(listener) {
            Ok(socket) => socket,
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::Interrupted | io::ErrorKind::WouldBlock
                ) =>
            {
                continue;
            }
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::ECONNABORTED | libc::EPROTO)
                ) =>
            {
                // The peer vanished mid-queue; keep serving later peers.
                continue;
            }
            Err(error)
                if matches!(
                    error.raw_os_error(),
                    Some(libc::EMFILE | libc::ENFILE | libc::ENOBUFS | libc::ENOMEM)
                ) =>
            {
                if publication_stopped(&mut descriptors[0])? {
                    return Ok(());
                }
                continue;
            }
            Err(error) => return Err(error),
        };
        if check_peer_uid(&socket).is_ok() {
            if let Err(error) = send_descriptor(&socket, &file) {
                // One peer's handshake failure must not tear down the
                // publisher: that peer re-probes on its own retry clock.
                eprintln!("embedding descriptor send failed: {error}");
            }
        }
    }
}

fn publication_stopped(stop: &mut libc::pollfd) -> io::Result<bool> {
    // SAFETY: Stop refers to a live socket, and poll writes to one pollfd.
    let result = unsafe { libc::poll(stop, 1, RETRY_DELAY.as_millis() as libc::c_int) };
    if result < 0 {
        let error = io::Error::last_os_error();
        if error.kind() != io::ErrorKind::Interrupted {
            return Err(error);
        }
    }
    Ok(result > 0)
}

pub(super) struct Publication {
    path: PathBuf,
    wake: UnixStream,
    // Preserve the live endpoint if its worker exits while the table is mapped.
    _listener: Arc<UnixListener>,
    worker: Option<JoinHandle<()>>,
}

impl Drop for Publication {
    fn drop(&mut self) {
        let _ = self.wake.shutdown(std::net::Shutdown::Both);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
        let _ = fs::remove_file(&self.path);
    }
}

const DESCRIPTOR_BYTES: u32 = size_of::<libc::c_int>() as u32;
const CONTROL_BYTES: usize = unsafe { libc::CMSG_SPACE(DESCRIPTOR_BYTES) } as usize;
type Control = [usize; CONTROL_BYTES.div_ceil(size_of::<usize>())];

fn message(byte: &mut u8, iov: &mut libc::iovec, control: &mut Control) -> libc::msghdr {
    *iov = libc::iovec {
        iov_base: std::ptr::from_mut(byte).cast(),
        iov_len: 1,
    };
    // SAFETY: All members accept zero; nonempty buffers are set below.
    let mut message: libc::msghdr = unsafe { std::mem::zeroed() };
    message.msg_iov = iov;
    message.msg_iovlen = 1;
    message.msg_control = control.as_mut_ptr().cast();
    message.msg_controllen = CONTROL_BYTES;
    message
}

fn send_descriptor(socket: &UnixStream, file: &File) -> io::Result<()> {
    // Bounded blocking send: a momentarily full peer queue waits for room
    // instead of dropping the handshake, and a peer that never reads cannot
    // wedge the serve loop for longer than the peer timeout.
    let timeout = libc::timeval {
        tv_sec: PEER_TIMEOUT.as_secs() as libc::time_t,
        tv_usec: PEER_TIMEOUT.subsec_micros() as libc::suseconds_t,
    };
    // SAFETY: SO_SNDTIMEO on a live socket with a correctly sized timeval.
    if unsafe {
        libc::setsockopt(
            socket.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_SNDTIMEO,
            std::ptr::from_ref(&timeout).cast(),
            size_of::<libc::timeval>() as libc::socklen_t,
        )
    } != 0
    {
        return Err(io::Error::last_os_error());
    }
    let (mut byte, mut control) = (0, Control::default());
    let mut iov = libc::iovec {
        iov_base: std::ptr::null_mut(),
        iov_len: 0,
    };
    let message = message(&mut byte, &mut iov, &mut control);
    loop {
        // SAFETY: The aligned control buffer has CMSG_SPACE bytes for one descriptor.
        let count = unsafe {
            let header = libc::CMSG_FIRSTHDR(&message);
            (*header).cmsg_len = libc::CMSG_LEN(DESCRIPTOR_BYTES) as usize;
            (*header).cmsg_level = libc::SOL_SOCKET;
            (*header).cmsg_type = libc::SCM_RIGHTS;
            libc::CMSG_DATA(header)
                .cast::<libc::c_int>()
                .write_unaligned(file.as_raw_fd());
            libc::sendmsg(socket.as_raw_fd(), &message, libc::MSG_NOSIGNAL)
        };
        if count == 1 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(error);
    }
}

fn receive_descriptor(
    socket: &UnixStream,
    deadline: Instant,
    cancel: Option<&AtomicBool>,
) -> io::Result<Option<File>> {
    let (mut byte, mut control) = (0, Control::default());
    let mut iov = libc::iovec {
        iov_base: std::ptr::null_mut(),
        iov_len: 0,
    };
    let mut hdr = message(&mut byte, &mut iov, &mut control);
    let count = loop {
        check_cancelled(cancel)?;
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return Err(io::Error::from(io::ErrorKind::TimedOut));
        }
        // Shrink SO_RCVTIMEO on every attempt so repeated EINTR cannot extend
        // blocking past `deadline`. Keep at least 1 us because a zero timeval
        // disables SO_RCVTIMEO on Linux.
        socket.set_read_timeout(Some(remaining.max(Duration::from_micros(1))))?;
        // SAFETY: hdr points to the live iovec and aligned control buffer.
        let count =
            unsafe { libc::recvmsg(socket.as_raw_fd(), &mut hdr, libc::MSG_CMSG_CLOEXEC) };
        if count >= 0 {
            break count;
        }
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            control = Control::default();
            hdr = message(&mut byte, &mut iov, &mut control);
            continue;
        }
        return Err(error);
    };
    if count == 0 {
        return Ok(None);
    }
    let mut files = Vec::new();
    // SAFETY: The kernel initialized the returned ancillary headers and their descriptor arrays.
    unsafe {
        let mut header = libc::CMSG_FIRSTHDR(&hdr);
        while let Some(item) = header.as_ref() {
            if item.cmsg_level == libc::SOL_SOCKET && item.cmsg_type == libc::SCM_RIGHTS {
                let descriptors = item.cmsg_len.saturating_sub(libc::CMSG_LEN(0) as usize)
                    / size_of::<libc::c_int>();
                for index in 0..descriptors {
                    let fd = libc::CMSG_DATA(header)
                        .cast::<libc::c_int>()
                        .add(index)
                        .read_unaligned();
                    files.push(File::from_raw_fd(fd));
                }
            }
            header = libc::CMSG_NXTHDR(&hdr, header);
        }
    }
    if hdr.msg_flags & libc::MSG_CTRUNC != 0 || files.len() != 1 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "expected one embedding table descriptor",
        ));
    }
    Ok(files.pop())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Plane directory that cleans itself up even when an assertion panics.
    struct WedgeRoot(PathBuf);

    impl WedgeRoot {
        fn new(label: &str) -> Self {
            Self(std::env::temp_dir().join(format!(
                "flare-wedge-{}-{}-{:x}",
                std::process::id(),
                label,
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            )))
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for WedgeRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn publisher_recovers_after_fd_exhaustion() {
        use std::os::linux::net::SocketAddrExt;

        let name = format!("flare-fd-retry-test-{}", std::process::id());
        let addr = std::os::unix::net::SocketAddr::from_abstract_name(name).unwrap();
        let listener = UnixListener::bind_addr(&addr).unwrap();
        listener.set_nonblocking(true).unwrap();
        let (wake, stop) = UnixStream::pair().unwrap();
        let file = File::open("/dev/null").unwrap();

        let worker = thread::spawn(move || {
            let mut attempts = 0;
            serve_descriptors(&listener, stop, file, |listener| {
                attempts += 1;
                if attempts == 1 {
                    Err(io::Error::from_raw_os_error(libc::EMFILE))
                } else {
                    listener.accept().map(|(stream, _)| stream)
                }
            })
            .unwrap();
            attempts
        });

        let client = UnixStream::connect_addr(&addr).unwrap();
        client.set_read_timeout(Some(PEER_TIMEOUT)).unwrap();
        let received = receive_descriptor(&client, Instant::now() + PEER_TIMEOUT, None);
        drop(wake);
        assert!(worker.join().unwrap() >= 2);
        assert!(received.unwrap().is_some());
    }

    #[test]
    fn wedged_peers_cannot_starve_responsive_publisher() {
        let root = WedgeRoot::new("starvation");
        let directory = PlaneDirectory::lock(root.path().to_path_buf(), None).unwrap();

        // Bound listeners that never accept: each probe connects, submits its
        // request, and waits for a descriptor that never arrives. Concurrent
        // probing must let the responsive publisher win regardless.
        let wedged: Vec<UnixListener> = (0..32)
            .map(|index| {
                UnixListener::bind(directory.path().join(format!("wedge-{index:02}-0000.sock")))
                    .unwrap()
            })
            .collect();
        let responsive_path = directory.path().join("responsive-ffff.sock");
        let responsive = UnixListener::bind(&responsive_path).unwrap();
        responsive.set_nonblocking(true).unwrap();
        let served = thread::spawn(move || {
            // The deadline lets this worker exit if discovery failed, so a
            // failing test leaks nothing.
            let until = Instant::now() + Duration::from_secs(10);
            let mut answered = 0;
            while answered < 2 && Instant::now() < until {
                match responsive.accept() {
                    Ok((stream, _)) => {
                        send_descriptor(&stream, &File::open("/dev/null").unwrap()).unwrap();
                        answered += 1;
                        // Hold the descriptor open until the probe has received it.
                        thread::sleep(Duration::from_millis(250));
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("responsive accept failed: {error}"),
                }
            }
        });

        // The responsive socket is the newest, so it is preferred among
        // ready endpoints and answers immediately.
        let first = directory.discover(None);

        // Force the responsive publisher to look like the oldest endpoint:
        // readiness is delivered by one poll() over the whole connected set,
        // so it is still reached within its response latency. A sequential
        // probe loop would burn the five-second budget on the wedged field
        // and time out despite the available plane.
        let path = std::ffi::CString::new(responsive_path.to_str().unwrap()).unwrap();
        let stamps = [
            libc::timespec {
                tv_sec: 1_000_000_000,
                tv_nsec: 0,
            },
            libc::timespec {
                tv_sec: 1_000_000_000,
                tv_nsec: 0,
            },
        ];
        // SAFETY: The path is a valid C string and the array has two elements.
        assert_eq!(
            unsafe { libc::utimensat(libc::AT_FDCWD, path.as_ptr(), stamps.as_ptr(), 0) },
            0
        );
        let second_start = Instant::now();
        let second = directory.discover(None);

        drop(wedged);
        served.join().unwrap();

        let file = first
            .expect("responsive publisher answers")
            .expect("shared descriptor");
        assert!(file.metadata().is_ok());
        drop(file);
        let file = second
            .expect("concurrent probe reaches the responsive publisher")
            .expect("shared descriptor");
        assert!(file.metadata().is_ok());
        drop(file);
        assert!(second_start.elapsed() < Duration::from_secs(4));
    }

    #[test]
    fn transient_connect_failure_retries_while_a_peer_wedges() {
        let root = WedgeRoot::new("transient");
        let directory = PlaneDirectory::lock(root.path().to_path_buf(), None).unwrap();
        // Connected but silent: keeps the poll loop occupied for the whole
        // discovery window.
        let wedged = UnixListener::bind(directory.path().join("wedged-00.sock")).unwrap();

        // A publisher whose accept backlog is momentarily full: its first
        // connect attempt must fail transiently, and only endpoints that keep
        // re-probing while the wedged peer polls will ever reach it.
        let late_path = directory.path().join("late-00.sock");
        let late = UnixListener::bind(&late_path).unwrap();
        // SAFETY: Re-listening a freshly bound socket with backlog zero makes
        // the next connect report EAGAIN while one connection queues.
        assert_eq!(unsafe { libc::listen(late.as_raw_fd(), 0) }, 0);
        let filler = UnixStream::connect(&late_path).unwrap();
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let served = thread::spawn(move || {
            // The timeout lets this worker exit if discovery failed before
            // releasing the backlog, so a failing test leaks nothing.
            if go_rx.recv_timeout(Duration::from_secs(30)).is_err() {
                return;
            }
            thread::sleep(Duration::from_millis(400));
            let (queued, _) = late.accept().unwrap();
            drop(queued);
            let (stream, _) = late.accept().unwrap();
            send_descriptor(&stream, &File::open("/dev/null").unwrap()).unwrap();
            // Hold the descriptor open until the probe has received it.
            thread::sleep(Duration::from_millis(250));
        });

        // Run discovery on its own thread so the backlog release can be
        // anchored to when discovery actually began: the entry signal is sent
        // before the first connect attempt, and the backlog frees no earlier
        // than 600 ms later, so the first attempt necessarily saw a full
        // backlog regardless of test-thread scheduling.
        let probe_root = directory.duplicate_for_test().unwrap();
        let (entry_tx, entry_rx) = std::sync::mpsc::channel();
        let probe = thread::spawn(move || {
            let started = Instant::now();
            if entry_tx.send(started).is_err() {
                return (Err(io::Error::from(io::ErrorKind::BrokenPipe)), started.elapsed());
            }
            (probe_root.discover(None), started.elapsed())
        });
        entry_rx.recv().unwrap();
        thread::sleep(Duration::from_millis(200));
        go_tx.send(()).unwrap();
        let (result, elapsed) = probe.join().unwrap();
        served.join().unwrap();

        // A single-pass or pending-gated design would time out here instead
        // of recovering, and a discovery that never saw the full backlog
        // would finish before the release window.
        assert!(
            elapsed >= Duration::from_millis(500),
            "no transient wait: {elapsed:?}"
        );
        assert!(elapsed < Duration::from_secs(4), "retry stalled: {elapsed:?}");
        let file = result.expect("recovered publisher is retried while a peer wedges");
        let file = file.expect("shared descriptor");
        assert!(file.metadata().is_ok());
        drop(file);
        drop(filler);
        drop(wedged);
    }

    #[test]
    fn accept_and_close_peer_reconnects_are_throttled() {
        use std::sync::atomic::AtomicUsize;

        let root = WedgeRoot::new("closeloop");
        let directory = PlaneDirectory::lock(root.path().to_path_buf(), None).unwrap();
        // Keeps the poll loop occupied while the closer churns.
        let wedged = UnixListener::bind(directory.path().join("wedged-00.sock")).unwrap();

        let closer_connections = Arc::new(AtomicUsize::new(0));
        let closer_path = directory.path().join("closer-00.sock");
        let closer = UnixListener::bind(&closer_path).unwrap();
        closer.set_nonblocking(true).unwrap();
        let counted = Arc::clone(&closer_connections);
        let stop = Arc::new(AtomicBool::new(false));
        let closer_stop = Arc::clone(&stop);
        let closer_thread = thread::spawn(move || {
            while !closer_stop.load(Ordering::Relaxed) {
                match closer.accept() {
                    Ok((stream, _)) => {
                        counted.fetch_add(1, Ordering::Relaxed);
                        drop(stream);
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(error) => panic!("closer accept failed: {error}"),
                }
            }
        });

        // The responsive publisher answers only after enough closer
        // connections have accumulated to prove the retry loop kept cycling
        // through the waiting pool; the observer also releases it on a
        // deadline so discovery and the test terminate even under a
        // regression.
        let (go_tx, go_rx) = std::sync::mpsc::channel();
        let responsive_path = directory.path().join("responsive-ffff.sock");
        let responsive = UnixListener::bind(&responsive_path).unwrap();
        let served = thread::spawn(move || {
            // The timeout lets this worker exit if discovery failed first.
            if go_rx.recv_timeout(Duration::from_secs(30)).is_err() {
                return;
            }
            let (stream, _) = responsive.accept().unwrap();
            send_descriptor(&stream, &File::open("/dev/null").unwrap()).unwrap();
            // Hold the descriptor open until the probe has received it.
            thread::sleep(Duration::from_millis(250));
        });
        let observed_count = Arc::clone(&closer_connections);
        let observer_go = go_tx;
        let observer = thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(3);
            while Instant::now() < deadline && observed_count.load(Ordering::Relaxed) < 5 {
                thread::sleep(Duration::from_millis(10));
            }
            // Release the responsive publisher unconditionally so discovery
            // always terminates, but report at the release point whether the
            // counter gate actually fired or only the deadline safety valve.
            let exercised = observed_count.load(Ordering::Relaxed) >= 5;
            let _ = observer_go.send(());
            exercised
        });

        let result = directory.discover(None);
        stop.store(true, Ordering::Relaxed);
        let exercised = observer.join().unwrap();
        served.join().unwrap();
        closer_thread.join().unwrap();

        let file = result
            .expect("responsive publisher answers despite the closer")
            .expect("shared descriptor");
        assert!(file.metadata().is_ok());
        drop(file);
        let observed = closer_connections.load(Ordering::Relaxed);
        // The release must have been driven by counted reconnects, not the
        // safety-valve deadline, or the lower bound would prove nothing.
        assert!(
            exercised,
            "closer was not exercised before the release deadline: {observed}"
        );
        // The throttle caps reconnects at one attempt per endpoint per 50 ms
        // pass; an unthrottled loop would have logged thousands by now.
        assert!(observed >= 5, "closer was not exercised: {observed}");
        assert!(observed <= 60, "reconnect throttle broken: {observed}");
        drop(wedged);
    }

    #[test]
    fn oversized_socket_directory_is_rejected_at_startup() {
        let path = std::env::temp_dir().join(format!(
            "flare-socket-budget-{}-{}",
            std::process::id(),
            "x".repeat(64)
        ));
        fs::DirBuilder::new().mode(0o700).create(&path).unwrap();
        let result = SharedResident::new(&path, [0; 32]);
        fs::remove_dir(&path).unwrap();
        let error = result.err().unwrap();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(error.to_string().contains("Unix socket path budget"));
    }

    #[test]
    fn population_lock_times_out_and_can_be_reacquired() {
        // SAFETY: memfd_create receives a valid C string and returns an owned descriptor.
        let fd =
            unsafe { libc::memfd_create(c"flare-plane-lock-test".as_ptr(), libc::MFD_CLOEXEC) };
        assert!(fd >= 0);
        // SAFETY: Ownership transfers from the successful memfd_create call.
        let first = unsafe { File::from_raw_fd(fd) };
        let second = File::open(format!("/proc/self/fd/{fd}")).unwrap();
        wait_for_plane_lock(&first, Instant::now(), None).unwrap();
        let error = wait_for_plane_lock(&second, Instant::now() + RETRY_DELAY, None).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::TimedOut);
        let cancelled = AtomicBool::new(true);
        let error = wait_for_plane_lock(
            &second, Instant::now() + POPULATION_WAIT, Some(&cancelled),
        ).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        drop(first);
        wait_for_plane_lock(&second, Instant::now() + RETRY_DELAY, None).unwrap();
    }

    #[test]
    fn receive_descriptor_retries_across_eintr() {
        use std::sync::atomic::AtomicUsize;

        static HANDLED: AtomicUsize = AtomicUsize::new(0);
        extern "C" fn handle_usr1(_: libc::c_int) {
            HANDLED.fetch_add(1, Ordering::Relaxed);
        }

        struct SigUsr1Guard {
            previous: libc::sigaction,
        }
        impl Drop for SigUsr1Guard {
            fn drop(&mut self) {
                // SAFETY: Restores the signal action captured when installing the test handler.
                unsafe {
                    libc::sigaction(libc::SIGUSR1, &self.previous, std::ptr::null_mut());
                }
            }
        }

        // Install a SIGUSR1 handler without SA_RESTART so delivering SIGUSR1 to a thread
        // blocked in recvmsg(2) interrupts it with EINTR.
        let _sig_guard = unsafe {
            let mut action: libc::sigaction = std::mem::zeroed();
            action.sa_sigaction = handle_usr1 as *const () as usize;
            libc::sigemptyset(&mut action.sa_mask);
            action.sa_flags = 0;
            let mut previous: libc::sigaction = std::mem::zeroed();
            assert_eq!(libc::sigaction(libc::SIGUSR1, &action, &mut previous), 0);
            SigUsr1Guard { previous }
        };

        let (sender, receiver) = UnixStream::pair().unwrap();
        let (tid_tx, tid_rx) = std::sync::mpsc::channel();
        let before = HANDLED.load(Ordering::Relaxed);
        let worker = thread::spawn(move || {
            // SAFETY: pthread_self returns the identifier of the calling thread.
            let tid = unsafe { libc::pthread_self() };
            tid_tx.send(tid).unwrap();
            receive_descriptor(&receiver, Instant::now() + Duration::from_secs(5), None)
        });

        let tid = tid_rx.recv().unwrap();
        // Wait briefly for the worker to enter blocking recvmsg, then deliver SIGUSR1
        // until the handler has run at least once before sending the descriptor.
        thread::sleep(Duration::from_millis(20));
        let deadline = Instant::now() + Duration::from_secs(2);
        while HANDLED.load(Ordering::Relaxed) == before && Instant::now() < deadline {
            // SAFETY: tid refers to the live worker thread spawned above.
            let rc = unsafe { libc::pthread_kill(tid, libc::SIGUSR1) };
            assert_eq!(rc, 0);
            thread::sleep(Duration::from_millis(10));
        }
        assert!(
            HANDLED.load(Ordering::Relaxed) > before,
            "SIGUSR1 handler did not run"
        );
        // Give the worker time to hit EINTR and either fail (bug) or re-enter recvmsg (fix).
        thread::sleep(Duration::from_millis(20));
        send_descriptor(&sender, &File::open("/dev/null").unwrap()).unwrap();

        let received = worker
            .join()
            .unwrap()
            .expect("receive_descriptor must retry on EINTR")
            .expect("expected shared file descriptor");
        assert!(received.metadata().is_ok());
    }

    #[test]
    fn receive_descriptor_honors_deadline_and_cancellation() {
        let (_sender, receiver) = UnixStream::pair().unwrap();

        let cancelled = AtomicBool::new(true);
        let cancel_err = receive_descriptor(
            &receiver,
            Instant::now() + Duration::from_secs(5),
            Some(&cancelled),
        )
        .unwrap_err();
        assert_eq!(cancel_err.kind(), io::ErrorKind::Interrupted);
        assert!(
            cancel_err
                .to_string()
                .contains(super::super::reader::LOAD_CANCELLED),
            "unexpected cancel error: {cancel_err}"
        );

        let start = Instant::now();
        let timeout_err =
            receive_descriptor(&receiver, start + Duration::from_millis(40), None).unwrap_err();
        assert!(
            matches!(
                timeout_err.kind(),
                io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
            ),
            "unexpected timeout error: {timeout_err}"
        );
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "receive_descriptor exceeded its deadline: {:?}",
            start.elapsed()
        );
    }
}
