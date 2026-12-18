/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Cross-process sealed shared-memory broker for resident embedding planes.
//!
//! Independent server processes configured with the same
//! `--embedding-table-shm <dir>` (or `[paths] embedding_table_shm`) derive a
//! deterministic 256-bit BLAKE2b key per resident plane from plane geometry and
//! source file metadata. The first process creates a kernel-sealed `memfd`
//! (`F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`), populates and
//! verifies it, and serves the sealed descriptor over a per-holder `0600` Unix
//! domain socket inside `<dir>`. Attaching processes verify peer EUID via
//! `SO_PEERCRED`, the 256-bit plane digest, strict kernel seals, exact byte
//! extent, and direct-I/O checkpoint boundary samples, map the same physical
//! RAM pages read-only (`MAP_SHARED | PROT_READ`), and publish their own
//! symmetric peer socket so subsequent replicas continue attaching even after
//! the initial creator exits.
//!
//! Because backing pages live in a sealed `memfd` rather than a persistent
//! `tmpfs` file, abrupt termination (`SIGKILL`) leaks zero `/dev/shm` files:
//! the kernel reclaims physical pages automatically once the last mapped
//! process exits.

use super::reader::{Aligned, BLOCK, Plane, Resident};
use crate::{Result, os::ThpAdvice};
use blake2::{Blake2b, Digest, digest::consts::U32};
use std::{
    fs::{File, OpenOptions},
    io::ErrorKind,
    os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd},
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    os::unix::net::{UnixListener, UnixStream},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
    thread::{self, JoinHandle},
    time::Duration,
};

type Blake2b256 = Blake2b<U32>;

const KEY_DOMAIN: &[u8] = b"flare.engram.shm.v1\0";
const SOCKET_IO_TIMEOUT: Duration = Duration::from_secs(5);
const SPOT_CHECK_BYTES: usize = 64;

static NEXT_LEASE_ID: AtomicU64 = AtomicU64::new(1);

/// RAII lease keeping a per-holder `SCM_RIGHTS` broker thread and socket alive
/// for the lifetime of the owning `Resident` mapping.
pub(crate) struct ShmLease {
    stop_tx: OwnedFd,
    thread: Option<JoinHandle<()>>,
    sock_path: PathBuf,
    lock_path: PathBuf,
    sock_dev: u64,
    sock_ino: u64,
}

impl Drop for ShmLease {
    fn drop(&mut self) {
        let byte = [1u8; 1];
        // SAFETY: `stop_tx` is a valid non-blocking pipe write end owned by `self`.
        let _ = unsafe {
            libc::write(
                self.stop_tx.as_raw_fd(),
                byte.as_ptr().cast(),
                byte.len(),
            )
        };
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        // Hold the per-plane lock while verifying inode identity and unlinking.
        let _lock = FileLock::acquire(&self.lock_path, None);
        if let Ok(meta) = std::fs::symlink_metadata(&self.sock_path)
            && meta.dev() == self.sock_dev
            && meta.ino() == self.sock_ino
        {
            let _ = std::fs::remove_file(&self.sock_path);
        }
    }
}

struct FileLock {
    _file: File,
}

impl FileLock {
    fn acquire(path: &Path, cancel: Option<&AtomicBool>) -> Result<Self> {
        let flags = if cancel.is_some() {
            libc::LOCK_EX | libc::LOCK_NB
        } else {
            libc::LOCK_EX
        };
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err("resident Engram shm lock cancelled".into());
            }
            let file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .mode(0o600)
                .open(path)
                .map_err(|e| format!("open embedding shm lock {}: {e}", path.display()))?;
            loop {
                if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                    return Err("resident Engram shm lock cancelled".into());
                }
                // SAFETY: `file` is a valid open file descriptor.
                if unsafe { libc::flock(file.as_raw_fd(), flags) } == 0 {
                    break;
                }
                let err = std::io::Error::last_os_error();
                match err.raw_os_error() {
                    Some(libc::EINTR) => continue,
                    Some(libc::EWOULDBLOCK) if cancel.is_some() => {
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    _ => {
                        return Err(format!("lock embedding shm {}: {err}", path.display()).into());
                    }
                }
            }
            // Pin the locked descriptor to the live directory entry so a concurrent
            // unlink/recreate cannot split mutual exclusion across two inodes.
            let fd_meta = file
                .metadata()
                .map_err(|e| format!("inspect locked embedding shm {}: {e}", path.display()))?;
            match std::fs::symlink_metadata(path) {
                Ok(path_meta)
                    if !path_meta.file_type().is_symlink()
                        && path_meta.dev() == fd_meta.dev()
                        && path_meta.ino() == fd_meta.ino() =>
                {
                    return Ok(Self { _file: file });
                }
                Ok(_) | Err(_) => continue,
            }
        }
    }
}

/// Deterministic 256-bit key identifying one resident plane's geometry and backing segments.
pub(crate) fn plane_digest(plane: &Plane, segments: &[(&File, u64, usize)]) -> Result<[u8; 32]> {
    let mut hasher = Blake2b256::new();
    hasher.update(KEY_DOMAIN);
    hasher.update((plane.nbytes as u64).to_le_bytes());
    hasher.update((plane.row_bytes as u64).to_le_bytes());
    hasher.update((plane.resident_skip() as u64).to_le_bytes());
    hasher.update((segments.len() as u64).to_le_bytes());
    for (file, offset, nbytes) in segments {
        let meta = file
            .metadata()
            .map_err(|e| format!("inspect embedding source metadata for shm key: {e}"))?;
        hasher.update(meta.dev().to_le_bytes());
        hasher.update(meta.ino().to_le_bytes());
        hasher.update(meta.size().to_le_bytes());
        hasher.update(meta.mtime().to_le_bytes());
        hasher.update(meta.mtime_nsec().to_le_bytes());
        hasher.update(meta.ctime().to_le_bytes());
        hasher.update(meta.ctime_nsec().to_le_bytes());
        hasher.update(offset.to_le_bytes());
        hasher.update((*nbytes as u64).to_le_bytes());
    }
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Ok(out)
}

fn short_key_hex(digest: &[u8; 32]) -> String {
    // 8 bytes (16 hex chars) keeps per-holder socket paths well within the
    // 108-byte `sockaddr_un.sun_path` ceiling while full 256-bit digest
    // equality is verified in the `SCM_RIGHTS` handshake.
    let mut out = String::with_capacity(16);
    for byte in &digest[..8] {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn ensure_shm_dir(shm_dir: &Path) -> Result<()> {
    if shm_dir.as_os_str().is_empty() {
        return Err("--embedding-table-shm directory path must not be empty".into());
    }
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(shm_dir)
        .map_err(|e| format!("create embedding shm directory {}: {e}", shm_dir.display()))?;
    let meta = std::fs::symlink_metadata(shm_dir)
        .map_err(|e| format!("inspect embedding shm directory {}: {e}", shm_dir.display()))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err(format!(
            "--embedding-table-shm path {} must be a real directory, not a symlink or file",
            shm_dir.display()
        )
        .into());
    }
    let euid = unsafe { libc::geteuid() };
    if meta.uid() != euid {
        return Err(format!(
            "--embedding-table-shm directory {} is owned by uid {}, expected current uid {}",
            shm_dir.display(),
            meta.uid(),
            euid
        )
        .into());
    }
    if meta.mode() & 0o077 != 0 {
        std::fs::set_permissions(shm_dir, std::fs::Permissions::from_mode(0o700)).map_err(|e| {
            format!(
                "restrict embedding shm directory permissions on {}: {e}",
                shm_dir.display()
            )
        })?;
    }
    Ok(())
}

fn plane_paths(shm_dir: &Path, digest: &[u8; 32]) -> Result<(String, PathBuf, PathBuf)> {
    ensure_shm_dir(shm_dir)?;
    let tag = short_key_hex(digest);
    let prefix = format!("e-{tag}.");
    let lock_path = shm_dir.join(format!("e-{tag}.l"));
    let pid = std::process::id();
    let seq = NEXT_LEASE_ID.fetch_add(1, Ordering::Relaxed);
    let own_sock_path = shm_dir.join(format!("e-{tag}.{pid}-{seq}.s"));
    // Linux `sockaddr_un.sun_path` is 108 bytes including the NUL terminator.
    if own_sock_path.as_os_str().len() >= 104 {
        return Err(format!(
            "--embedding-table-shm socket path {} exceeds Unix domain socket limit (use a shorter directory path)",
            own_sock_path.display()
        )
        .into());
    }
    Ok((prefix, lock_path, own_sock_path))
}

fn candidate_sockets(shm_dir: &Path, prefix: &str) -> Vec<PathBuf> {
    let Ok(entries) = std::fs::read_dir(shm_dir) else {
        return Vec::new();
    };
    let mut paths = Vec::new();
    for entry in entries.flatten() {
        let name = entry.file_name();
        if let Some(text) = name.to_str()
            && text.starts_with(prefix)
            && text.ends_with(".s")
        {
            paths.push(entry.path());
        }
    }
    paths.sort();
    paths
}

#[repr(C, align(8))]
struct CmsgBuf([u8; 64]);

fn send_fd(stream: &UnixStream, digest: &[u8; 32], fd: RawFd) -> std::io::Result<()> {
    let mut iov = libc::iovec {
        iov_base: digest.as_ptr() as *mut libc::c_void,
        iov_len: digest.len(),
    };
    let mut cmsg_buf = CmsgBuf([0u8; 64]);
    let cmsg_space = unsafe { libc::CMSG_SPACE(std::mem::size_of::<RawFd>() as u32) as usize };
    assert!(cmsg_space <= cmsg_buf.0.len());
    // SAFETY: Zeroed `msghdr` populated with valid pointers and 8-byte-aligned control buffer.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.0.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_space as _;
    unsafe {
        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        if cmsg.is_null() {
            return Err(std::io::Error::new(
                ErrorKind::InvalidInput,
                "failed to initialize SCM_RIGHTS control header",
            ));
        }
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(std::mem::size_of::<RawFd>() as u32) as _;
        std::ptr::copy_nonoverlapping(
            (&fd as *const RawFd).cast::<u8>(),
            libc::CMSG_DATA(cmsg),
            std::mem::size_of::<RawFd>(),
        );
    }
    let flags = libc::MSG_NOSIGNAL;
    loop {
        // SAFETY: `stream` and `msg` point to valid initialized buffers.
        let sent = unsafe { libc::sendmsg(stream.as_raw_fd(), &msg, flags) };
        if sent < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        if sent as usize != digest.len() {
            return Err(std::io::Error::new(
                ErrorKind::WriteZero,
                "short write sending embedding shm descriptor",
            ));
        }
        return Ok(());
    }
}

fn recv_fd(stream: &UnixStream) -> std::io::Result<([u8; 32], File)> {
    let mut digest = [0u8; 32];
    let mut iov = libc::iovec {
        iov_base: digest.as_mut_ptr().cast(),
        iov_len: digest.len(),
    };
    let mut cmsg_buf = CmsgBuf([0u8; 64]);
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cmsg_buf.0.as_mut_ptr().cast();
    msg.msg_controllen = cmsg_buf.0.len() as _;
    let flags = libc::MSG_CMSG_CLOEXEC;
    let received = loop {
        // SAFETY: `stream` and `msg` point to valid buffers.
        let n = unsafe { libc::recvmsg(stream.as_raw_fd(), &mut msg, flags) };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(err);
        }
        break n as usize;
    };
    let mut received_fd: Option<RawFd> = None;
    // SAFETY: Walking kernel-populated ancillary control headers within `cmsg_buf`.
    unsafe {
        let mut cmsg = libc::CMSG_FIRSTHDR(&msg);
        while !cmsg.is_null() {
            if (*cmsg).cmsg_level == libc::SOL_SOCKET && (*cmsg).cmsg_type == libc::SCM_RIGHTS {
                let data_len =
                    (*cmsg).cmsg_len as usize - (libc::CMSG_DATA(cmsg) as usize - cmsg as usize);
                if data_len >= std::mem::size_of::<RawFd>() {
                    let mut fd: RawFd = -1;
                    std::ptr::copy_nonoverlapping(
                        libc::CMSG_DATA(cmsg),
                        (&mut fd as *mut RawFd).cast::<u8>(),
                        std::mem::size_of::<RawFd>(),
                    );
                    if received_fd.is_none() {
                        received_fd = Some(fd);
                    } else if fd >= 0 {
                        libc::close(fd);
                    }
                }
            }
            cmsg = libc::CMSG_NXTHDR(&msg, cmsg);
        }
    }
    if msg.msg_flags & libc::MSG_CTRUNC != 0 {
        if let Some(fd) = received_fd.filter(|&fd| fd >= 0) {
            unsafe { libc::close(fd) };
        }
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            "truncated SCM_RIGHTS control message in embedding shm handshake",
        ));
    }
    if received != digest.len() {
        if let Some(fd) = received_fd.filter(|&fd| fd >= 0) {
            unsafe { libc::close(fd) };
        }
        return Err(std::io::Error::new(
            ErrorKind::UnexpectedEof,
            "truncated embedding shm handshake",
        ));
    }
    let Some(fd) = received_fd.filter(|&fd| fd >= 0) else {
        return Err(std::io::Error::new(
            ErrorKind::InvalidData,
            "embedding shm handshake omitted descriptor",
        ));
    };
    // SAFETY: `fd` was newly received via `SCM_RIGHTS` and is uniquely owned here.
    Ok((digest, unsafe { File::from_raw_fd(fd) }))
}

fn peer_has_same_euid(stream: &UnixStream) -> bool {
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            stream.as_raw_fd(),
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast(),
            &mut len,
        )
    };
    rc == 0
        && len as usize == std::mem::size_of::<libc::ucred>()
        && cred.uid == unsafe { libc::geteuid() }
}

/// Direct-I/O-safe boundary and midpoint verification comparing mapped shared bytes against
/// the local checkpoint segments (`head`, `midpoint`, `tail` of every segment).
fn verify_plane_spot_check(
    resident: &Resident,
    plane: &Plane,
    segments: &[(&File, u64, usize)],
) -> Result<()> {
    let mapped = resident.logical_bytes();
    if mapped.len() != plane.nbytes {
        return Err("shared resident embedding plane logical length mismatch".into());
    }
    let bounce = Aligned::new(2 * BLOCK)?;
    let mut destination = 0usize;
    for &(file, seg_offset, seg_nbytes) in segments {
        let end = destination
            .checked_add(seg_nbytes)
            .filter(|&e| e <= mapped.len())
            .ok_or("embedding plane segments exceed plane length")?;
        if seg_nbytes > 0 {
            let sample_len = SPOT_CHECK_BYTES.min(seg_nbytes);
            let mid = (seg_nbytes / 2).min(seg_nbytes - sample_len);
            let tail = seg_nbytes - sample_len;
            for rel in [0usize, mid, tail] {
                let raw_start = seg_offset
                    .checked_add(rel as u64)
                    .ok_or("resident Engram spot-check offset overflow")?;
                let lead = (raw_start % BLOCK as u64) as usize;
                let aligned_start = raw_start - lead as u64;
                let aligned_len = (lead + sample_len).div_ceil(BLOCK) * BLOCK;
                // SAFETY: `bounce` is BLOCK-aligned and sized to `2 * BLOCK >= aligned_len`.
                let count = unsafe {
                    crate::os::read_at_raw(file, bounce.0 as *mut u8, aligned_len, aligned_start)
                }
                .map_err(|e| format!("spot-check shared Engram plane at {aligned_start}: {e}"))?;
                if count < lead + sample_len {
                    return Err("truncated checkpoint read during shared Engram spot-check".into());
                }
                // SAFETY: `count >= lead + sample_len` bytes were populated in `bounce`.
                let expected = unsafe {
                    std::slice::from_raw_parts((bounce.0 + lead) as *const u8, sample_len)
                };
                if &mapped[destination + rel..destination + rel + sample_len] != expected {
                    return Err(
                        "shared resident embedding plane contents differ from local checkpoint"
                            .into(),
                    );
                }
            }
        }
        destination = end;
    }
    Ok(())
}

enum SocketProbe {
    Dead,
    Attached(File),
}

fn try_connect_socket(sock_path: &Path, expected_digest: &[u8; 32]) -> Result<SocketProbe> {
    let stream = match UnixStream::connect(sock_path) {
        Ok(stream) => stream,
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::NotFound
                    | ErrorKind::ConnectionRefused
                    | ErrorKind::ConnectionReset
                    | ErrorKind::BrokenPipe
            ) =>
        {
            return Ok(SocketProbe::Dead);
        }
        Err(err) => {
            return Err(format!("connect embedding shm {}: {err}", sock_path.display()).into());
        }
    };
    if !peer_has_same_euid(&stream) {
        return Err(format!(
            "embedding shm peer on {} has mismatched EUID",
            sock_path.display()
        )
        .into());
    }
    let _ = stream.set_read_timeout(Some(SOCKET_IO_TIMEOUT));
    let _ = stream.set_write_timeout(Some(SOCKET_IO_TIMEOUT));
    let (digest, file) = match recv_fd(&stream) {
        Ok(pair) => pair,
        Err(err)
            if matches!(
                err.kind(),
                ErrorKind::ConnectionReset
                    | ErrorKind::BrokenPipe
                    | ErrorKind::UnexpectedEof
                    | ErrorKind::WouldBlock
                    | ErrorKind::TimedOut
            ) =>
        {
            return Ok(SocketProbe::Dead);
        }
        Err(err) => {
            return Err(format!("receive embedding shm descriptor: {err}").into());
        }
    };
    if &digest != expected_digest {
        return Err("embedding shm plane digest mismatch".into());
    }
    Ok(SocketProbe::Attached(file))
}

fn try_attach_any(
    shm_dir: &Path,
    prefix: &str,
    expected_digest: &[u8; 32],
    plane: &Plane,
    segments: &[(&File, u64, usize)],
    thp: ThpAdvice,
    reap_dead: bool,
) -> Result<Option<Resident>> {
    for sock_path in candidate_sockets(shm_dir, prefix) {
        match try_connect_socket(&sock_path, expected_digest)? {
            SocketProbe::Dead => {
                if reap_dead {
                    let _ = std::fs::remove_file(&sock_path);
                }
            }
            SocketProbe::Attached(file) => {
                let resident = Resident::from_cross_process_shared(file, plane, thp)?;
                verify_plane_spot_check(&resident, plane, segments)?;
                return Ok(Some(resident));
            }
        }
    }
    Ok(None)
}

/// Non-mapping startup probe reporting whether a live validated peer broker in `shm_dir`
/// already holds `plane` in RAM so automatic storage tiering need not re-budget its plane bytes.
pub(crate) fn has_live_plane(
    shm_dir: &Path,
    plane: &Plane,
    segments: &[(&File, u64, usize)],
) -> bool {
    let Ok(meta) = std::fs::symlink_metadata(shm_dir) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_dir() || meta.uid() != unsafe { libc::geteuid() } {
        return false;
    }
    let Ok(digest) = plane_digest(plane, segments) else {
        return false;
    };
    let Ok(extent) = plane.resident_bytes() else {
        return false;
    };
    let prefix = format!("e-{}.", short_key_hex(&digest));
    for sock_path in candidate_sockets(shm_dir, &prefix) {
        if let Ok(SocketProbe::Attached(file)) = try_connect_socket(&sock_path, &digest) {
            let seals = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GET_SEALS) };
            let len_ok = file.metadata().is_ok_and(|m| m.len() == extent as u64);
            if seals >= 0 && Resident::has_strict_resident_seals(seals) && len_ok {
                return true;
            }
        }
    }
    false
}

fn make_stop_pipe() -> Result<(OwnedFd, OwnedFd)> {
    let mut fds = [-1 as RawFd; 2];
    let rc = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC | libc::O_NONBLOCK) };
    if rc != 0 {
        return Err(format!(
            "create embedding shm broker pipe: {}",
            std::io::Error::last_os_error()
        )
        .into());
    }
    // SAFETY: Both descriptors came from a successful `pipe2`.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

fn start_broker(
    sock_path: PathBuf,
    lock_path: PathBuf,
    digest: [u8; 32],
    memfd: Arc<File>,
) -> Result<ShmLease> {
    let _ = std::fs::remove_file(&sock_path);
    let listener = UnixListener::bind(&sock_path)
        .map_err(|e| format!("bind embedding shm socket {}: {e}", sock_path.display()))?;
    std::fs::set_permissions(&sock_path, std::fs::Permissions::from_mode(0o600)).map_err(|e| {
        format!(
            "set permissions on embedding shm socket {}: {e}",
            sock_path.display()
        )
    })?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("configure embedding shm socket: {e}"))?;
    let meta = std::fs::symlink_metadata(&sock_path)
        .map_err(|e| format!("inspect embedding shm socket {}: {e}", sock_path.display()))?;
    let sock_dev = meta.dev();
    let sock_ino = meta.ino();
    let (stop_rx, stop_tx) = make_stop_pipe()?;
    let handle = thread::Builder::new()
        .name("flare-engram-shm".into())
        .spawn(move || {
            let mut pollfds = [
                libc::pollfd {
                    fd: listener.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
                libc::pollfd {
                    fd: stop_rx.as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                },
            ];
            loop {
                pollfds[0].revents = 0;
                pollfds[1].revents = 0;
                // SAFETY: `pollfds` references two live descriptors owned by this thread.
                let rc = unsafe { libc::poll(pollfds.as_mut_ptr(), 2, -1) };
                if rc < 0 {
                    let err = std::io::Error::last_os_error();
                    if err.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    break;
                }
                if pollfds[1].revents != 0
                    || (pollfds[0].revents & (libc::POLLERR | libc::POLLHUP | libc::POLLNVAL)) != 0
                {
                    break;
                }
                if pollfds[0].revents & libc::POLLIN != 0 {
                    loop {
                        match listener.accept() {
                            Ok((stream, _)) => {
                                if !peer_has_same_euid(&stream) {
                                    continue;
                                }
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_write_timeout(Some(SOCKET_IO_TIMEOUT));
                                let _ = send_fd(&stream, &digest, memfd.as_raw_fd());
                            }
                            Err(err) if err.kind() == ErrorKind::WouldBlock => break,
                            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
                            Err(_) => break,
                        }
                    }
                }
            }
        })
        .map_err(|e| format!("start embedding shm broker thread: {e}"))?;
    Ok(ShmLease {
        stop_tx,
        thread: Some(handle),
        sock_path,
        lock_path,
        sock_dev,
        sock_ino,
    })
}

fn publish_lease(
    resident: &mut Resident,
    own_sock_path: PathBuf,
    lock_path: PathBuf,
    digest: [u8; 32],
) -> Result<()> {
    let memfd = resident
        .shared_file_arc()
        .ok_or("sealed shm resident plane missing backing memfd")?;
    let lease = start_broker(own_sock_path, lock_path, digest, memfd)?;
    resident.attach_shm_lease(lease);
    Ok(())
}

/// Attach to an existing sealed `memfd` plane under `shm_dir`, or atomically
/// populate, seal (`F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL`),
/// and publish it for peer processes on the same host. Every attached peer also
/// publishes a symmetric broker socket so subsequent replicas continue attaching
/// after the initial creator exits.
///
/// Returns `(resident, attached)` where `attached == true` indicates the plane
/// was mapped from an existing peer without running `fill`.
pub(crate) fn load_or_attach_plane(
    shm_dir: &Path,
    plane: &Plane,
    segments: &[(&File, u64, usize)],
    thp: ThpAdvice,
    cancel: Option<&AtomicBool>,
    fill: impl FnOnce(usize, usize, usize) -> Result<()>,
) -> Result<(Resident, bool)> {
    let digest = plane_digest(plane, segments)?;
    let (prefix, lock_path, own_sock_path) = plane_paths(shm_dir, &digest)?;

    // Fast path: attach without contending on the creation lock.
    if let Some(mut resident) =
        try_attach_any(shm_dir, &prefix, &digest, plane, segments, thp, false)?
    {
        let _lock = FileLock::acquire(&lock_path, cancel)?;
        publish_lease(&mut resident, own_sock_path, lock_path, digest)?;
        return Ok((resident, true));
    }

    // Slow path: serialize creation and stale-socket reaping against concurrent peers.
    let _lock = FileLock::acquire(&lock_path, cancel)?;
    if let Some(mut resident) =
        try_attach_any(shm_dir, &prefix, &digest, plane, segments, thp, true)?
    {
        publish_lease(&mut resident, own_sock_path, lock_path, digest)?;
        return Ok((resident, true));
    }

    let mut resident = Resident::initialize_sealed_memfd(plane, thp, fill)?;
    if plane_digest(plane, segments)? != digest {
        return Err(
            "embedding source metadata changed while populating shared resident plane".into(),
        );
    }
    publish_lease(&mut resident, own_sock_path, lock_path, digest)?;
    Ok((resident, false))
}

#[cfg(test)]
pub(crate) fn test_plane_socket_path(
    shm_dir: &Path,
    plane: &Plane,
    segments: &[(&File, u64, usize)],
    suffix: &str,
) -> PathBuf {
    let digest = plane_digest(plane, segments).unwrap();
    ensure_shm_dir(shm_dir).unwrap();
    let tag = short_key_hex(&digest);
    shm_dir.join(format!("e-{tag}.{suffix}.s"))
}

#[cfg(test)]
pub(crate) fn test_send_fd(
    stream: &UnixStream,
    digest: &[u8; 32],
    fd: RawFd,
) -> std::io::Result<()> {
    send_fd(stream, digest, fd)
}
