/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Connected rank control sockets: Unix sockets within a host, TCP between hosts.

use std::io::{self, IoSlice, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd, RawFd};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
use std::time::Duration;
#[cfg(any(unix, feature = "runtime-core"))]
use std::time::Instant;

/// Default cumulative wall-clock deadline for mutual rendezvous authentication.
#[cfg(feature = "runtime-core")]
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

#[cfg(feature = "runtime-core")]
const AUTH_MAGIC: &[u8; 8] = b"FLAREAU1";
#[cfg(feature = "runtime-core")]
const AUTH_REJECTED: &[u8; 8] = b"FLAREREJ";
#[cfg(feature = "runtime-core")]
const AUTH_INVALID_RANK: &[u8; 8] = b"FLAREINV";
#[cfg(feature = "runtime-core")]
const MSG1_BODY_LEN: usize = 8 + 4 + 4 + 32 + 32;
#[cfg(feature = "runtime-core")]
const MSG1_LEN: usize = MSG1_BODY_LEN + 32;
#[cfg(feature = "runtime-core")]
const MSG2_BODY_LEN: usize = 8 + 32 + 32;
#[cfg(feature = "runtime-core")]
const MSG2_LEN: usize = MSG2_BODY_LEN + 32;
#[cfg(feature = "runtime-core")]
const MSG3_LEN: usize = 32;
#[cfg(feature = "runtime-core")]
const PEER_INIT_LABEL: &[u8] = b"flare-serving-rv-init";
#[cfg(feature = "runtime-core")]
const ROOT_PROOF_LABEL: &[u8] = b"flare-serving-rv-root";
#[cfg(feature = "runtime-core")]
const PEER_PROOF_LABEL: &[u8] = b"flare-serving-rv-peer";
#[cfg(feature = "runtime-core")]
const ROOT_TO_PEER_INFO: &[u8] = b"flare-serving-rv root-to-peer";
#[cfg(feature = "runtime-core")]
const PEER_TO_ROOT_INFO: &[u8] = b"flare-serving-rv peer-to-root";

/// Directional ChaCha20-Poly1305 AEAD state derived by the `FLAREAU1` rendezvous handshake.
///
/// Each direction maintains its own key and monotonic `u64` counter nonce. Once decryption fails,
/// the cipher enters a failed state and rejects further frames so a tampered connection cannot
/// continue processing messages.
#[cfg(feature = "runtime-core")]
pub struct RankCipher {
    send_key: ring::aead::LessSafeKey,
    recv_key: ring::aead::LessSafeKey,
    send_counter: u64,
    recv_counter: u64,
    failed: bool,
}

#[cfg(feature = "runtime-core")]
impl std::fmt::Debug for RankCipher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RankCipher")
            .field("send_counter", &self.send_counter)
            .field("recv_counter", &self.recv_counter)
            .field("failed", &self.failed)
            .finish_non_exhaustive()
    }
}

#[cfg(feature = "runtime-core")]
impl RankCipher {
    /// Length in bytes of the Poly1305 authentication tag appended to each ciphertext.
    pub const TAG_LEN: usize = 16;

    fn counter_nonce(counter: u64) -> ring::aead::Nonce {
        let mut bytes = [0u8; 12];
        bytes[4..12].copy_from_slice(&counter.to_le_bytes());
        ring::aead::Nonce::assume_unique_for_key(bytes)
    }

    /// Encrypt and authenticate `plaintext` using the next send counter nonce.
    pub fn seal(&mut self, plaintext: &[u8]) -> io::Result<Vec<u8>> {
        if self.failed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "rank control cipher is closed after a previous error",
            ));
        }
        let next = self.send_counter.checked_add(1).ok_or_else(|| {
            self.failed = true;
            io::Error::new(
                io::ErrorKind::InvalidData,
                "rank control send nonce counter exhausted",
            )
        })?;
        let mut buf = Vec::with_capacity(plaintext.len().saturating_add(Self::TAG_LEN));
        buf.extend_from_slice(plaintext);
        let nonce = Self::counter_nonce(self.send_counter);
        self.send_key
            .seal_in_place_append_tag(nonce, ring::aead::Aad::empty(), &mut buf)
            .map_err(|_| {
                self.failed = true;
                io::Error::new(io::ErrorKind::InvalidData, "rank control encryption failed")
            })?;
        self.send_counter = next;
        Ok(buf)
    }

    /// Decrypt and authenticate `ciphertext` using the next receive counter nonce.
    pub fn open(&mut self, ciphertext: &[u8]) -> io::Result<Vec<u8>> {
        if self.failed {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "rank control cipher is closed after a previous error",
            ));
        }
        if ciphertext.len() < Self::TAG_LEN {
            self.failed = true;
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "rank control ciphertext is shorter than the authentication tag",
            ));
        }
        let next = self.recv_counter.checked_add(1).ok_or_else(|| {
            self.failed = true;
            io::Error::new(
                io::ErrorKind::InvalidData,
                "rank control receive nonce counter exhausted",
            )
        })?;
        let mut buf = ciphertext.to_vec();
        let nonce = Self::counter_nonce(self.recv_counter);
        let plain_len = self
            .recv_key
            .open_in_place(nonce, ring::aead::Aad::empty(), &mut buf)
            .map_err(|_| {
                self.failed = true;
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rank control frame failed authentication",
                )
            })?
            .len();
        buf.truncate(plain_len);
        self.recv_counter = next;
        Ok(buf)
    }
}

#[cfg(feature = "runtime-core")]
fn remaining_timeout(deadline: Instant) -> io::Result<Duration> {
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "rendezvous authentication deadline expired",
        ));
    }
    Ok(remaining)
}

#[cfg(feature = "runtime-core")]
fn write_all_deadline(stream: &mut TcpStream, mut buf: &[u8], deadline: Instant) -> io::Result<()> {
    while !buf.is_empty() {
        let remaining = remaining_timeout(deadline)?;
        stream.set_write_timeout(Some(remaining))?;
        match stream.write(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::WriteZero,
                    "rendezvous socket closed during authentication",
                ));
            }
            Ok(n) => buf = &buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    stream.flush()
}

#[cfg(feature = "runtime-core")]
fn read_exact_deadline(
    stream: &mut TcpStream,
    mut buf: &mut [u8],
    deadline: Instant,
) -> io::Result<()> {
    while !buf.is_empty() {
        let remaining = remaining_timeout(deadline)?;
        stream.set_read_timeout(Some(remaining))?;
        match stream.read(buf) {
            Ok(0) => {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "rendezvous socket closed during authentication",
                ));
            }
            Ok(n) => buf = &mut buf[n..],
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(feature = "runtime-core")]
fn auth_proof(token: &[u8; 32], label: &[u8], transcript_hash: &[u8]) -> [u8; 32] {
    let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, token);
    let mut ctx = ring::hmac::Context::with_key(&key);
    ctx.update(label);
    ctx.update(transcript_hash);
    let tag = ctx.sign();
    let mut out = [0u8; 32];
    out.copy_from_slice(tag.as_ref());
    out
}

#[cfg(feature = "runtime-core")]
fn verify_auth_proof(
    token: &[u8; 32],
    label: &[u8],
    transcript_hash: &[u8],
    proof: &[u8],
) -> bool {
    let key = ring::hmac::Key::new(ring::hmac::HMAC_SHA256, token);
    let mut message = Vec::with_capacity(label.len() + transcript_hash.len());
    message.extend_from_slice(label);
    message.extend_from_slice(transcript_hash);
    ring::hmac::verify(&key, &message, proof).is_ok()
}

#[cfg(feature = "runtime-core")]
fn zeroize_bytes(bytes: &mut [u8]) {
    for byte in bytes.iter_mut() {
        // SAFETY: `byte` is a valid, aligned mutable reference to a single `u8`.
        unsafe { std::ptr::write_volatile(byte, 0) };
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

#[cfg(feature = "runtime-core")]
struct ZeroizeOnDrop(Vec<u8>);

#[cfg(feature = "runtime-core")]
impl Drop for ZeroizeOnDrop {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

#[cfg(feature = "runtime-core")]
struct ZeroizeArray<const N: usize>([u8; N]);

#[cfg(feature = "runtime-core")]
impl<const N: usize> Drop for ZeroizeArray<N> {
    fn drop(&mut self) {
        zeroize_bytes(&mut self.0);
    }
}

#[cfg(feature = "runtime-core")]
fn hkdf_chacha_key(
    salt_bytes: &[u8],
    ikm: &[u8],
    info: &[u8],
) -> io::Result<ring::aead::LessSafeKey> {
    struct KeyLen;
    impl ring::hkdf::KeyType for KeyLen {
        fn len(&self) -> usize {
            ring::aead::CHACHA20_POLY1305.key_len()
        }
    }
    let salt = ring::hkdf::Salt::new(ring::hkdf::HKDF_SHA256, salt_bytes);
    let prk = salt.extract(ikm);
    let info_parts = [info];
    let okm = prk
        .expand(&info_parts, KeyLen)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "HKDF expansion failed"))?;
    let mut key_bytes = ZeroizeArray([0u8; 32]);
    okm.fill(&mut key_bytes.0)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "HKDF key fill failed"))?;
    let unbound = ring::aead::UnboundKey::new(&ring::aead::CHACHA20_POLY1305, &key_bytes.0)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "AEAD key creation failed"))?;
    Ok(ring::aead::LessSafeKey::new(unbound))
}

#[cfg(feature = "runtime-core")]
fn derive_cipher(
    token: &[u8; 32],
    shared: &[u8],
    transcript_hash: &[u8],
    is_root: bool,
) -> io::Result<RankCipher> {
    let mut ikm_buf = Vec::with_capacity(token.len() + shared.len());
    ikm_buf.extend_from_slice(token);
    ikm_buf.extend_from_slice(shared);
    let ikm = ZeroizeOnDrop(ikm_buf);
    let root_to_peer = hkdf_chacha_key(transcript_hash, &ikm.0, ROOT_TO_PEER_INFO)?;
    let peer_to_root = hkdf_chacha_key(transcript_hash, &ikm.0, PEER_TO_ROOT_INFO)?;
    let (send_key, recv_key) = if is_root {
        (root_to_peer, peer_to_root)
    } else {
        (peer_to_root, root_to_peer)
    };
    Ok(RankCipher {
        send_key,
        recv_key,
        send_counter: 0,
        recv_counter: 0,
        failed: false,
    })
}

#[cfg(feature = "runtime-core")]
fn transcript_digest(msg1: &[u8], msg2_body: &[u8]) -> [u8; 32] {
    let mut ctx = ring::digest::Context::new(&ring::digest::SHA256);
    ctx.update(msg1);
    ctx.update(msg2_body);
    let digest = ctx.finish();
    let mut out = [0u8; 32];
    out.copy_from_slice(digest.as_ref());
    out
}

/// Perform the peer side of the mutual, forward-secret `FLAREAU1` handshake against rank zero.
///
/// `world` may be `0` only when the peer has not yet received the cluster size in an encrypted
/// distribution plan; otherwise it must be `>= 2` and greater than `rank`.
#[cfg(feature = "runtime-core")]
pub fn authenticate_peer(
    stream: &mut TcpStream,
    token: &[u8; 32],
    rank: usize,
    world: usize,
    timeout: Duration,
) -> io::Result<RankCipher> {
    use ring::rand::SecureRandom;

    if timeout.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "rendezvous authentication timeout must be positive",
        ));
    }
    let rank_u32 = u32::try_from(rank).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, "rank exceeds u32 range")
    })?;
    let world_u32 = u32::try_from(world).map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, "world exceeds u32 range")
    })?;
    if rank == 0 || (world != 0 && (world < 2 || rank >= world)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid peer rank or world size for rendezvous authentication",
        ));
    }
    let deadline = Instant::now() + timeout;
    let rng = ring::rand::SystemRandom::new();
    let priv_key =
        ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::X25519, &rng)
            .map_err(|_| io::Error::other("ephemeral X25519 key generation failed"))?;
    let pub_key = priv_key
        .compute_public_key()
        .map_err(|_| io::Error::other("ephemeral X25519 public key computation failed"))?;
    let mut peer_nonce = [0u8; 32];
    rng.fill(&mut peer_nonce)
        .map_err(|_| io::Error::other("random nonce generation failed"))?;

    let mut msg1 = [0u8; MSG1_LEN];
    msg1[0..8].copy_from_slice(AUTH_MAGIC);
    msg1[8..12].copy_from_slice(&world_u32.to_le_bytes());
    msg1[12..16].copy_from_slice(&rank_u32.to_le_bytes());
    msg1[16..48].copy_from_slice(pub_key.as_ref());
    msg1[48..80].copy_from_slice(&peer_nonce);
    let init_proof = auth_proof(token, PEER_INIT_LABEL, &msg1[0..MSG1_BODY_LEN]);
    msg1[MSG1_BODY_LEN..MSG1_LEN].copy_from_slice(&init_proof);
    write_all_deadline(stream, &msg1, deadline)?;

    let mut msg2 = [0u8; MSG2_LEN];
    read_exact_deadline(stream, &mut msg2[0..8], deadline)?;
    if &msg2[0..8] == AUTH_REJECTED {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "rank zero rejected rendezvous token",
        ));
    }
    if &msg2[0..8] == AUTH_INVALID_RANK {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rank zero rejected peer rank or world size",
        ));
    }
    if &msg2[0..8] != AUTH_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "rank zero sent an unrecognized authentication header",
        ));
    }
    read_exact_deadline(stream, &mut msg2[8..MSG2_LEN], deadline)?;
    let transcript = transcript_digest(&msg1, &msg2[0..MSG2_BODY_LEN]);
    if !verify_auth_proof(
        token,
        ROOT_PROOF_LABEL,
        &transcript,
        &msg2[MSG2_BODY_LEN..MSG2_LEN],
    ) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "rank zero failed rendezvous token authentication",
        ));
    }
    let root_pub = ring::agreement::UnparsedPublicKey::new(&ring::agreement::X25519, &msg2[8..40]);
    let shared = ZeroizeOnDrop(
        ring::agreement::agree_ephemeral(priv_key, &root_pub, |secret| secret.to_vec()).map_err(
            |_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "rank zero provided an invalid X25519 public key",
                )
            },
        )?,
    );

    let peer_proof = auth_proof(token, PEER_PROOF_LABEL, &transcript);
    write_all_deadline(stream, &peer_proof, deadline)?;
    derive_cipher(token, &shared.0, &transcript, false)
}

/// Perform the rank-zero side of the mutual, forward-secret `FLAREAU1` handshake.
///
/// Rejects connections with a wrong magic, mismatched world size, out-of-range rank, invalid
/// X25519 key, invalid HMAC proof, or expired cumulative wall-clock `timeout`. When
/// `allow_unspecified_world` is `true`, a peer that does not yet hold the core may send
/// `world == 0` and learn the cluster size from the authenticated plan that follows.
#[cfg(feature = "runtime-core")]
pub fn authenticate_root(
    stream: &mut TcpStream,
    token: &[u8; 32],
    expected_world: usize,
    timeout: Duration,
    allow_unspecified_world: bool,
) -> io::Result<(usize, RankCipher)> {
    use ring::rand::SecureRandom;

    if timeout.is_zero() {
        return Err(io::Error::new(
            io::ErrorKind::TimedOut,
            "rendezvous authentication timeout must be positive",
        ));
    }
    if expected_world < 2 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected world size must be at least 2",
        ));
    }
    let deadline = Instant::now() + timeout;
    let mut msg1 = [0u8; MSG1_LEN];
    // Validate the 8-byte header before reading the remaining message bytes so short non-Flare
    // probes fail immediately rather than holding the socket until the handshake deadline.
    read_exact_deadline(stream, &mut msg1[0..8], deadline)?;
    if &msg1[0..8] != AUTH_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "peer sent an unrecognized authentication header",
        ));
    }
    read_exact_deadline(stream, &mut msg1[8..MSG1_LEN], deadline)?;
    // Verify the peer's token binder before inspecting world/rank, generating an ephemeral key,
    // or sending `root_proof`, preventing unauthenticated callers from using `root_proof` as an
    // offline passphrase oracle.
    if !verify_auth_proof(
        token,
        PEER_INIT_LABEL,
        &msg1[0..MSG1_BODY_LEN],
        &msg1[MSG1_BODY_LEN..MSG1_LEN],
    ) {
        let _ = write_all_deadline(stream, AUTH_REJECTED, deadline);
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "peer failed initial rendezvous token authentication",
        ));
    }
    let peer_world = u32::from_le_bytes(msg1[8..12].try_into().unwrap()) as usize;
    let rank = u32::from_le_bytes(msg1[12..16].try_into().unwrap()) as usize;
    let world_ok = peer_world == expected_world || (allow_unspecified_world && peer_world == 0);
    if !world_ok || rank == 0 || rank >= expected_world {
        let _ = write_all_deadline(stream, AUTH_INVALID_RANK, deadline);
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "authenticated peer presented an invalid world size or rank during authentication",
        ));
    }

    let rng = ring::rand::SystemRandom::new();
    let priv_key =
        ring::agreement::EphemeralPrivateKey::generate(&ring::agreement::X25519, &rng)
            .map_err(|_| io::Error::other("ephemeral X25519 key generation failed"))?;
    let pub_key = priv_key
        .compute_public_key()
        .map_err(|_| io::Error::other("ephemeral X25519 public key computation failed"))?;
    let mut root_nonce = [0u8; 32];
    rng.fill(&mut root_nonce)
        .map_err(|_| io::Error::other("random nonce generation failed"))?;
    let peer_pub = ring::agreement::UnparsedPublicKey::new(&ring::agreement::X25519, &msg1[16..48]);
    let shared = ZeroizeOnDrop(
        ring::agreement::agree_ephemeral(priv_key, &peer_pub, |secret| secret.to_vec()).map_err(
            |_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    "peer provided an invalid X25519 public key",
                )
            },
        )?,
    );

    let mut msg2 = [0u8; MSG2_LEN];
    msg2[0..8].copy_from_slice(AUTH_MAGIC);
    msg2[8..40].copy_from_slice(pub_key.as_ref());
    msg2[40..72].copy_from_slice(&root_nonce);
    let transcript = transcript_digest(&msg1, &msg2[0..MSG2_BODY_LEN]);
    let root_proof = auth_proof(token, ROOT_PROOF_LABEL, &transcript);
    msg2[MSG2_BODY_LEN..MSG2_LEN].copy_from_slice(&root_proof);
    write_all_deadline(stream, &msg2, deadline)?;

    let mut msg3 = [0u8; MSG3_LEN];
    read_exact_deadline(stream, &mut msg3, deadline)?;
    if !verify_auth_proof(token, PEER_PROOF_LABEL, &transcript, &msg3) {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "peer failed rendezvous token authentication",
        ));
    }
    Ok((rank, derive_cipher(token, &shared.0, &transcript, true)?))
}

/// One coordinator-to-peer control connection.
///
/// Peers on the coordinator's host use a Unix socket pair. Peers on other hosts
/// connect over TCP; every step exchanges a few small messages, so TCP sends
/// without Nagle coalescing. Authenticated TCP connections carry a [`RankCipher`].
pub enum RankStream {
    #[cfg(unix)]
    Unix(UnixStream),
    Tcp(TcpStream),
    #[cfg(feature = "runtime-core")]
    TcpEncrypted(TcpStream, Box<RankCipher>),
}

impl RankStream {
    /// Adopt a connected stream socket, choosing its transport from the socket's family.
    #[cfg(unix)]
    pub fn from_socket(socket: OwnedFd) -> io::Result<Self> {
        // SAFETY: getsockname writes at most `length` bytes into zeroed storage
        // large enough for every address family and does not retain the descriptor.
        let family = unsafe {
            let mut address: libc::sockaddr_storage = std::mem::zeroed();
            let mut length = std::mem::size_of::<libc::sockaddr_storage>() as libc::socklen_t;
            if libc::getsockname(
                socket.as_raw_fd(),
                (&mut address as *mut libc::sockaddr_storage).cast(),
                &mut length,
            ) != 0
            {
                return Err(io::Error::last_os_error());
            }
            address.ss_family as libc::c_int
        };
        let stream = match family {
            libc::AF_UNIX => Self::Unix(UnixStream::from(socket)),
            libc::AF_INET | libc::AF_INET6 => Self::Tcp(TcpStream::from(socket)),
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "rank control sockets must be Unix or TCP stream sockets",
                ));
            }
        };
        stream.connected()?;
        if let Self::Tcp(stream) = &stream {
            stream.set_nodelay(true)?;
        }
        Ok(stream)
    }

    /// Wrap an authenticated TCP socket together with its live cipher state.
    #[cfg(feature = "runtime-core")]
    pub fn from_tcp_encrypted(stream: TcpStream, cipher: RankCipher) -> io::Result<Self> {
        stream.set_nodelay(true)?;
        Ok(Self::TcpEncrypted(stream, Box::new(cipher)))
    }

    /// Borrow the AEAD cipher when this stream is authenticated and encrypted.
    #[cfg(feature = "runtime-core")]
    pub fn cipher_mut(&mut self) -> Option<&mut RankCipher> {
        match self {
            Self::TcpEncrypted(_, cipher) => Some(cipher),
            _ => None,
        }
    }

    /// True when this stream carries an authenticated AEAD cipher.
    pub fn is_encrypted(&self) -> bool {
        #[cfg(feature = "runtime-core")]
        {
            matches!(self, Self::TcpEncrypted(_, _))
        }
        #[cfg(not(feature = "runtime-core"))]
        {
            false
        }
    }

    /// Return `(peer_addr, local_addr)` for TCP rank connections.
    pub fn tcp_peer_and_local_addr(&self) -> io::Result<(SocketAddr, SocketAddr)> {
        match self {
            Self::Tcp(stream) => Ok((stream.peer_addr()?, stream.local_addr()?)),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => Ok((stream.peer_addr()?, stream.local_addr()?)),
            #[cfg(unix)]
            Self::Unix(_) => Err(io::Error::other("expected a TCP rank connection")),
        }
    }

    /// Clone the underlying TCP socket descriptor (for shutdown signaling only).
    pub fn try_clone_tcp(&self) -> io::Result<TcpStream> {
        match self {
            Self::Tcp(stream) => stream.try_clone(),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.try_clone(),
            #[cfg(unix)]
            Self::Unix(_) => Err(io::Error::other("expected a TCP rank connection")),
        }
    }

    #[cfg(unix)]
    fn connected(&self) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.peer_addr().map(drop),
            Self::Tcp(stream) => stream.peer_addr().map(drop),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.peer_addr().map(drop),
        }
    }

    #[cfg(unix)]
    pub(crate) fn raw_fd(&self) -> RawFd {
        match self {
            Self::Unix(stream) => stream.as_raw_fd(),
            Self::Tcp(stream) => stream.as_raw_fd(),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.as_raw_fd(),
        }
    }

    pub fn set_nonblocking(&self, enabled: bool) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.set_nonblocking(enabled),
            Self::Tcp(stream) => stream.set_nonblocking(enabled),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.set_nonblocking(enabled),
        }
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.set_read_timeout(timeout),
            Self::Tcp(stream) => stream.set_read_timeout(timeout),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.set_read_timeout(timeout),
        }
    }

    pub fn set_write_timeout(&self, timeout: Option<Duration>) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.set_write_timeout(timeout),
            Self::Tcp(stream) => stream.set_write_timeout(timeout),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.set_write_timeout(timeout),
        }
    }

    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.shutdown(how),
            Self::Tcp(stream) => stream.shutdown(how),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.shutdown(how),
        }
    }

    /// Wait up to `timeout` for readability, hangup (`POLLHUP`), or socket error (`POLLERR`)
    /// so the caller's next `read()` processes data or surfaces the peer error/disconnect.
    /// Returns `Ok(false)` on timeout or `EINTR` so active loops recheck local progress.
    #[cfg(unix)]
    pub(crate) fn poll_readable_once(&self, timeout: Duration) -> io::Result<bool> {
        let mut pollfd = [libc::pollfd {
            fd: self.raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        }];
        poll_fds_once(&mut pollfd, Some(timeout))
    }

    /// Wait until readable (or `POLLHUP`/`POLLERR`) up to `timeout` (or indefinitely when `None`),
    /// retrying transparently across `EINTR`.
    #[cfg(unix)]
    pub(crate) fn poll_readable_until(&self, timeout: Option<Duration>) -> io::Result<bool> {
        poll_single_until(self.raw_fd(), libc::POLLIN, timeout)
    }

    /// Wait until writable (or `POLLHUP`/`POLLERR`) up to `timeout`, retrying across `EINTR`.
    #[cfg(unix)]
    pub(crate) fn poll_writable_until(&self, timeout: Option<Duration>) -> io::Result<bool> {
        poll_single_until(self.raw_fd(), libc::POLLOUT, timeout)
    }

    /// Wait up to `timeout` for any of up to 16 rank control sockets to become readable
    /// (or report `POLLHUP`/`POLLERR`). Returns `Ok(false)` on timeout, empty slice, or `EINTR`.
    #[cfg(unix)]
    pub(crate) fn poll_any_readable(fds: &[RawFd], timeout: Duration) -> io::Result<bool> {
        if fds.is_empty() {
            return Ok(false);
        }
        if fds.len() > 16 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "rank control poll supports at most sixteen descriptors",
            ));
        }
        let mut pollfds = [libc::pollfd {
            fd: -1,
            events: libc::POLLIN,
            revents: 0,
        }; 16];
        for (slot, &fd) in pollfds[..fds.len()].iter_mut().zip(fds) {
            slot.fd = fd;
        }
        poll_fds_once(&mut pollfds[..fds.len()], Some(timeout))
    }
}

#[cfg(unix)]
fn raw_poll(pollfds: &mut [libc::pollfd], timeout: Option<Duration>) -> libc::c_int {
    #[cfg(target_os = "linux")]
    {
        let ts = timeout.map(|d| libc::timespec {
            tv_sec: d.as_secs().min(libc::time_t::MAX as u64) as libc::time_t,
            tv_nsec: d.subsec_nanos() as libc::c_long,
        });
        let ts_ptr = ts
            .as_ref()
            .map_or(std::ptr::null(), |t| t as *const libc::timespec);
        // SAFETY: `pollfds` is valid for `pollfds.len()` entries, `ts_ptr` is null or valid,
        // and null `sigmask` leaves signal masks unchanged.
        unsafe {
            libc::ppoll(
                pollfds.as_mut_ptr(),
                pollfds.len() as libc::nfds_t,
                ts_ptr,
                std::ptr::null(),
            )
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let timeout_ms: libc::c_int = match timeout {
            None => -1,
            Some(d) if d.is_zero() => 0,
            Some(d) => d
                .as_nanos()
                .div_ceil(1_000_000)
                .min(libc::c_int::MAX as u128) as libc::c_int,
        };
        // SAFETY: `pollfds` is valid for `pollfds.len()` entries.
        unsafe { libc::poll(pollfds.as_mut_ptr(), pollfds.len() as libc::nfds_t, timeout_ms) }
    }
}

#[cfg(unix)]
fn check_poll_ready(pollfds: &[libc::pollfd]) -> io::Result<bool> {
    if pollfds.iter().any(|p| p.revents & libc::POLLNVAL != 0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "rank control socket descriptor is invalid",
        ));
    }
    Ok(true)
}

#[cfg(unix)]
fn poll_fds_once(pollfds: &mut [libc::pollfd], timeout: Option<Duration>) -> io::Result<bool> {
    let rc = raw_poll(pollfds, timeout);
    if rc > 0 {
        return check_poll_ready(pollfds);
    }
    if rc == 0 {
        return Ok(false);
    }
    let err = io::Error::last_os_error();
    if err.kind() == io::ErrorKind::Interrupted {
        Ok(false)
    } else {
        Err(err)
    }
}

#[cfg(unix)]
fn poll_single_until(
    fd: RawFd,
    events: libc::c_short,
    timeout: Option<Duration>,
) -> io::Result<bool> {
    let deadline = timeout.map(|d| Instant::now() + d);
    loop {
        let remaining = match deadline {
            None => None,
            Some(end) => {
                let left = end.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    return Ok(false);
                }
                Some(left)
            }
        };
        let mut pollfd = [libc::pollfd {
            fd,
            events,
            revents: 0,
        }];
        let rc = raw_poll(&mut pollfd, remaining);
        if rc > 0 {
            return check_poll_ready(&pollfd);
        }
        if rc == 0 {
            if deadline.is_none_or(|end| Instant::now() >= end) {
                return Ok(false);
            }
            continue;
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::Interrupted {
            continue;
        }
        return Err(err);
    }
}

#[cfg(unix)]
impl From<UnixStream> for RankStream {
    fn from(stream: UnixStream) -> Self {
        Self::Unix(stream)
    }
}

impl From<TcpStream> for RankStream {
    fn from(stream: TcpStream) -> Self {
        Self::Tcp(stream)
    }
}

impl Read for RankStream {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.read(buffer),
            Self::Tcp(stream) => stream.read(buffer),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.read(buffer),
        }
    }
}

impl Write for RankStream {
    fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.write(buffer),
            Self::Tcp(stream) => stream.write(buffer),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.write(buffer),
        }
    }

    fn write_vectored(&mut self, bufs: &[IoSlice<'_>]) -> io::Result<usize> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.write_vectored(bufs),
            Self::Tcp(stream) => stream.write_vectored(bufs),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.write_vectored(bufs),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Unix(stream) => stream.flush(),
            Self::Tcp(stream) => stream.flush(),
            #[cfg(feature = "runtime-core")]
            Self::TcpEncrypted(stream, _) => stream.flush(),
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn adopts_unix_and_tcp_sockets_by_family() {
        let (left, _right) = UnixStream::pair().unwrap();
        assert!(matches!(
            RankStream::from_socket(OwnedFd::from(left)).unwrap(),
            RankStream::Unix(_)
        ));
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (_server, _) = listener.accept().unwrap();
        match RankStream::from_socket(OwnedFd::from(client)).unwrap() {
            RankStream::Tcp(stream) => assert!(stream.nodelay().unwrap()),
            RankStream::Unix(_) => panic!("a TCP socket was adopted as a Unix socket"),
            #[cfg(feature = "runtime-core")]
            RankStream::TcpEncrypted(_, _) => panic!("unexpected encrypted socket"),
        }
    }

    #[test]
    fn rejects_unconnected_sockets() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(RankStream::from_socket(OwnedFd::from(listener)).is_err());
    }

    #[test]
    fn write_vectored_and_poll_readiness_work_on_unix_and_tcp() {
        for (mut sender, mut receiver) in [test_pair().unwrap(), test_tcp_pair().unwrap()] {
            assert!(!receiver.poll_readable_once(Duration::from_millis(2)).unwrap());
            let head = [1u8, 2, 3, 4, 5];
            let body = [10u8, 20, 30, 40];
            let mut written = 0usize;
            let total = head.len() + body.len();
            while written < total {
                let n = if written < head.len() {
                    sender
                        .write_vectored(&[IoSlice::new(&head[written..]), IoSlice::new(&body)])
                        .unwrap()
                } else {
                    sender.write(&body[written - head.len()..]).unwrap()
                };
                assert!(n > 0);
                written += n;
            }
            assert!(receiver.poll_readable_once(Duration::from_millis(50)).unwrap());
            let mut got = [0u8; 9];
            receiver.read_exact(&mut got).unwrap();
            assert_eq!(got, [1, 2, 3, 4, 5, 10, 20, 30, 40]);

            let fd = receiver.raw_fd();
            assert!(!RankStream::poll_any_readable(&[fd], Duration::from_millis(2)).unwrap());
            drop(sender);
            assert!(RankStream::poll_any_readable(&[fd], Duration::from_millis(50)).unwrap());
        }
        let too_many = [0 as RawFd; 17];
        assert!(RankStream::poll_any_readable(&too_many, Duration::from_millis(1)).is_err());
    }

    #[cfg(feature = "runtime-core")]
    #[test]
    fn mutual_rendezvous_handshake_authenticates_and_protects_frames() {
        let token = [0x42u8; 32];
        let wrong_token = [0x43u8; 32];

        let tcp_pair = || {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let client = TcpStream::connect(addr).unwrap();
            let (server, _) = listener.accept().unwrap();
            (server, client)
        };

        // Round-trip handshake and bidirectional AEAD framing.
        let (mut server, mut client) = tcp_pair();
        let root_thread = std::thread::spawn(move || {
            authenticate_root(&mut server, &token, 3, Duration::from_secs(5), false).unwrap()
        });
        let mut peer_cipher =
            authenticate_peer(&mut client, &token, 2, 3, Duration::from_secs(5)).unwrap();
        let (rank, mut root_cipher) = root_thread.join().unwrap();
        assert_eq!(rank, 2);

        let ct1 = root_cipher.seal(b"root-to-peer").unwrap();
        assert_ne!(ct1.as_slice(), b"root-to-peer");
        assert_eq!(peer_cipher.open(&ct1).unwrap(), b"root-to-peer");

        let ct2 = peer_cipher.seal(b"peer-to-root").unwrap();
        assert_eq!(root_cipher.open(&ct2).unwrap(), b"peer-to-root");

        // Tampered ciphertext fails authentication and closes the cipher permanently.
        let mut tampered = root_cipher.seal(b"integrity").unwrap();
        tampered[0] ^= 0x01;
        assert!(peer_cipher.open(&tampered).is_err());
        let follow_up = root_cipher.seal(b"after-tamper").unwrap();
        assert!(peer_cipher.open(&follow_up).is_err());

        // Wrong token is rejected by both sides with PermissionDenied without emitting root_proof.
        let (mut server, mut client) = tcp_pair();
        let root_thread = std::thread::spawn(move || {
            authenticate_root(&mut server, &token, 2, Duration::from_secs(5), false)
        });
        let peer_err =
            authenticate_peer(&mut client, &wrong_token, 1, 2, Duration::from_secs(5)).unwrap_err();
        assert_eq!(peer_err.kind(), io::ErrorKind::PermissionDenied);
        let root_err = root_thread.join().unwrap().unwrap_err();
        assert_eq!(root_err.kind(), io::ErrorKind::PermissionDenied);

        // Wrong-token probe receives only the constant 8-byte rejection tag, never root_proof.
        let (mut server, mut client) = tcp_pair();
        let root_thread = std::thread::spawn(move || {
            authenticate_root(&mut server, &token, 2, Duration::from_secs(5), false)
        });
        let mut forged = [0u8; MSG1_LEN];
        forged[0..8].copy_from_slice(AUTH_MAGIC);
        forged[8..12].copy_from_slice(&2u32.to_le_bytes());
        forged[12..16].copy_from_slice(&1u32.to_le_bytes());
        client.write_all(&forged).unwrap();
        let mut reply = Vec::new();
        client.read_to_end(&mut reply).unwrap();
        assert_eq!(reply.as_slice(), AUTH_REJECTED);
        assert_eq!(
            root_thread.join().unwrap().unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );

        // Short non-Flare probe held open without closing fails immediately after 8 bytes.
        let (mut server, mut client) = tcp_pair();
        let started = Instant::now();
        let root_thread = std::thread::spawn(move || {
            authenticate_root(&mut server, &token, 2, Duration::from_secs(5), false)
        });
        client.write_all(b"GET / HTTP/1.1\r\n").unwrap();
        let err = root_thread.join().unwrap().unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "bad-magic probe should fail immediately, elapsed={:?}",
            started.elapsed()
        );
        drop(client);

        // Authenticated world mismatch fails with InvalidInput on both sides.
        let (mut server, mut client) = tcp_pair();
        let root_thread = std::thread::spawn(move || {
            authenticate_root(&mut server, &token, 2, Duration::from_secs(5), false)
        });
        let peer_err =
            authenticate_peer(&mut client, &token, 1, 3, Duration::from_secs(5)).unwrap_err();
        assert_eq!(peer_err.kind(), io::ErrorKind::InvalidInput);
        let root_err = root_thread.join().unwrap().unwrap_err();
        assert_eq!(root_err.kind(), io::ErrorKind::InvalidInput);

        // Zero timeout is rejected immediately.
        let (mut server, mut client) = tcp_pair();
        assert!(authenticate_root(&mut server, &token, 2, Duration::ZERO, false).is_err());
        assert!(authenticate_peer(&mut client, &token, 1, 2, Duration::ZERO).is_err());
    }
}

#[cfg(test)]
pub(super) fn test_pair() -> std::io::Result<(RankStream, RankStream)> {
    #[cfg(unix)]
    {
        let (a, b) = UnixStream::pair()?;
        Ok((a.into(), b.into()))
    }
    #[cfg(windows)]
    {
        test_tcp_pair()
    }
}

#[cfg(test)]
pub(super) fn test_tcp_pair() -> std::io::Result<(RankStream, RankStream)> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
    let a = TcpStream::connect(listener.local_addr()?)?;
    let (b, _) = listener.accept()?;
    a.set_nodelay(true)?;
    b.set_nodelay(true)?;
    Ok((a.into(), b.into()))
}
