/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Manager configuration: command line and validation.
//!
//! This module is self-contained so it can be unit-tested without starting a manager.

use std::{io, net::SocketAddr, path::PathBuf};

pub const DEFAULT_NAME: &str = "default";
pub const DEFAULT_MEMORY: u64 = 1 << 30;
pub const DEFAULT_STAGING: u64 = 4 << 30;
pub const MIN_MEMORY: u64 = 4096;
pub const MIN_STAGING: u64 = 8 << 20;
pub const MIN_NVME: u64 = 8192;
pub const MAX_NAME: usize = 64;
pub const MAX_SOCKET: usize = 107;

#[derive(Clone, Debug)]
pub struct Config {
    pub name: String,
    pub socket: PathBuf,
    pub socket_explicit: bool,
    pub root: Option<PathBuf>,
    pub memory: u64,
    pub nvme: u64,
    pub staging: u64,
    /// Serve the pool protocol to instances on other hosts at this address.
    pub listen: Option<SocketAddr>,
    /// Where those instances connect to copy bytes. Defaults to the host of `listen` on
    /// the next port; set it when that port is taken or when it is not the one clients reach.
    pub listen_data: Option<SocketAddr>,
    /// TLS for `listen`: the manager's certificate chain and key. Clients verify the
    /// certificate against their configured CA.
    pub tls_cert: Option<PathBuf>,
    pub tls_key: Option<PathBuf>,
    /// Client CA certificate PEM for mutual TLS on `listen` and `listen_data`.
    pub tls_client_ca: Option<PathBuf>,
    /// Shared bearer token file required from network (`--listen`) gRPC clients.
    pub auth_token_file: Option<PathBuf>,
    /// Offer the RDMA data transport. Experimental; needs the `rdma` build feature and
    /// cannot be combined with TLS.
    pub rdma: bool,
    pub metrics: Option<SocketAddr>,
    pub max_age: std::time::Duration,
    #[cfg(any(test, feature = "test-support"))]
    pub faults: crate::disk::Faults,
    #[cfg(any(test, feature = "test-support"))]
    pub limits: flare_selene::shared::Limits,
    #[cfg(any(test, feature = "test-support"))]
    pub h2_keepalive: Option<(std::time::Duration, std::time::Duration)>,
}

impl Default for Config {
    fn default() -> Self {
        Self::defaults()
    }
}

impl Config {
    pub fn new(root: PathBuf, socket: PathBuf, memory: usize, nvme: u64) -> Self {
        Self {
            root: Some(root),
            socket,
            socket_explicit: true,
            memory: memory as u64,
            nvme,
            staging: crate::store::EMBEDDED_STAGING as u64,
            ..Self::defaults()
        }
    }
    pub fn dram_only(socket: PathBuf, memory: usize) -> Self {
        Self {
            socket,
            socket_explicit: true,
            memory: memory as u64,
            staging: crate::store::EMBEDDED_STAGING as u64,
            ..Self::defaults()
        }
    }

    pub fn defaults() -> Self {
        Self {
            name: DEFAULT_NAME.into(),
            socket: PathBuf::from(format!("/run/selene/{DEFAULT_NAME}.sock")),
            socket_explicit: false,
            root: None,
            memory: DEFAULT_MEMORY,
            nvme: 0,
            staging: DEFAULT_STAGING,
            listen: None,
            listen_data: None,
            tls_cert: None,
            tls_key: None,
            tls_client_ca: None,
            auth_token_file: None,
            rdma: false,
            metrics: None,
            max_age: std::time::Duration::ZERO,
            #[cfg(any(test, feature = "test-support"))]
            faults: Default::default(),
            #[cfg(any(test, feature = "test-support"))]
            limits: Default::default(),
            #[cfg(any(test, feature = "test-support"))]
            h2_keepalive: None,
        }
    }

    /// Default socket path for a manager name.
    pub fn default_socket(name: &str) -> PathBuf {
        PathBuf::from(format!("/run/selene/{name}.sock"))
    }

    /// Stable region namespace for this pool and Unix listener, including across restarts.
    pub fn region_name(&self) -> io::Result<String> {
        use blake2::{Blake2b, Digest, digest::consts::U16};
        use std::os::unix::ffi::OsStrExt;

        let socket = std::path::absolute(&self.socket)?;
        let digest = Blake2b::<U16>::digest(socket.as_os_str().as_bytes());
        Ok(format!("{}-{digest:x}", self.name))
    }

    pub fn shm_directory(&self) -> io::Result<PathBuf> {
        Ok(PathBuf::from(crate::local::SHM_ROOT).join(self.region_name()?))
    }

    /// The data listener's address: `listen_data`, else the next port of `listen`.
    pub fn data_address(&self) -> io::Result<Option<SocketAddr>> {
        let Some(listen) = self.listen else {
            return Ok(None);
        };
        if let Some(address) = self.listen_data {
            return Ok(Some(address));
        }
        // Port 0 asks for any free port, and so does its data listener.
        let port = match listen.port() {
            0 => 0,
            port => port.checked_add(1).ok_or_else(|| {
                invalid("--listen-data is required when --listen's port is 65535")
            })?,
        };
        Ok(Some(SocketAddr::new(listen.ip(), port)))
    }

    /// Whether this build and configuration offer RDMA.
    pub fn rdma_enabled(&self) -> bool {
        cfg!(feature = "rdma") && self.rdma
    }

    /// One line per opt-in that widens the manager's exposure, printed once at startup.
    pub fn startup_warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if let Some(address) = self.listen {
            let mode = if self.tls_cert.is_some() {
                "TLS"
            } else {
                "plaintext"
            };
            let auth = match (self.tls_client_ca.is_some(), self.auth_token_file.is_some()) {
                (true, true) => ", mTLS+token auth",
                (true, false) => ", mTLS",
                (false, true) => ", token auth",
                (false, false) => ", unauthenticated",
            };
            let data = self
                .data_address()
                .ok()
                .flatten()
                .map(|data| format!(", data on {data}"))
                .unwrap_or_default();
            let advice = if self.tls_client_ca.is_none() && self.auth_token_file.is_none() {
                "; pass --tls-client-ca and/or --auth-token-file to authenticate network clients"
            } else {
                ""
            };
            warnings.push(format!(
                "selene: warning: network listening enabled on {address} ({mode}{auth}{data}){advice}"
            ));
        }
        if self.rdma_enabled() {
            warnings.push("selene: warning: RDMA enabled (experimental)".to_string());
        }
        warnings
    }

    /// Validate every configuration rule.
    pub fn validate(&self) -> io::Result<()> {
        if !valid_name(&self.name) {
            return Err(invalid(
                "--name must be 1-64 bytes of letters, digits, '.', '_' or '-'",
            ));
        }
        if self.socket.as_os_str().len() > MAX_SOCKET {
            return Err(invalid("--socket path must be at most 107 bytes"));
        }
        if self.memory < MIN_MEMORY || !self.memory.is_multiple_of(4096) {
            return Err(invalid(
                "--memory must be at least 4096 bytes and a multiple of 4096",
            ));
        }
        if self.staging < MIN_STAGING || !self.staging.is_multiple_of(4096) {
            return Err(invalid(
                "--staging must be at least 8 MiB and a multiple of 4096",
            ));
        }
        match &self.root {
            Some(_) if self.nvme < MIN_NVME => {
                return Err(invalid("--nvme must be at least 8192 when --root is set"));
            }
            None if self.nvme != 0 => {
                return Err(invalid("--nvme requires --root"));
            }
            _ => {}
        }
        if self.listen_data.is_some() && self.listen.is_none() {
            return Err(invalid("--listen-data applies to --listen"));
        }
        if self.tls_cert.is_some() != self.tls_key.is_some() {
            return Err(invalid("--tls-cert and --tls-key go together"));
        }
        if self.tls_cert.is_some() && self.listen.is_none() {
            return Err(invalid("--tls-cert and --tls-key apply to --listen"));
        }
        if self.tls_client_ca.is_some() && self.tls_cert.is_none() {
            return Err(invalid("--tls-client-ca requires --tls-cert and --tls-key"));
        }
        if self.auth_token_file.is_some() && self.listen.is_none() {
            return Err(invalid("--auth-token-file applies to --listen"));
        }
        if self.rdma && !cfg!(feature = "rdma") {
            return Err(invalid("--rdma requires a build with the `rdma` feature"));
        }
        if self.rdma && self.tls_cert.is_some() {
            return Err(invalid(
                "RDMA transfers are not encrypted, so --rdma cannot be combined with TLS; \
                 drop --rdma to keep TLS, or drop the TLS options to use RDMA",
            ));
        }
        if self.rdma && self.listen.is_none() {
            return Err(invalid("--rdma applies to --listen"));
        }
        if self.rdma
            && self
                .data_address()?
                .is_some_and(|address| address.ip().is_unspecified())
        {
            return Err(invalid(
                "--rdma needs a concrete data address on a RoCE interface: set --listen-data \
                 (by default it follows the host of --listen)",
            ));
        }
        self.data_address()?;
        Ok(())
    }
}

/// Parse a byte size with an optional binary K, M, G or T suffix (with optional B/iB).
pub fn parse_size(text: &str) -> io::Result<u64> {
    let trimmed = text.trim();
    let digits_end = trimmed
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(trimmed.len());
    let (number, suffix) = trimmed.split_at(digits_end);
    if number.is_empty() {
        return Err(invalid(format!("invalid byte size {text:?}")));
    }
    let multiplier = match suffix.trim().to_ascii_uppercase().as_str() {
        "" | "B" => 1u64,
        "K" | "KB" | "KIB" => 1u64 << 10,
        "M" | "MB" | "MIB" => 1u64 << 20,
        "G" | "GB" | "GIB" => 1u64 << 30,
        "T" | "TB" | "TIB" => 1u64 << 40,
        _ => return Err(invalid(format!("invalid byte size {text:?}"))),
    };
    number
        .parse::<u64>()
        .ok()
        .and_then(|value| value.checked_mul(multiplier))
        .ok_or_else(|| invalid(format!("invalid byte size {text:?}")))
}

/// A manager name is also a directory name.
pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'-'))
}

pub fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_spec() {
        let config = Config::defaults();
        config.validate().unwrap();
        assert_eq!(config.name, "default");
        assert_eq!(config.socket, PathBuf::from("/run/selene/default.sock"));
        assert_eq!(config.memory, 1 << 30);
        assert_eq!(config.staging, 4 << 30);
        assert!(config.listen.is_none() && !config.rdma);
    }

    #[test]
    fn size_suffixes_are_binary() {
        assert_eq!(parse_size("1K").unwrap(), 1024);
        assert_eq!(parse_size("1KiB").unwrap(), 1024);
        assert_eq!(parse_size("2M").unwrap(), 2 << 20);
        assert_eq!(parse_size("2MiB").unwrap(), 2 << 20);
        assert_eq!(parse_size("3G").unwrap(), 3 << 30);
        assert_eq!(parse_size("3GiB").unwrap(), 3 << 30);
        assert_eq!(parse_size("1T").unwrap(), 1 << 40);
        assert_eq!(parse_size("1TiB").unwrap(), 1 << 40);
        assert_eq!(parse_size("4096").unwrap(), 4096);
        assert!(parse_size("").is_err());
        assert!(parse_size("1X").is_err());
        assert!(parse_size("K").is_err());
    }

    #[test]
    fn default_socket_follows_name() {
        assert_eq!(
            Config::default_socket("pool-a"),
            PathBuf::from("/run/selene/pool-a.sock")
        );
    }

    #[test]
    fn nvme_and_root_go_together() {
        let mut config = Config::defaults();
        config.nvme = 1 << 30;
        assert!(config.validate().is_err());

        let mut config = Config::defaults();
        config.root = Some("/r".into());
        config.nvme = 4096;
        assert!(config.validate().is_err());

        config.nvme = 1 << 30;
        assert!(config.validate().is_ok());
    }

    #[test]
    fn tls_goes_with_listen_and_in_pairs() {
        let mut config = Config::defaults();
        config.tls_cert = Some("/c".into());
        config.tls_key = Some("/k".into());
        assert!(config.validate().is_err());

        config.listen = Some("127.0.0.1:9000".parse().unwrap());
        config.tls_key = None;
        assert!(config.validate().is_err(), "a certificate needs its key");

        config.tls_key = Some("/k".into());
        config.validate().unwrap();
    }

    #[test]
    fn network_listening_is_named_in_a_startup_warning() {
        let mut config = Config::defaults();
        assert!(config.startup_warnings().is_empty());
        config.listen = Some("127.0.0.1:9200".parse().unwrap());
        let warnings = config.startup_warnings();
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("network listening enabled"));
        assert!(warnings[0].contains("127.0.0.1:9200"));
        assert!(warnings[0].contains("plaintext"));
        config.tls_cert = Some("/c".into());
        config.tls_key = Some("/k".into());
        assert!(config.startup_warnings()[0].contains("TLS"));
    }

    #[test]
    fn the_data_listener_follows_the_session_listener_unless_told_otherwise() {
        let mut config = Config::defaults();
        assert_eq!(config.data_address().unwrap(), None);
        config.listen = Some("10.0.0.5:9200".parse().unwrap());
        assert_eq!(
            config.data_address().unwrap(),
            Some("10.0.0.5:9201".parse().unwrap())
        );
        config.listen_data = Some("10.0.0.5:7000".parse().unwrap());
        assert_eq!(
            config.data_address().unwrap(),
            Some("10.0.0.5:7000".parse().unwrap())
        );
        // Port 0 means any free port for both.
        config.listen = Some("127.0.0.1:0".parse().unwrap());
        config.listen_data = None;
        assert_eq!(
            config.data_address().unwrap(),
            Some("127.0.0.1:0".parse().unwrap())
        );
        // The last port has no next one, and a data port alone names nothing to serve.
        config.listen = Some("127.0.0.1:65535".parse().unwrap());
        assert!(config.validate().is_err());
        config.listen = None;
        config.listen_data = Some("127.0.0.1:7000".parse().unwrap());
        assert!(config.validate().is_err());
        config.listen = Some("127.0.0.1:9000".parse().unwrap());
        config.listen_data = Some("127.0.0.1:9100".parse().unwrap());
        let warnings = config.startup_warnings();
        assert!(
            warnings[0].contains("data on 127.0.0.1:9100"),
            "{warnings:?}"
        );
    }

    #[test]
    #[cfg(feature = "rdma")]
    fn rdma_requires_a_concrete_data_listener_address() {
        let mut config = Config::defaults();
        config.rdma = true;
        for wildcard in ["0.0.0.0:9200", "[::]:9200"] {
            config.listen = Some(wildcard.parse().unwrap());
            let error = config.validate().unwrap_err().to_string();
            assert!(error.contains("set --listen-data"), "{error}");
        }
        config.listen_data = Some("172.16.1.6:9201".parse().unwrap());
        config.validate().unwrap();
    }

    #[test]
    fn rdma_is_experimental_and_never_combined_with_tls() {
        let mut config = Config::defaults();
        config.listen = Some("127.0.0.1:9200".parse().unwrap());
        config.rdma = true;
        if cfg!(feature = "rdma") {
            config.validate().unwrap();
            let warnings = config.startup_warnings();
            assert!(warnings.contains(&"selene: warning: RDMA enabled (experimental)".to_string()));
            config.tls_cert = Some("/c".into());
            config.tls_key = Some("/k".into());
            let error = config.validate().unwrap_err().to_string();
            assert!(error.contains("not encrypted"), "{error}");
        } else {
            let error = config.validate().unwrap_err().to_string();
            assert!(error.contains("rdma"), "{error}");
        }
    }

    #[test]
    fn tls_client_ca_requires_server_tls_and_auth_token_file_requires_listen() {
        let mut config = Config::defaults();
        config.listen = Some("127.0.0.1:9200".parse().unwrap());
        config.tls_client_ca = Some("/ca.pem".into());
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains("--tls-client-ca"), "{err}");

        config.tls_cert = Some("/srv.pem".into());
        config.tls_key = Some("/srv.key".into());
        config.validate().unwrap();

        let mut config = Config::defaults();
        config.auth_token_file = Some("/tok".into());
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains("--auth-token-file"), "{err}");

        config.listen = Some("127.0.0.1:9200".parse().unwrap());
        config.validate().unwrap();
        config.tls_cert = Some("/srv.pem".into());
        config.tls_key = Some("/srv.key".into());
        config.tls_client_ca = Some("/ca.pem".into());
        config.validate().unwrap();
    }

    #[test]
    fn startup_warnings_describe_network_authentication_mode() {
        let mut config = Config::defaults();
        config.listen = Some("127.0.0.1:9200".parse().unwrap());
        let unauth_plain = config.startup_warnings();
        assert!(
            unauth_plain[0].contains("plaintext")
                && unauth_plain[0].contains("unauthenticated")
                && unauth_plain[0].contains("--tls-client-ca")
                && unauth_plain[0].contains("--auth-token-file"),
            "{unauth_plain:?}"
        );

        config.auth_token_file = Some("/tok".into());
        let token_plain = config.startup_warnings();
        assert!(
            token_plain[0].contains("plaintext")
                && token_plain[0].contains("token auth")
                && !token_plain[0].contains("unauthenticated"),
            "{token_plain:?}"
        );

        config.auth_token_file = None;
        config.tls_cert = Some("/srv.pem".into());
        config.tls_key = Some("/srv.key".into());
        let unauth_tls = config.startup_warnings();
        assert!(
            unauth_tls[0].contains("TLS") && unauth_tls[0].contains("unauthenticated"),
            "{unauth_tls:?}"
        );

        config.tls_client_ca = Some("/ca.pem".into());
        let mtls = config.startup_warnings();
        assert!(
            mtls[0].contains("TLS")
                && mtls[0].contains("mTLS")
                && !mtls[0].contains("unauthenticated"),
            "{mtls:?}"
        );

        config.auth_token_file = Some("/tok".into());
        let both = config.startup_warnings();
        assert!(
            both[0].contains("TLS")
                && both[0].contains("mTLS+token auth")
                && !both[0].contains("unauthenticated"),
            "{both:?}"
        );
    }
}
