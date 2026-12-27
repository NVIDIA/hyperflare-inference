/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Selene prefix-cache pool server command (`flare selene` / `flare cache-server`) and boot
//! progress rendering.

#[cfg(any(target_os = "linux", test))]
mod banner;

use crate::cli::SeleneArgs;

#[cfg(target_os = "linux")]
pub fn run(args: SeleneArgs) -> Result<(), Box<dyn std::error::Error>> {
    use flare_helios::startup::{Phase, StartupProgress};
    use selene_manager::control::{self, StartupObserver};
    use std::{
        io::{IsTerminal, Write},
        sync::{Arc, atomic::AtomicBool},
    };

    let config = build_config(args);

    let terminal = std::io::stderr().is_terminal()
        && !std::env::var("TERM").is_ok_and(|term| term == "dumb");
    if terminal {
        let width = terminal_width();
        let mut out = std::io::stderr().lock();
        let _ = out.write_all(banner::render(width).as_bytes());
        let _ = out.flush();
    }

    let progress = StartupProgress::stderr_rows();

    struct ProgressObserver {
        progress: StartupProgress,
        active: Option<(Phase, u64)>,
    }

    impl StartupObserver for ProgressObserver {
        fn begin_phase(&mut self, label: &str, total: Option<u64>) {
            // Abandon any unclosed phase cleanly before opening the next one.
            self.active.take();
            self.active = Some((self.progress.phase(label, total), 0));
        }

        fn update_phase(&mut self, detail: &str, counts: Option<(u64, u64)>) {
            if let Some((phase, last_completed)) = self.active.as_mut() {
                if let Some((done, total)) = counts {
                    phase.set_total(Some(total));
                    let delta = done.saturating_sub(*last_completed);
                    if delta > 0 {
                        phase.advance(delta);
                        *last_completed = done;
                    }
                }
                phase.detail(detail);
            }
        }

        fn finish_phase(&mut self, detail: &str) {
            if let Some((phase, _)) = self.active.take() {
                phase.finish(detail);
            }
        }

        fn fail_phase(&mut self, detail: &str) {
            let phase = self
                .active
                .take()
                .map(|(phase, _)| phase)
                .unwrap_or_else(|| self.progress.phase("Cache server", None));
            phase.detail(detail);
            drop(phase);
        }

        fn ready(&mut self) {
            self.progress.complete();
        }
    }

    let observer = ProgressObserver {
        progress,
        active: None,
    };
    control::serve_with_observer(config, Arc::new(AtomicBool::new(false)), observer)?;
    Ok(())
}

#[cfg(target_os = "linux")]
fn build_config(args: SeleneArgs) -> selene_manager::config::Config {
    let mut config = selene_manager::config::Config::defaults();
    config.name = args.name;
    match args.socket {
        Some(socket) => {
            config.socket = socket;
            config.socket_explicit = true;
        }
        None => {
            config.socket = selene_manager::config::Config::default_socket(&config.name);
            config.socket_explicit = false;
        }
    }
    config.root = args.root;
    config.memory = args.memory;
    config.nvme = args.nvme;
    config.staging = args.staging;
    config.listen = args.listen;
    config.listen_data = args.listen_data;
    config.tls_cert = args.tls_cert;
    config.tls_key = args.tls_key;
    config.tls_client_ca = args.tls_client_ca;
    config.auth_token_file = args.auth_token_file;
    config.rdma = args.rdma;
    config.max_age = args.max_age;
    config.metrics = args.metrics;
    config
}

#[cfg(target_os = "linux")]
fn terminal_width() -> usize {
    let mut size: libc::winsize = unsafe { std::mem::zeroed() };
    // SAFETY: TIOCGWINSZ queries stderr terminal columns when connected to a tty.
    if unsafe { libc::ioctl(libc::STDERR_FILENO, libc::TIOCGWINSZ, &mut size) } == 0
        && size.ws_col > 0
    {
        size.ws_col as usize
    } else {
        banner::WIDTH
    }
}

#[cfg(not(target_os = "linux"))]
pub fn run(_args: SeleneArgs) -> Result<(), Box<dyn std::error::Error>> {
    Err("`flare selene` requires Linux".into())
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::cli::{Cli, Command};
    use clap::Parser;
    use std::path::PathBuf;
    use std::time::Duration;

    #[test]
    fn selene_args_build_config_with_expected_defaults_and_overrides() {
        let Cli {
            command: Command::Selene(defaults),
            ..
        } = Cli::try_parse_from(["flare", "selene"]).unwrap()
        else {
            panic!("expected Selene command");
        };
        let cfg = build_config(defaults);
        assert_eq!(cfg.name, "default");
        assert_eq!(cfg.socket, PathBuf::from("/run/selene/default.sock"));
        assert!(!cfg.socket_explicit);
        assert_eq!(cfg.memory, 1 << 30);
        assert_eq!(cfg.staging, 4 << 30);
        assert_eq!(cfg.nvme, 0);
        assert!(cfg.root.is_none());
        assert_eq!(cfg.max_age, Duration::ZERO);
        cfg.validate().unwrap();

        let Cli {
            command: Command::Selene(custom),
            ..
        } = Cli::try_parse_from([
            "flare",
            "cache-server",
            "--name",
            "pool-a",
            "--root",
            "/var/lib/selene",
            "--memory",
            "8G",
            "--nvme",
            "256G",
            "--staging",
            "512M",
            "--max-age",
            "30m",
            "--metrics",
            "127.0.0.1:9108",
        ])
        .unwrap()
        else {
            panic!("expected Selene command via cache-server alias");
        };
        let cfg = build_config(custom);
        assert_eq!(cfg.name, "pool-a");
        assert_eq!(cfg.socket, PathBuf::from("/run/selene/pool-a.sock"));
        assert!(!cfg.socket_explicit);
        assert_eq!(cfg.root, Some(PathBuf::from("/var/lib/selene")));
        assert_eq!(cfg.memory, 8 << 30);
        assert_eq!(cfg.nvme, 256 << 30);
        assert_eq!(cfg.staging, 512 << 20);
        assert_eq!(cfg.max_age, Duration::from_secs(1800));
        assert_eq!(cfg.metrics, Some("127.0.0.1:9108".parse().unwrap()));
        cfg.validate().unwrap();
    }
}
