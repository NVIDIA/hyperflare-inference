/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

#![cfg(target_os = "linux")]

use std::{
    fs,
    net::{SocketAddr, TcpListener},
    os::unix::fs::{MetadataExt, PermissionsExt},
    os::unix::process::ExitStatusExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::{Duration, Instant},
};

static COUNTER: AtomicU64 = AtomicU64::new(0);

fn unique_name(label: &str) -> String {
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("flare-selene-{label}-{}-{n}", std::process::id())
}

fn free_address() -> SocketAddr {
    TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
}

fn wait_until(mut condition: impl FnMut() -> bool) {
    let deadline = Instant::now() + Duration::from_secs(60);
    while !condition() {
        assert!(Instant::now() < deadline, "timed out waiting for condition");
        thread::sleep(Duration::from_millis(20));
    }
}

struct ShmCleanup {
    dir: PathBuf,
    lock: PathBuf,
}

impl ShmCleanup {
    fn new(name: &str, socket: &Path) -> Self {
        let mut config = selene_manager::config::Config::defaults();
        config.name = name.to_owned();
        config.socket = socket.to_path_buf();
        let dir = config.shm_directory().unwrap();
        let lock = Path::new(selene_manager::local::SHM_ROOT).join(format!("{name}.lock"));
        Self { dir, lock }
    }
}

impl Drop for ShmCleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
        let _ = fs::remove_file(&self.lock);
    }
}

fn flare_bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_flare"))
}

#[test]
fn selene_and_cache_server_alias_show_help() {
    for subcommand in ["selene", "cache-server"] {
        let output = flare_bin().args([subcommand, "--help"]).output().unwrap();
        assert!(
            output.status.success(),
            "{subcommand} --help failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("--socket"), "{stdout}");
        assert!(stdout.contains("--memory"), "{stdout}");
        assert!(stdout.contains("--staging"), "{stdout}");
        assert!(stdout.contains("--nvme"), "{stdout}");
        assert!(stdout.contains("--listen"), "{stdout}");
        assert!(stdout.contains("Global --config is not used"), "{stdout}");
    }
    let top = flare_bin().arg("--help").output().unwrap();
    assert!(top.status.success());
    let stdout = String::from_utf8_lossy(&top.stdout);
    assert!(stdout.contains("selene"), "{stdout}");
    assert!(stdout.contains("cache-server"), "{stdout}");
}

#[test]
fn selene_rejects_global_config_flag() {
    for args in [
        ["--config", "/tmp/nonexistent-flare.toml", "selene"],
        ["selene", "--config", "/tmp/nonexistent-flare.toml"],
    ] {
        let output = flare_bin().args(args).output().unwrap();
        assert!(!output.status.success(), "{args:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("--config"), "{args:?}: {stderr}");
    }
}

#[test]
fn duplicate_pool_name_emits_failed_phase_row() {
    let base = std::env::temp_dir().join(unique_name("dup-pool"));
    fs::create_dir_all(base.join("run")).unwrap();
    let socket1 = base.join("run/one.sock");
    let socket2 = base.join("run/two.sock");
    let name = unique_name("dup-pool");
    let _shm = ShmCleanup::new(&name, &socket1);
    let mut first = flare_bin()
        .args([
            "selene",
            "--name",
            &name,
            "--socket",
            socket1.to_str().unwrap(),
            "--memory",
            "8M",
            "--staging",
            "8M",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_until(|| socket1.exists());
    let second = flare_bin()
        .args([
            "selene",
            "--name",
            &name,
            "--socket",
            socket2.to_str().unwrap(),
            "--memory",
            "8M",
            "--staging",
            "8M",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    unsafe {
        libc::kill(first.id() as i32, libc::SIGTERM);
    }
    assert!(first.wait().unwrap().success());
    assert!(!second.status.success());
    let stderr = String::from_utf8_lossy(&second.stderr);
    assert!(
        stderr.contains("[  FAILED  ] Acquire pool lock."),
        "expected FAILED Acquire pool lock row: {stderr}"
    );
    assert!(stderr.contains("already in use"), "{stderr}");
    let _ = fs::remove_dir_all(base);
}

#[test]
fn rdma_with_tls_is_refused_at_startup_with_the_reason() {
    let dir = std::env::temp_dir().join(unique_name("rdma"));
    fs::create_dir_all(&dir).unwrap();
    let cert = dir.join("cert.pem");
    let key = dir.join("key.pem");
    fs::write(&cert, b"dummy").unwrap();
    fs::write(&key, b"dummy").unwrap();
    let socket = dir.join("run/m.sock");
    let output = flare_bin()
        .args([
            "selene",
            "--socket",
            socket.to_str().unwrap(),
            "--memory",
            "8M",
            "--staging",
            "8M",
            "--listen",
            "127.0.0.1:0",
            "--rdma",
            "--tls-cert",
            cert.to_str().unwrap(),
            "--tls-key",
            key.to_str().unwrap(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .output()
        .unwrap();
    assert!(!output.status.success());
    let text = String::from_utf8_lossy(&output.stderr);
    if cfg!(feature = "rdma") {
        assert!(text.contains("not encrypted"), "{text}");
    } else {
        assert!(text.contains("`rdma` feature"), "{text}");
    }
    assert!(!socket.exists(), "nothing was started");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn startup_names_each_option_that_widens_the_exposure() {
    let dir = std::env::temp_dir().join(unique_name("warn"));
    fs::create_dir_all(&dir).unwrap();
    let socket = dir.join("run/m.sock");
    let address = free_address();
    let name = unique_name("warn");
    let _shm = ShmCleanup::new(&name, &socket);
    let mut child = flare_bin()
        .args([
            "selene",
            "--name",
            &name,
            "--socket",
            socket.to_str().unwrap(),
            "--memory",
            "8M",
            "--staging",
            "8M",
            "--listen",
            &address.to_string(),
            "--listen-data",
            &free_address().to_string(),
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_until(|| socket.exists());
    let stderr = child.stderr.take().unwrap();
    let (lines, seen) = std::sync::mpsc::channel();
    thread::spawn(move || {
        use std::io::BufRead;
        for line in std::io::BufReader::new(stderr)
            .lines()
            .map_while(|l| l.ok())
        {
            if lines.send(line).is_err() {
                return;
            }
        }
    });
    let mut text = String::new();
    let deadline = Instant::now() + Duration::from_secs(60);
    while !(text.contains("warning: network listening enabled on") && text.contains("plaintext"))
        && Instant::now() < deadline
    {
        if let Ok(line) = seen.recv_timeout(Duration::from_millis(100)) {
            text.push_str(&line);
            text.push('\n');
        }
    }
    unsafe { libc::kill(child.id() as i32, libc::SIGTERM) };
    let status = child.wait().unwrap();
    assert!(status.success(), "{status:?}");
    while let Ok(line) = seen.recv_timeout(Duration::from_millis(200)) {
        text.push_str(&line);
        text.push('\n');
    }
    assert!(
        text.contains("warning: network listening enabled on") && text.contains("plaintext"),
        "{text}"
    );
    assert!(!text.contains("RDMA"), "{text}");
    let _ = fs::remove_dir_all(dir);
}

#[test]
fn signal_handling_and_boot_rows_work_via_cache_server_alias_without_home() {
    let base = std::env::temp_dir().join(unique_name("signal"));
    fs::create_dir_all(base.join("run")).unwrap();
    let socket = base.join("run/manager.sock");
    let name = unique_name("signal");
    let _shm = ShmCleanup::new(&name, &socket);
    let child = flare_bin()
        .env_remove("HOME")
        .args([
            "cache-server",
            "--name",
            &name,
            "--socket",
            socket.to_str().unwrap(),
            "--memory",
            "8M",
            "--staging",
            "8M",
        ])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_until(|| socket.exists());
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    let output = child.wait_with_output().unwrap();
    let log = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{:?}: {log}", output.status);
    assert!(!socket.exists());
    // Redirected stderr gets plain-text boot and shutdown rows without ANSI escapes.
    assert!(!log.contains("\x1b["), "unexpected ANSI escapes in non-TTY log: {log}");
    assert!(log.contains("Validate configuration"), "{log}");
    assert!(log.contains("Open shared memory"), "{log}");
    assert!(log.contains("Start cache server"), "{log}");
    assert!(log.contains("Startup complete"), "{log}");
    assert!(log.contains("Shut down cache server"), "{log}");
    let _ = fs::remove_dir_all(base);
}

#[test]
fn sigkill_never_blocks_a_restart_on_the_same_instance() {
    let base = std::env::temp_dir().join(unique_name("sigkill"));
    fs::create_dir_all(base.join("run")).unwrap();
    let socket = base.join("run/manager.sock");
    let name = unique_name("sigkill");
    let _shm = ShmCleanup::new(&name, &socket);
    let spawn = |stderr: &str| {
        flare_bin()
            .args([
                "selene",
                "--name",
                &name,
                "--socket",
                socket.to_str().unwrap(),
                "--memory",
                "8M",
                "--staging",
                "8M",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::from(fs::File::create(base.join(stderr)).unwrap()))
            .spawn()
            .unwrap()
    };

    let mut first = spawn("first.err");
    wait_until(|| socket.exists());
    unsafe {
        libc::kill(first.id() as i32, libc::SIGKILL);
    }
    let status = first.wait().unwrap();
    assert_eq!(status.signal(), Some(libc::SIGKILL));
    assert!(
        socket.exists(),
        "the killed manager leaves its socket behind"
    );
    let mut config = selene_manager::config::Config::dram_only(socket.clone(), 8 * 1024 * 1024);
    config.name = name.clone();
    let directory = config.shm_directory().unwrap();
    let before = |file: &str| fs::metadata(directory.join(file)).unwrap().ino();
    let (arena, staging) = (before("arena"), before("staging"));
    fs::write(directory.join("generation.tmp"), b"debris").unwrap();
    let mut restarted = spawn("second.err");
    wait_until(|| std::os::unix::net::UnixStream::connect(&socket).is_ok());
    assert!(
        restarted.try_wait().unwrap().is_none(),
        "the restarted manager must stay up"
    );
    unsafe {
        libc::kill(restarted.id() as i32, libc::SIGTERM);
    }
    let status = restarted.wait().unwrap();
    assert!(status.success(), "{status:?}");
    assert!(!socket.exists());
    let log = fs::read_to_string(base.join("second.err")).unwrap();
    let shm_ok = log
        .find("[    OK    ] Open shared memory.")
        .unwrap_or_else(|| panic!("missing Open shared memory OK row: {log}"));
    let reclaim_pos = log
        .find("reclaimed stale instance")
        .unwrap_or_else(|| panic!("missing reclaim log: {log}"));
    let reuse_pos = log
        .find("reused its shared regions")
        .unwrap_or_else(|| panic!("missing reuse log: {log}"));
    assert!(log.contains("(1 files)"), "missing reclaim count: {log}");
    assert!(
        reclaim_pos > shm_ok && reuse_pos > shm_ok,
        "shared-memory notices must print after Open shared memory finishes:\n{log}"
    );
    assert!(!directory.join("generation.tmp").exists());
    assert_eq!((before("arena"), before("staging")), (arena, staging));
    let _ = fs::remove_dir_all(base);
}

#[test]
fn socket_directory_modes() {
    let base = std::env::temp_dir().join(unique_name("socket-mode"));
    fs::create_dir_all(&base).unwrap();
    fs::set_permissions(&base, fs::Permissions::from_mode(0o755)).unwrap();
    let spawn = |name: &str, socket: &Path| {
        flare_bin()
            .args([
                "selene",
                "--name",
                name,
                "--socket",
                socket.to_str().unwrap(),
                "--memory",
                "8M",
                "--staging",
                "8M",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap()
    };
    let socket = base.join("manager.sock");
    let name = unique_name("socket-mode");
    let _shm = ShmCleanup::new(&name, &socket);
    let mut child = spawn(&name, &socket);
    wait_until(|| socket.exists());
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    assert!(child.wait().unwrap().success());
    let mode = fs::metadata(&base).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o755, "an existing socket directory keeps its mode");

    let directory = base.join("run");
    let socket = directory.join("manager.sock");
    let mut child = spawn(&name, &socket);
    wait_until(|| socket.exists());
    unsafe {
        libc::kill(child.id() as i32, libc::SIGTERM);
    }
    assert!(child.wait().unwrap().success());
    let mode = fs::metadata(&directory).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o770, "a created socket directory gets 0770");
    let _ = fs::remove_dir_all(base);
}
