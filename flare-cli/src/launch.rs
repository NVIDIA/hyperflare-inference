/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Launch explicitly ordered peer agents while rank zero serves in this process.

use crate::{
    agent_client::Client,
    cli::Run,
    fabric::Failure,
    orbit::{
        self, frame,
        grant::{Core, Grant, Member, RendezvousAddress, Signed, parse_rendezvous_address},
        session::Session,
        store::Node,
    },
};
use flare_helios::execution::roce_fabric::Shape;
use flare_helios::runtime_core::{self, AuthorizedCore, Publisher};
use serde_json::{Value, json};
use std::{
    fs::File,
    net::{SocketAddr, TcpStream},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant},
};

pub(crate) fn primary_path(path: &Path) -> PathBuf {
    if path.is_dir() {
        path.join("model.safetensors")
    } else {
        path.to_path_buf()
    }
}

fn resolve_rendezvous(local: SocketAddr, address: Option<&str>) -> Result<String, Failure> {
    let mut addr = local;
    let Some(address) = address else {
        addr.set_port(29800);
        return Ok(addr.to_string());
    };
    match parse_rendezvous_address(address)? {
        RendezvousAddress::Wildcard { port } => {
            addr.set_port(port);
            Ok(addr.to_string())
        }
        RendezvousAddress::Concrete => Ok(address.to_owned()),
    }
}

pub struct Peers {
    client: Client,
    group: String,
    nodes: Vec<Node>,
    sockets: Vec<TcpStream>,
    workers: Vec<thread::JoinHandle<()>>,
    ended: mpsc::Receiver<Result<(), String>>,
    remaining: usize,
    rendezvous_token: Option<[u8; 32]>,
}
fn peer_serving_options(args: &Run, cli_adapter_dirs: &[PathBuf]) -> Vec<String> {
    let mut serving = args.serving.rank_options(Shape::Mesh);
    for dir in cli_adapter_dirs {
        serving.push("--adapter-dir".into());
        serving.push(dir.display().to_string());
    }
    if args.hub.offline {
        serving.push("--offline".into());
    }
    if args.stage_only {
        serving.push("--stage-only".into());
    }
    serving
}

impl Peers {
    /// Return the ephemeral rendezvous authentication token shared with peer agents, if every
    /// peer advertised `rendezvous_auth`.
    pub fn rendezvous_token(&self) -> Option<&[u8; 32]> {
        self.rendezvous_token.as_ref()
    }

    pub fn start(
        args: &mut Run,
        cli_adapter_dirs: &[PathBuf],
        core: &AuthorizedCore,
        publisher: &Publisher,
        path: &Path,
    ) -> Result<Self, Failure> {
        let (world, export) =
            runtime_core::core_cluster(core).ok_or("--hosts requires a multi-host core")?;
        if args.rank.is_some_and(|rank| rank != 0) || args.hosts.len() + 1 != world {
            return Err(format!(
                "--hosts requires {} peer agents in rank order; rank zero runs locally",
                world - 1
            )
            .into());
        }
        validate_launch_roce(args, core, world)?;
        let client = Client::open(args.agents_file.as_deref(), args.controller_key.as_deref())?;
        let nodes = client.peers(&args.hosts)?;
        let mut sessions = Vec::new();
        let mut all_rendezvous_auth = true;
        let mut members = vec![Member {
            rank: 0,
            name: orbit::hostname(),
            public_key: client.key.public().to_hex(),
            address: String::new(),
            gpus: Vec::new(),
            rank_bytes: None,
        }];
        for (index, node) in nodes.iter().enumerate() {
            let (mut session, hello) = client.node_session(node)?;
            hello.installed_executable()?;
            if !args.stage_only && (args.roce_ring || args.roce_chain) {
                hello.require_roce_hairpin()?;
            }
            all_rendezvous_auth &= hello.rendezvous_auth;
            let status: Value =
                serde_json::from_slice(&session.request(frame::STATUS, &json!({}))?)?;
            let mut gpus = Vec::new();
            for &index in &args.gpus {
                let gpu = status["gpus"]
                    .as_array()
                    .and_then(|gpus| {
                        gpus.iter()
                            .find(|g| g["index"].as_i64() == Some(index as i64))
                    })
                    .ok_or_else(|| format!("{} has no GPU {index}", node.name))?;
                if !gpu["group"].is_null() {
                    return Err(format!("{} GPU {index} is in use", node.name).into());
                }
                gpus.push(
                    gpu["uuid"]
                        .as_str()
                        .ok_or("agent GPU lacks UUID")?
                        .to_owned(),
                );
            }
            members.push(Member {
                rank: index + 1,
                name: node.name.clone(),
                public_key: node.public_key.clone(),
                address: node.address.clone(),
                gpus,
                rank_bytes: None,
            });
            sessions.push(session);
        }
        let local = sessions
            .first()
            .ok_or("--hosts requires at least one peer agent")?
            .addresses()?
            .0;
        let rendezvous = resolve_rendezvous(local, args.rendezvous.as_deref())?;
        args.rendezvous = Some(rendezvous.clone());
        args.rank = Some(0);
        let issued = orbit::now();
        let group = format!("manual-{}-{}", issued, orbit::hex(&orbit::random(4)?));
        let serving = peer_serving_options(args, cli_adapter_dirs);
        let rendezvous_token: Option<[u8; 32]> = if all_rendezvous_auth {
            let bytes = orbit::random(32)?;
            Some(bytes.try_into().expect("32 random bytes"))
        } else {
            eprintln!(
                "warning: multi-host serving rendezvous is unauthenticated because one or more agents do not advertise rendezvous_auth; upgrade agents with `flare agent install`"
            );
            None
        };
        let primary = primary_path(path);
        let grant = Grant {
            group: group.clone(),
            name: String::new(),
            core: Core {
                export,
                length: File::open(&primary)?.metadata()?.len(),
                files: vec![
                    primary
                        .file_name()
                        .and_then(|s| s.to_str())
                        .ok_or("core filename must be UTF-8")?
                        .to_owned(),
                ],
                source: None,
                envelope_digest: core.envelope_digest(),
                tensor_parallel: core
                    .identity()
                    .ok()
                    .map(|id| id.tensor_parallel)
                    .filter(|&tp| tp > 0),
                // Only pin the peer grant when the caller explicitly requested `--deployment`;
                // otherwise leave peer launch unpinned so rank zero can renegotiate a deployment
                // across heterogeneous peer capabilities during cluster bootstrap.
                deployment_id: args.deployment.clone(),
            },
            members,
            rendezvous,
            serving,
            rank_zero: Vec::new(),
            roce_ring: args.roce_ring,
            roce_chain: args.roce_chain,
            roce_hairpin: crate::cluster::Shape::from_flags(
                args.roce_ring,
                args.roce_chain,
                args.roce_proxy,
            )
            .is_hairpin(),
            spec_digest: None,
            rendezvous_token: rendezvous_token.as_ref().map(|t| orbit::hex(t)),
            transfer_fabric: None,
            single_host: false,
            issued,
            expires: issued + 600,
        };
        let signed = Signed::sign(&client.key, &grant)?;
        let (sender, ended) = mpsc::channel();
        let mut peers = Self {
            client,
            group,
            nodes: Vec::new(),
            sockets: Vec::new(),
            workers: Vec::new(),
            ended,
            remaining: 0,
            rendezvous_token,
        };
        for (index, (node, mut session)) in nodes.into_iter().zip(sessions).enumerate() {
            let rank = index + 1;
            // The agent can start the rank even if its RUN reply never arrives.
            peers.nodes.push(node.clone());
            session.request(
                frame::RUN,
                &json!({"grant": signed, "rank": rank, "publisher": publisher}),
            )?;
            peers.sockets.push(session.try_clone_stream()?);
            let sender = sender.clone();
            eprintln!("Started rank {rank} on {}", node.name);
            let worker = thread::Builder::new().spawn(move || {
                run_output_worker(rank, &node.name, &crate::STOP, sender, || {
                    output(&mut session, rank, &node.name)
                });
            })?;
            peers.workers.push(worker);
            peers.remaining += 1;
        }
        Ok(peers)
    }

    /// The local rank has drained; require every agent to observe a successful peer exit.
    pub fn finish(mut self) -> Result<(), Failure> {
        let deadline = Instant::now() + Duration::from_secs(30);
        while self.remaining > 0 {
            let result = self
                .ended
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|_| "peer agents did not report exit after rank zero drained")?;
            self.remaining -= 1;
            result?;
        }
        let mut result = Ok(());
        for worker in self.workers.drain(..) {
            if worker.join().is_err() {
                result = Err("agent output worker panicked".into());
            }
        }
        self.nodes.clear();
        result
    }
}

fn stop_nodes_in_parallel<T: Sync>(nodes: &[T], stop: impl Fn(&T) + Sync) {
    if nodes.len() <= 1 {
        for node in nodes {
            stop(node);
        }
        return;
    }
    let stop = &stop;
    thread::scope(|scope| {
        let mut fallback = Vec::new();
        for node in nodes {
            if thread::Builder::new()
                .name("flare-peer-stop".into())
                .spawn_scoped(scope, move || stop(node))
                .is_err()
            {
                fallback.push(node);
            }
        }
        for node in fallback {
            stop(node);
        }
    });
}

impl Drop for Peers {
    fn drop(&mut self) {
        let client = &self.client;
        let group = self.group.as_str();
        stop_nodes_in_parallel(&self.nodes, |node| {
            let result = client.node_session(node).and_then(|(mut session, _)| {
                session.request(frame::STOP, &json!({"group": group}))
            });
            if let Err(e) = result {
                eprintln!("{}: could not stop peer: {e}", node.name);
            }
        });
        for socket in &self.sockets {
            let _ = socket.shutdown(std::net::Shutdown::Both);
        }
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

fn run_output_worker(
    rank: usize,
    name: &str,
    stop: &AtomicBool,
    sender: mpsc::Sender<Result<(), String>>,
    run: impl FnOnce() -> Result<(), String>,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(run))
        .unwrap_or_else(|_| Err(format!("rank {rank} on {name} output worker panicked")));
    if result.is_err() {
        stop.store(true, Ordering::Release);
    }
    let _ = sender.send(result);
}

fn output(session: &mut Session, rank: usize, name: &str) -> Result<(), String> {
    session
        .set_read_timeout(Some(Duration::from_secs(90)))
        .map_err(|e| e.to_string())?;
    loop {
        match session
            .read_frame()
            .map_err(|e| format!("rank {rank} on {name}: {e}"))?
        {
            (frame::LOG, line) if line.is_empty() => {}
            (frame::LOG, line) => {
                eprintln!("[rank {rank} {name}] {}", String::from_utf8_lossy(&line))
            }
            (frame::EXIT, code) => {
                let code = <[u8; 4]>::try_from(code.as_slice())
                    .map(i32::from_le_bytes)
                    .map_err(|_| "malformed agent exit status")?;
                return if code == 0 {
                    Ok(())
                } else {
                    Err(format!("rank {rank} on {name} exited with status {code}"))
                };
            }
            (frame::ERROR, message) => return Err(String::from_utf8_lossy(&message).into_owned()),
            (tag, _) => return Err(format!("unexpected agent frame {tag}")),
        }
    }
}

fn validate_launch_roce(args: &Run, core: &AuthorizedCore, world: usize) -> Result<(), Failure> {
    if !args.stage_only {
        let shape = Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy);
        shape
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        shape
            .validate_serving_collectives(runtime_core::core_requires_closed_ring_proxy(core))
            .map_err(|e| e.to_string())?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn rendezvous_defaults_and_wildcards_preserve_the_local_scope() {
        let local = SocketAddr::from(([10, 0, 0, 1], 12345));
        assert_eq!(resolve_rendezvous(local, None).unwrap(), "10.0.0.1:29800");
        let local = SocketAddr::V6(std::net::SocketAddrV6::new(
            "fe80::1".parse().unwrap(),
            12345,
            0,
            7,
        ));
        assert_eq!(
            resolve_rendezvous(local, None).unwrap(),
            "[fe80::1%7]:29800"
        );
        for address in ["0.0.0.0:30000", "[::]:30000", "[::ffff:0.0.0.0]:30000"] {
            assert_eq!(
                resolve_rendezvous(local, Some(address)).unwrap(),
                "[fe80::1%7]:30000",
                "{address}"
            );
        }
    }

    #[test]
    fn concrete_rendezvous_hosts_pass_through_unchanged() {
        let local = SocketAddr::from(([10, 0, 0, 1], 12345));
        for address in [
            "10.0.0.2:30000",
            "node0.local:30000",
            "[fd00::1]:30000",
            "[fe80::1%7]:30000",
        ] {
            assert_eq!(resolve_rendezvous(local, Some(address)).unwrap(), address);
        }
    }

    #[test]
    fn rendezvous_rejects_invalid_hosts_and_ports() {
        let local = SocketAddr::from(([10, 0, 0, 1], 12345));
        for address in [
            "node0",
            "node0:",
            "node0:abc",
            "node0:+29800",
            "[fd00::1]:+30000",
            "node0:65536",
            "node0:0",
            "0.0.0.0:0",
            "-flag:29800",
            "-:29800",
            ":29800",
            " :29800",
            "node0 :29800",
            " 0.0.0.0:29800",
            "node\n0:29800",
            "[]:29800",
            "[[::]]:29800",
            "[:::29800",
            "::]:29800",
            "[node0]:29800",
            "[::%0]:30000",
            "[::%7]:30000",
            "[::ffff:0.0.0.0%7]:30000",
            "[fe80::1%]:30000",
            "[fe80::1%eth0]:30000",
            "[fe80::1%4294967296]:30000",
            "[fe80::1%a%b]:30000",
            "node[0:29800",
            "node]0:29800",
            "::1:29800",
        ] {
            assert!(
                resolve_rendezvous(local, Some(address)).is_err(),
                "{address}"
            );
        }
    }

    #[test]
    fn worker_panic_sets_stop_and_reports_failure() {
        let stop = AtomicBool::new(false);
        let (sender, ended) = mpsc::channel();
        run_output_worker(1, "peer", &stop, sender, || panic!("output failed"));
        assert!(stop.load(Ordering::Acquire));
        assert_eq!(
            ended.try_recv().unwrap().unwrap_err(),
            "rank 1 on peer output worker panicked"
        );
    }

    fn parse_run(args: &[&str]) -> Run {
        match crate::cli::Cli::try_parse_from(args).unwrap().command {
            crate::cli::Command::Run(run) => *run,
            other => panic!("expected Run, got {other:?}"),
        }
    }

    fn validate_launch_roce_world(args: &Run, world: usize) -> Result<(), Failure> {
        if !args.stage_only {
            Shape::from_flags(args.roce_ring, args.roce_chain, args.roce_proxy)
                .validate_serving_world(world)
                .map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    #[test]
    fn manual_hosts_rejects_six_rank_hairpin_serving_but_allows_proxy_and_stage_only() {
        let ring6 = parse_run(&["flare", "run", "m.safetensors", "--roce-ring"]);
        let err = validate_launch_roce_world(&ring6, 6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("at most 4 ranks"), "{err}");
        assert!(validate_launch_roce_world(&ring6, 4).is_ok());

        let chain6 = parse_run(&["flare", "run", "m.safetensors", "--roce-chain"]);
        let err = validate_launch_roce_world(&chain6, 6)
            .unwrap_err()
            .to_string();
        assert!(err.contains("at most 4 ranks"), "{err}");

        let ring_proxy = parse_run(&[
            "flare",
            "run",
            "m.safetensors",
            "--roce-ring",
            "--roce-proxy",
        ]);
        assert!(validate_launch_roce_world(&ring_proxy, 6).is_ok());

        let ring_stage = parse_run(&[
            "flare",
            "run",
            "m.safetensors",
            "--roce-ring",
            "--stage-only",
        ]);
        assert!(validate_launch_roce_world(&ring_stage, 6).is_ok());
    }

    fn with_legacy_peer(
        acknowledge_run: bool,
        exercise: impl FnOnce(&dyn Fn(&[&str]) -> Result<Peers, Failure>),
    ) -> (Vec<Grant>, Vec<String>) {
        use crate::orbit::{
            PROTOCOL_VERSION,
            agent::{Hello, exchange_hello},
            identity::Key,
            store::{Node, Orbit},
        };
        use std::{collections::BTreeMap, net::TcpListener, sync::Arc};

        let temp = tempfile::tempdir().unwrap();
        let (core_dir, authorized, publisher) =
            crate::distribution::cache_tests::fixture_authorized(temp.path(), "manual-stage", 2);
        let primary = core_dir.join("model.safetensors");

        let controller_key_path = temp.path().join("controller.key");
        let _controller_key = Key::load_or_create(&controller_key_path).unwrap();
        let agent_key = Key::from_seed(&[52; 32]).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap().to_string();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_thread = stop.clone();
        let (grant_sender, grants) = mpsc::channel();
        let (stop_sender, stopped) = mpsc::channel();
        let agent_thread = thread::spawn(move || {
            let mut workers = Vec::new();
            while let Ok((stream, _)) = listener.accept() {
                if stop_thread.load(Ordering::Acquire) {
                    drop(stream);
                    break;
                }
                let key = Key::from_seed(&[52; 32]).unwrap();
                let grant_sender = grant_sender.clone();
                let stop_sender = stop_sender.clone();
                workers.push(thread::spawn(move || {
                    let Ok(mut session) = Session::accept(stream, &key) else {
                        return;
                    };
                    let hello = Hello {
                        version: PROTOCOL_VERSION,
                        kind: "node".into(),
                        name: "legacy-peer".into(),
                        public_key: key.public().to_hex(),
                        controllers_revision: 1,
                        free_bytes: 1 << 40,
                        executable: Some("/bin/true".into()),
                        download_progress: true,
                        roce_hairpin: false,
                        sleep: false,
                        cache_capacity: false,
                        sparse_transfer: false,
                        rendezvous_auth: false,
                        self_update: false,
                        cli_version: None,
                        os: None,
                        arch: None,
                        instance_id: None,
                        roce_transport: false,
                    };
                    if exchange_hello(&mut session, &hello).is_err() {
                        return;
                    }
                    while let Ok((tag, payload)) = session.read_frame() {
                        match tag {
                            frame::STATUS => {
                                let status = serde_json::to_vec(
                                    &json!({"gpus": [{"index": 0, "uuid": "GPU-0", "group": null}]}),
                                )
                                .unwrap();
                                let _ = session.write_frame(frame::OK, &status);
                            }
                            frame::RUN => {
                                let body: Value = serde_json::from_slice(&payload).unwrap();
                                let signed: Signed =
                                    serde_json::from_value(body["grant"].clone()).unwrap();
                                let grant: Grant = serde_json::from_str(&signed.body).unwrap();
                                grant_sender.send(grant).unwrap();
                                if !acknowledge_run {
                                    break;
                                }
                                let _ = session.write_frame(frame::OK, b"{}");
                                let _ = session.write_frame(frame::EXIT, &0i32.to_le_bytes());
                                break;
                            }
                            frame::STOP => {
                                let body: Value = serde_json::from_slice(&payload).unwrap();
                                stop_sender.send(body["group"].as_str().unwrap().to_owned()).unwrap();
                                let _ = session.write_frame(frame::OK, b"{}");
                                break;
                            }
                            _ => break,
                        }
                    }
                }));
            }
            for worker in workers {
                let _ = worker.join();
            }
        });

        let orbit_path = temp.path().join("orbit.toml");
        let orbit = Orbit {
            controllers: None,
            node: vec![Node {
                name: "legacy-peer".into(),
                fingerprint: agent_key.public().fingerprint(),
                public_key: agent_key.public().to_hex(),
                address: address.clone(),
            }],
            cluster: BTreeMap::new(),
            group: Vec::new(),
        };
        orbit.save(&orbit_path).unwrap();

        let start = |extra: &[&str]| {
            let mut argv = vec![
                "flare".to_owned(),
                "run".to_owned(),
                primary.display().to_string(),
                "--hosts".to_owned(),
                "legacy-peer".to_owned(),
                "--agents-file".to_owned(),
                orbit_path.display().to_string(),
                "--controller-key".to_owned(),
                controller_key_path.display().to_string(),
                "--gpus".to_owned(),
                "0".to_owned(),
            ];
            argv.extend(extra.iter().map(|s| (*s).to_owned()));
            let mut args = match crate::cli::Cli::try_parse_from(&argv).unwrap().command {
                crate::cli::Command::Run(run) => *run,
                other => panic!("expected Run, got {other:?}"),
            };
            let cli_adapter_dirs = args.adapter_dirs.clone();
            Peers::start(
                &mut args,
                &cli_adapter_dirs,
                &authorized,
                &publisher,
                &core_dir,
            )
        };
        exercise(&start);

        stop.store(true, Ordering::Release);
        let _ = TcpStream::connect(&address);
        agent_thread.join().unwrap();
        (grants.into_iter().collect(), stopped.into_iter().collect())
    }

    #[test]
    fn manual_hosts_stage_only_allows_legacy_v7_agent_without_hairpin_bit() {
        let cases = [("--roce-ring", true, false), ("--roce-chain", false, true)];
        let (grants, stopped) = with_legacy_peer(true, |start| {
            for (flag, _, _) in cases {
                let peers = start(&[flag, "--stage-only"]).unwrap_or_else(|e| {
                    panic!("{flag} --stage-only must succeed on legacy agent: {e}")
                });
                peers.finish().unwrap();
            }

            // Serving requires the agent to advertise roce_hairpin at HELLO.
            for extra in [&["--roce-ring"][..], &["--roce-ring", "--roce-proxy"][..]] {
                let err = start(extra)
                    .err()
                    .expect("serving must reject agent without roce_hairpin")
                    .to_string();
                assert!(
                    err.contains("hairpin") || err.contains("update"),
                    "{extra:?}: {err}"
                );
            }
        });
        assert!(stopped.is_empty());
        assert_eq!(grants.len(), cases.len());
        for (grant, (_, expect_ring, expect_chain)) in grants.iter().zip(cases) {
            assert_eq!(grant.roce_ring, expect_ring);
            assert_eq!(grant.roce_chain, expect_chain);
            assert!(grant.serving.iter().any(|arg| arg == "--stage-only"));
        }
    }

    #[test]
    fn failed_run_ack_still_sends_stop_to_the_ambiguous_peer() {
        let (grants, stopped) = with_legacy_peer(false, |start| {
            assert!(start(&["--stage-only"]).is_err());
        });
        assert_eq!(grants.len(), 1);
        assert_eq!(stopped.len(), 1);
        assert_eq!(stopped[0], grants[0].group);
    }

    #[test]
    fn finish_reports_a_join_panic_after_draining_workers() {
        let (_, stopped) = with_legacy_peer(true, |start| {
            let mut peers = start(&["--stage-only"]).unwrap();
            let (sender, done) = mpsc::channel();
            peers
                .workers
                .push(thread::spawn(|| panic!("worker failed")));
            peers
                .workers
                .push(thread::spawn(move || sender.send(()).unwrap()));
            let err = peers.finish().unwrap_err();
            assert_eq!(err.to_string(), "agent output worker panicked");
            done.try_recv().unwrap();
        });
        assert!(stopped.is_empty());
    }

    #[test]
    fn drop_stops_healthy_peer_in_parallel_while_earlier_peer_stalls() {
        use crate::orbit::{
            PROTOCOL_VERSION,
            agent::{Hello, exchange_hello},
            identity::Key,
            store::{Node, Orbit},
        };
        use std::{collections::BTreeMap, net::TcpListener};

        let temp = tempfile::tempdir().unwrap();
        let controller_key = Key::generate().unwrap();
        let stalled_key = Key::from_seed(&[61; 32]).unwrap();
        let healthy_key = Key::from_seed(&[62; 32]).unwrap();

        // Peer 1 accepts the STOP TCP connection and stalls the handshake until released.
        let stalled_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let stalled_addr = stalled_listener.local_addr().unwrap().to_string();
        let (stalled_accepted_tx, stalled_accepted_rx) = mpsc::channel();
        let (release_stalled_tx, release_stalled_rx) = mpsc::channel();
        let stalled_thread = thread::spawn(move || {
            if let Ok((stream, _)) = stalled_listener.accept() {
                let _ = stalled_accepted_tx.send(());
                let _ = release_stalled_rx.recv_timeout(Duration::from_secs(5));
                drop(stream);
            }
        });

        // Peer 2 answers HELLO and records the STOP group immediately.
        let healthy_listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let healthy_addr = healthy_listener.local_addr().unwrap().to_string();
        let (healthy_stopped_tx, healthy_stopped_rx) = mpsc::channel();
        let healthy_thread = thread::spawn(move || {
            let key = Key::from_seed(&[62; 32]).unwrap();
            let (stream, _) = healthy_listener.accept().unwrap();
            let mut session = Session::accept(stream, &key).unwrap();
            let hello = Hello {
                version: PROTOCOL_VERSION,
                kind: "node".into(),
                name: "healthy-peer".into(),
                public_key: key.public().to_hex(),
                controllers_revision: 1,
                free_bytes: 1 << 40,
                executable: Some("/bin/true".into()),
                download_progress: true,
                roce_hairpin: false,
                sleep: false,
                cache_capacity: false,
                sparse_transfer: false,
                rendezvous_auth: false,
                self_update: false,
                cli_version: None,
                os: None,
                arch: None,
                instance_id: None,
                roce_transport: false,
            };
            exchange_hello(&mut session, &hello).unwrap();
            let (kind, body) = session.read_frame().unwrap();
            assert_eq!(kind, frame::STOP);
            let value: Value = serde_json::from_slice(&body).unwrap();
            session.write_frame(frame::OK, b"{}").unwrap();
            let _ = healthy_stopped_tx.send(value["group"].as_str().unwrap().to_owned());
        });

        let stalled_node = Node {
            name: "stalled-peer".into(),
            fingerprint: stalled_key.public().fingerprint(),
            public_key: stalled_key.public().to_hex(),
            address: stalled_addr,
        };
        let healthy_node = Node {
            name: "healthy-peer".into(),
            fingerprint: healthy_key.public().fingerprint(),
            public_key: healthy_key.public().to_hex(),
            address: healthy_addr,
        };
        let orbit = Orbit {
            controllers: None,
            node: vec![stalled_node.clone(), healthy_node.clone()],
            cluster: BTreeMap::new(),
            group: Vec::new(),
        };
        let client = Client::new(controller_key, orbit, temp.path().join("orbit.toml"));
        let (_tx, ended) = mpsc::channel();
        let peers = Peers {
            client,
            group: "parallel-stop-group".into(),
            nodes: vec![stalled_node, healthy_node],
            sockets: Vec::new(),
            workers: Vec::new(),
            ended,
            remaining: 0,
            rendezvous_token: None,
        };

        let drop_thread = thread::spawn(move || drop(peers));

        // Both peers are contacted concurrently: healthy-peer must receive STOP while
        // stalled-peer is still holding its handshake open.
        stalled_accepted_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("stalled peer should be contacted during Drop");
        let stopped_group = healthy_stopped_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("healthy peer must receive STOP without waiting on stalled earlier peer");
        assert_eq!(stopped_group, "parallel-stop-group");

        // Release the stalled peer so Drop finishes cleanly.
        let _ = release_stalled_tx.send(());
        drop_thread.join().unwrap();
        stalled_thread.join().unwrap();
        healthy_thread.join().unwrap();
    }

    #[test]
    fn peer_serving_options_forwards_only_raw_cli_adapter_dirs_and_excludes_rank0_config() {
        use clap::{CommandFactory, FromArgMatches};
        use crate::cli::{Cli, Command};
        use crate::config::Configuration;

        let config = Configuration::parse(
            "[paths]\nadapter_dirs = ['~/rank0-only-adapters', '/rank0/local-adapters']\n",
        )
        .unwrap();
        let home = Path::new("/home/rank0-user");

        // 1. Explicit CLI `--adapter-dir` entries are forwarded verbatim (preserving `~` for
        //    each peer to expand against its own `$HOME`) while rank 0's `[paths].adapter_dirs`
        //    remain local to rank 0.
        let matches = Cli::command()
            .try_get_matches_from([
                "flare",
                "run",
                "model.core",
                "--hosts",
                "peer1",
                "--adapter-dir",
                "~/shared-adapters",
                "--adapter-dir",
                "/tmp/adapters-b",
            ])
            .unwrap();
        let mut cli = Cli::from_arg_matches(&matches).unwrap();
        let raw_cli_adapter_dirs = match &cli.command {
            Command::Run(run) => run.adapter_dirs.clone(),
            _ => panic!("expected Run command"),
        };
        config.apply(&mut cli, &matches, home).unwrap();
        let Command::Run(args) = cli.command else {
            panic!("expected Run command");
        };
        // Rank 0 itself sees its expanded CLI dirs plus its configured `[paths].adapter_dirs`.
        assert_eq!(
            args.adapter_dirs,
            vec![
                PathBuf::from("/home/rank0-user/shared-adapters"),
                PathBuf::from("/tmp/adapters-b"),
                PathBuf::from("/home/rank0-user/rank0-only-adapters"),
                PathBuf::from("/rank0/local-adapters"),
            ]
        );
        let serving = peer_serving_options(&args, &raw_cli_adapter_dirs);
        let pairs: Vec<(&str, &str)> = serving
            .windows(2)
            .filter(|w| w[0] == "--adapter-dir")
            .map(|w| (w[0].as_str(), w[1].as_str()))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("--adapter-dir", "~/shared-adapters"),
                ("--adapter-dir", "/tmp/adapters-b"),
            ]
        );

        // 2. When no CLI `--adapter-dir` flags are passed, rank 0's `[paths].adapter_dirs` must
        //    not be forwarded to peers at all.
        let matches_no_cli = Cli::command()
            .try_get_matches_from(["flare", "run", "model.core", "--hosts", "peer1"])
            .unwrap();
        let mut cli_no_cli = Cli::from_arg_matches(&matches_no_cli).unwrap();
        let raw_none = match &cli_no_cli.command {
            Command::Run(run) => run.adapter_dirs.clone(),
            _ => panic!("expected Run command"),
        };
        assert!(raw_none.is_empty());
        config.apply(&mut cli_no_cli, &matches_no_cli, home).unwrap();
        let Command::Run(args_no_cli) = cli_no_cli.command else {
            panic!("expected Run command");
        };
        assert_eq!(args_no_cli.adapter_dirs.len(), 2);
        let serving_no_cli = peer_serving_options(&args_no_cli, &raw_none);
        assert!(
            !serving_no_cli.iter().any(|opt| opt == "--adapter-dir"),
            "rank 0 [paths].adapter_dirs must not leak into peer_serving_options: {serving_no_cli:?}"
        );
    }
}
