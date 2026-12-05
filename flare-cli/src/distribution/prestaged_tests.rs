/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Signed rank-local loading and serving bootstrap over loopback sockets.

use super::*;
use crate::cli::{Cli, Command};
use clap::Parser;

fn network() -> (TcpListener, Endpoint) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = Endpoint {
        record: b"a 127.0.0.1/8 -\n".to_vec(),
        port: listener.local_addr().unwrap().port(),
    };
    (listener, endpoint)
}

fn local_rank(
    source: &Path,
    target: &Path,
    publisher: &Publisher,
    world: u32,
    rank: u32,
) -> PathBuf {
    let verified = match runtime_core::NativeResources::core_format(source).unwrap() {
        runtime_core::CoreFormat::Payload => runtime_core::VerifiedCore::open_tensor_parallel(
            source,
            std::slice::from_ref(publisher),
            world,
            Some(rank),
        ),
        runtime_core::CoreFormat::Legacy => runtime_core::VerifiedCore::open(
            source,
            std::slice::from_ref(publisher),
            Some(rank as usize),
        ),
    }
    .unwrap();
    let authorized = verified.authorize(&publisher.namespace, true).unwrap();
    fs::create_dir_all(target).unwrap();
    for file in runtime_core::rank_ranges(&authorized, rank as usize).unwrap() {
        let name = if file.filename.is_empty() {
            "model.safetensors"
        } else {
            &file.filename
        };
        let destination = target.join(name);
        fs::create_dir_all(destination.parent().unwrap()).unwrap();
        fs::copy(source.join(name), destination).unwrap();
    }
    target.join("model.safetensors")
}

fn args(
    directory: &Path,
    primary: &Path,
    publisher: &Publisher,
    world: u32,
    rank: u32,
    address: &str,
) -> Run {
    let profile = directory.join("publisher.json");
    fs::write(&profile, serde_json::to_vec(&vec![publisher]).unwrap()).unwrap();
    let Command::Run(mut args) = Cli::try_parse_from([
        "flare",
        "run",
        primary.to_str().unwrap(),
        "--rank",
        &rank.to_string(),
        "--rendezvous",
        address,
        "--tensor-parallel",
        &world.to_string(),
        "--prestaged",
        "--stage-only",
        "--offline",
        "--verify-weights",
        "--publisher-keys",
        profile.to_str().unwrap(),
        "--dangerously-approve-key",
        &publisher.fingerprint(),
        "--dangerously-accept-publisher",
        &publisher.namespace,
    ])
    .unwrap()
    .command
    else {
        panic!("expected run")
    };
    args.serving.trust_store = Some(directory.join("trust.toml"));
    args.serving.hub.core_cache = Some(directory.join("cache"));
    *args
}

#[test]
fn prestaged_bootstrap_needs_only_each_ranks_signed_local_files() {
    for world in [2, 4] {
        let temp = tempfile::tempdir().unwrap();
        let (files, _, plan) = super::cache_tests::fixture(temp.path(), "prestaged-bootstrap");
        let source = files[0].parent().unwrap();
        let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = reservation.local_addr().unwrap().to_string();
        let mut ranks = Vec::new();
        for rank in 0..world {
            let directory = temp.path().join(format!("local-{rank}"));
            let primary = local_rank(source, &directory, &plan.publisher, world, rank);
            assert!(
                runtime_core::VerifiedCore::open_tensor_parallel(
                    &primary,
                    std::slice::from_ref(&plan.publisher),
                    world,
                    Some((rank + 1) % world),
                )
                .is_err(),
                "rank {rank} unexpectedly holds a sibling rank"
            );
            ranks.push(args(
                &directory,
                &primary,
                &plan.publisher,
                world,
                rank,
                &address,
            ));
        }
        let mut head = ranks.remove(0);
        let mut progress = StartupProgress::stderr_rows();
        let (root, publisher) =
            trust::load(head.core.as_ref().unwrap(), &head, &mut progress, None).unwrap();
        head.prestaged = false;
        assert!(trust::load(head.core.as_ref().unwrap(), &head, &mut progress, None).is_err());
        head.prestaged = true;
        thread::scope(|scope| {
            let peers = ranks
                .into_iter()
                .map(|mut args| {
                    scope.spawn(move || {
                        peer_on(&mut args, &mut StartupProgress::stderr_rows(), network())
                    })
                })
                .collect::<Vec<_>>();
            let joined = root_on(
                &root,
                &publisher,
                head.core.as_ref().unwrap(),
                &head,
                &progress,
                reservation,
                network(),
            )
            .unwrap();
            assert!(
                matches!(joined, Membership::Zero(ref peers) if peers.len() == world as usize - 1)
            );
            let received = peers
                .into_iter()
                .map(|peer| peer.join().unwrap().unwrap())
                .collect::<Vec<_>>();
            for peer in received {
                assert_eq!(peer.authorized.envelope_digest(), root.envelope_digest());
                assert!(matches!(peer.membership, Membership::Peer(_)));
            }
        });
    }
}

#[test]
fn prestaged_rank_zero_keeps_publisher_and_payload_verification() {
    let temp = tempfile::tempdir().unwrap();
    let (files, _, plan) = super::cache_tests::fixture(temp.path(), "prestaged-trust");
    let directory = temp.path().join("local-zero");
    let primary = local_rank(
        files[0].parent().unwrap(),
        &directory,
        &plan.publisher,
        2,
        0,
    );
    let mut args = args(
        &directory,
        &primary,
        &plan.publisher,
        2,
        0,
        "127.0.0.1:29800",
    );
    let mut progress = StartupProgress::stderr_rows();
    args.serving.dangerously_approve_key = None;
    args.serving.dangerously_accept_publisher = None;
    assert!(trust::load(&primary, &args, &mut progress, None).is_err());
    assert!(!args.trust_store.as_ref().unwrap().exists());
    args.serving.dangerously_approve_key = Some(plan.publisher.fingerprint());
    args.serving.dangerously_accept_publisher = Some("local-development".into());
    let (authorized, _) = trust::load(&primary, &args, &mut progress, None).unwrap();
    let payload = runtime_core::rank_ranges(&authorized, 0)
        .unwrap()
        .into_iter()
        .find(|file| !file.filename.is_empty())
        .unwrap();
    let path = directory.join(payload.filename);
    let mut bytes = fs::read(&path).unwrap();
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, &bytes).unwrap();
    assert!(trust::load(&primary, &args, &mut progress, None).is_err());
    *bytes.last_mut().unwrap() ^= 1;
    fs::write(&path, &bytes).unwrap();
    trust::load(&primary, &args, &mut progress, None).unwrap();
    args.serving.trust_store = Some(directory.join("other-trust.toml"));
    let mut wrong = plan.publisher.clone();
    wrong.public_key = [0; 32];
    args.serving.dangerously_approve_key = Some(wrong.fingerprint());
    fs::write(
        &args.publisher_keys[0],
        serde_json::to_vec(&vec![wrong]).unwrap(),
    )
    .unwrap();
    assert!(trust::load(&primary, &args, &mut progress, None).is_err());
}

#[test]
fn prestaged_bootstrap_rejects_missing_peer_core_mode_and_signed_identity() {
    for fault in ["missing", "peer mode", "root mode", "envelope"] {
        let temp = tempfile::tempdir().unwrap();
        let (files, _, plan) = super::cache_tests::fixture(temp.path(), "prestaged-reject");
        let source = files[0].parent().unwrap();
        let reservation = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = reservation.local_addr().unwrap().to_string();
        let zero_dir = temp.path().join("local-zero");
        let primary = local_rank(source, &zero_dir, &plan.publisher, 2, 0);
        let mut head = args(&zero_dir, &primary, &plan.publisher, 2, 0, &address);
        let peer_dir = temp.path().join("local-peer");
        let (peer_source, peer_publisher) = if fault == "envelope" {
            let (other, _, other_plan) =
                super::cache_tests::fixture(&temp.path().join("other"), "prestaged-reject");
            (
                other[0].parent().unwrap().to_path_buf(),
                other_plan.publisher,
            )
        } else {
            (source.to_path_buf(), plan.publisher.clone())
        };
        let primary = local_rank(&peer_source, &peer_dir, &peer_publisher, 2, 1);
        let mut peer = args(&peer_dir, &primary, &peer_publisher, 2, 1, &address);
        match fault {
            "missing" => peer.core = Some(peer_dir.join("missing.safetensors")),
            "peer mode" => peer.prestaged = false,
            "root mode" => {
                head.prestaged = false;
                head.core = Some(source.join("model.safetensors"));
            }
            _ => {}
        }
        let mut progress = StartupProgress::stderr_rows();
        let (core, publisher) =
            trust::load(head.core.as_ref().unwrap(), &head, &mut progress, None).unwrap();
        thread::scope(|scope| {
            let pending = scope
                .spawn(move || peer_on(&mut peer, &mut StartupProgress::stderr_rows(), network()));
            let result = root_on(
                &core,
                &publisher,
                head.core.as_ref().unwrap(),
                &head,
                &progress,
                reservation,
                network(),
            );
            assert!(result.is_err(), "rank zero accepted {fault}");
            let peer = pending.join().unwrap();
            let error = match peer {
                Ok(_) => panic!("peer accepted {fault}"),
                Err(error) => error.to_string(),
            };
            let expected = match fault {
                "missing" => "independently verified local core",
                "envelope" => "signed envelope differs",
                _ => "must agree on --prestaged",
            };
            assert!(error.contains(expected), "{fault}: {error}");
        });
    }
}

#[test]
fn prestaged_loads_selected_legacy_ranks_without_sibling_companions() {
    let source = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../helios/tests/fixtures/legacy-cluster-custom");
    let publisher = Publisher {
        name: "Flare test publisher".into(),
        namespace: "flare-tests".into(),
        development: false,
        public_key: [
            0x19, 0x7f, 0x6b, 0x23, 0xe1, 0x6c, 0x85, 0x32, 0xc6, 0xab, 0xc8, 0x38, 0xfa, 0xcd,
            0x5e, 0xa7, 0x89, 0xbe, 0x0c, 0x76, 0xb2, 0x92, 0x03, 0x34, 0x03, 0x9b, 0xfa, 0x8b,
            0x3d, 0x36, 0x8d, 0x61,
        ],
    };
    let temp = tempfile::tempdir().unwrap();
    for rank in 0..2 {
        let directory = temp.path().join(format!("rank-{rank}"));
        let primary = local_rank(&source, &directory, &publisher, 2, rank);
        assert!(
            runtime_core::VerifiedCore::open(
                &primary,
                std::slice::from_ref(&publisher),
                Some((1 - rank) as usize),
            )
            .is_err()
        );
        let args = args(&directory, &primary, &publisher, 2, rank, "127.0.0.1:29800");
        trust::load(&primary, &args, &mut StartupProgress::stderr_rows(), None).unwrap();
    }
}

#[test]
fn distribution_plans_without_prestaged_keep_complete_source_mode() {
    let temp = tempfile::tempdir().unwrap();
    let (_, _, plan) = super::cache_tests::fixture(temp.path(), "plan-compatibility");
    let mut encoded = serde_json::to_value(&plan).unwrap();
    encoded.as_object_mut().unwrap().remove("prestaged");
    let decoded: Plan = serde_json::from_value(encoded).unwrap();
    assert!(!decoded.prestaged);
    assert_eq!(decoded.expected_envelope, plan.expected_envelope);
    assert_eq!(decoded.files.len(), plan.files.len());
}
