/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Ranks of one model on separate hosts: rendezvous at rank zero and connect their RoCE transport.

pub use flare_helios::execution::roce_fabric::{Links, Selection, Shape};
use std::sync::Arc;

/// How a rank's transport links to its peers: the shape, which links may carry rails, and this
/// host's device selection and queue-pair traffic class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Routing {
    pub shape: Shape,
    pub links: Links,
    pub roce: Selection,
}

use flare_helios::{
    execution::{CollectiveHandle, RankStream},
    runtime_core::{ClusterRank, NativeModel},
    startup::StartupProgress,
};

type Failure = Box<dyn std::error::Error>;

const NO_TRANSPORT: &str = "this flare build has no RoCE transport for multi-host cores; on Linux x86_64, rebuild with --features roce";

/// Reject unsupported serving before loading resources or sizing caches.
pub fn require_transport() -> Result<(), Failure> {
    if cfg!(all(
        target_os = "linux",
        any(target_arch = "aarch64", feature = "roce")
    )) {
        Ok(())
    } else {
        Err(NO_TRANSPORT.into())
    }
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
pub use flare_helios::execution::roce::RoceTransport;

#[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
pub struct RoceTransport;

/// A rank's connection to the rest of its cluster; the transport must outlive every replay.
pub struct Joined<S> {
    pub streams: S,
    pub transport: Arc<RoceTransport>,
    /// A peer's host prefix record service, which rank zero drives until it closes its store.
    pub records: Option<flare_helios::offload::shard::Service>,
}

/// The collective transport handle bound to each rank's manifest for poll-time health checks and
/// coordinated between-frame sequence rollover.
pub fn collectives(transport: &Arc<RoceTransport>) -> CollectiveHandle {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
    {
        CollectiveHandle::new(transport.clone())
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    {
        let _ = transport;
        unreachable!("no transport without RoCE support")
    }
}

/// Open this rank's transport over the fabric every rank discovered, from their endpoint lists in
/// rank order.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn open(
    owner: &NativeModel,
    fabric: &flare_helios::execution::roce_fabric::Fabric,
    endpoints: &[Vec<u8>],
    routing: &Routing,
) -> Result<RoceTransport, Failure> {
    use flare_helios::execution::roce_fabric;

    let spec = owner
        .roce(0)
        .ok_or("multi-host core rank has no RoCE transport")?;
    let endpoints = endpoints
        .iter()
        .map(|bytes| roce_fabric::decode(bytes))
        .collect::<flare_helios::Result<Vec<_>>>()?;
    let topology = fabric.topology(&endpoints, spec.rank, routing.shape, routing.links)?;
    // SAFETY: The core restored the region at its recorded address; owner outlives the
    // transport, and no graph runs before every rank connected.
    Ok(unsafe { RoceTransport::open(spec, &topology)? })
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn format_connected(
    topology: &flare_helios::execution::roce_fabric::Topology,
    rail_plan: flare_helios::runtime_core::policy::RoceRailPlan,
) -> String {
    let rails_desc = if rail_plan.folded_shared_hca || rail_plan.core_rails != rail_plan.physical_rails
    {
        format!(
            "{} core rail{} over {} physical rail{}",
            rail_plan.core_rails,
            if rail_plan.core_rails == 1 { "" } else { "s" },
            rail_plan.physical_rails,
            if rail_plan.physical_rails == 1 { "" } else { "s" },
        )
    } else {
        format!(
            "{} rail{}",
            rail_plan.physical_rails,
            if rail_plan.physical_rails == 1 { "" } else { "s" },
        )
    };
    format!(
        "{rails_desc} per {}{}{}: {}",
        match topology.shape {
            Shape::Mesh => "peer",
            Shape::Ring => "neighbor (experimental CPU relay ring)",
            Shape::Chain => "neighbor (experimental CPU relay chain)",
            Shape::HairpinRing => "peer (experimental hardware-hairpin ring)",
            Shape::HairpinChain => "peer (experimental hardware-hairpin chain)",
        },
        match topology.links {
            Links::All => "",
            Links::Shared => ", switch only",
        },
        match topology.traffic_class {
            0 => String::new(),
            class => format!(", traffic class {class}"),
        },
        topology.peer_routes().join("; ")
    )
}

#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn connected(transport: &RoceTransport) -> String {
    format_connected(transport.topology(), transport.rail_plan())
}

/// The transport shape, link policy, traffic class, and optional detected legacy core rail count
/// that ranks exchange before planning routes: `mesh`, `ring`, `chain`, `hairpin-ring`, or
/// `hairpin-chain`, followed by ` switch-only` when direct cables are excluded, ` traffic-class N`
/// when the class is not zero, and ` core-rails N` when a legacy ABI <= 15 core reported a
/// detected rail count. ABI 16 cores always pass `None`, keeping wire records identical.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn shape_record(routing: &Routing, detected_legacy_rails: Option<usize>) -> Vec<u8> {
    let links = match routing.links {
        Links::All => "",
        Links::Shared => " switch-only",
    };
    let class = match routing.roce.traffic_class {
        0 => String::new(),
        class => format!(" traffic-class {class}"),
    };
    let legacy_rails = detected_legacy_rails
        .map_or(String::new(), |rails| format!(" core-rails {rails}"));
    format!("{}{links}{class}{legacy_rails}", routing.shape.name()).into_bytes()
}

/// Every rank must select the same shape, links, traffic class, and (for legacy ABI <= 15 cores)
/// detected core rail count so ranks never connect with disagreeing flag strides or routing rules.
#[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
fn agree_shape(
    records: &[Vec<u8>],
    routing: &Routing,
    detected_legacy_rails: Option<usize>,
) -> Result<(), Failure> {
    let local = shape_record(routing, detected_legacy_rails);
    if let Some(rank) = records.iter().position(|record| *record != local) {
        return Err(format!(
            "rank {rank} selected RoCE transport shape {} where this rank selected {}",
            String::from_utf8_lossy(&records[rank]),
            String::from_utf8_lossy(&local)
        )
        .into());
    }
    Ok(())
}

/// A rank's admitted connections to the rest of its cluster, made before it loads.
pub enum Membership {
    /// Rank zero's connection to each peer, ranks 1 onward.
    Zero(Vec<RankStream>),
    /// A peer's connection to rank zero.
    Peer(RankStream),
}

impl flare_helios::runtime_core::CacheAgreement for Membership {
    fn caches(&mut self, local: (u64, u64)) -> flare_helios::Result<(u64, u64)> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_capacity(peers, local),
            Membership::Peer(stream) => rendezvous::propose_capacity(stream, local),
        }
    }

    fn device_pools(&mut self, local: &[u64]) -> flare_helios::Result<Vec<u64>> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_device_pools(peers, local),
            Membership::Peer(stream) => rendezvous::propose_device_pools(stream, local),
        }
    }

    fn device_pages(&mut self, local_device: u64) -> flare_helios::Result<u64> {
        use flare_helios::execution::rendezvous;
        match self {
            Membership::Zero(peers) => rendezvous::agree_device_pages(peers, local_device),
            Membership::Peer(stream) => rendezvous::propose_device_pages(stream, local_device),
        }
    }

    fn pool(
        &mut self,
        offer: flare_helios::offload::shard::PoolOffer,
    ) -> flare_helios::Result<Option<flare_helios::offload::shard::PoolPeers>> {
        use flare_helios::offload::shard;
        match self {
            Membership::Zero(peers) => Ok(shard::pool_rank_zero(offer, peers)?),
            Membership::Peer(stream) => Ok(shard::pool_peer(offer, stream)?),
        }
    }

    fn pool_approved(&mut self, approved: bool, world: usize) -> flare_helios::Result<bool> {
        self.all_ranks_accept(approved, world)
    }

    fn all_ranks_accept(&mut self, approved: bool, world: usize) -> flare_helios::Result<bool> {
        use flare_helios::execution::rendezvous;
        let records = match self {
            Membership::Zero(peers) => rendezvous::share_records(peers, vec![approved as u8])?,
            Membership::Peer(stream) => {
                rendezvous::exchange_record(stream, &[approved as u8], world)?
            }
        };
        Ok(records.iter().all(|record| record.as_slice() == [1]))
    }
}

/// Rank zero: exchange transport records with every admitted peer and wait until every rank's
/// transport is connected.
pub fn rank_zero(
    owner: &NativeModel,
    streams: Vec<RankStream>,
    progress: &StartupProgress,
    routing: Routing,
) -> Result<Joined<Vec<RankStream>>, Failure> {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
    {
        use flare_helios::execution::{rendezvous, roce_fabric};
        let mut streams = streams;

        let phase = progress.phase("Connect RoCE transport", None);
        // Every rank learns every rank's devices and the shape, then plans the same routes from them.
        let fabric = roce_fabric::discover(&routing.roce)?;
        let detected_rails = owner.roce(0).and_then(|spec| spec.detected_rails());
        let shapes =
            rendezvous::share_records(&mut streams, shape_record(&routing, detected_rails))?;
        agree_shape(&shapes, &routing, detected_rails)?;
        let endpoints =
            rendezvous::share_records(&mut streams, roce_fabric::encode(&fabric.endpoints))?;
        let mut transport = open(owner, &fabric, &endpoints, &routing)?;
        let records = rendezvous::share_records(&mut streams, transport.local_record()?)?;
        transport.connect(&records)?;
        rendezvous::await_connected(&mut streams)?;
        phase.finish(connected(&transport));
        let phase = progress.phase("Join host prefix stores", None);
        match flare_helios::offload::shard::join_rank_zero(owner.offload(), &mut streams)? {
            Some(summary) => phase.finish(summary),
            None => phase.finish("none"),
        }
        Ok(Joined {
            streams,
            transport: Arc::new(transport),
            records: None,
        })
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    {
        let _ = (owner, streams, progress, routing);
        Err(NO_TRANSPORT.into())
    }
}

/// A peer rank: exchange transport records with rank zero over its admitted stream, and connect.
pub fn peer(
    owner: &NativeModel,
    cluster: &ClusterRank,
    stream: RankStream,
    progress: &StartupProgress,
    routing: Routing,
) -> Result<Joined<RankStream>, Failure> {
    #[cfg(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))]
    {
        use flare_helios::execution::{rendezvous, roce_fabric};
        let mut stream = stream;

        let phase = progress.phase("Connect RoCE transport", None);
        let fabric = roce_fabric::discover(&routing.roce)?;
        let detected_rails = owner.roce(0).and_then(|spec| spec.detected_rails());
        let shapes = rendezvous::exchange_record(
            &mut stream,
            &shape_record(&routing, detected_rails),
            cluster.world,
        )?;
        agree_shape(&shapes, &routing, detected_rails)?;
        let endpoints = rendezvous::exchange_record(
            &mut stream,
            &roce_fabric::encode(&fabric.endpoints),
            cluster.world,
        )?;
        let mut transport = open(owner, &fabric, &endpoints, &routing)?;
        let records =
            rendezvous::exchange_record(&mut stream, &transport.local_record()?, cluster.world)?;
        transport.connect(&records)?;
        rendezvous::report_connected(&mut stream)?;
        phase.finish(connected(&transport));
        let phase = progress.phase("Join host prefix stores", None);
        let gpu_codecs = owner.gpu_codecs();
        let records = flare_helios::offload::shard::join_peer(
            owner.offload(),
            flare_helios::offload::shard::PeerOffload {
                gpu_cubins: owner.gpu_codec_cubins().to_vec(),
                copy_gate: owner.copy_gate(),
                gpu_codecs: Some(&gpu_codecs),
                hub: owner.offload_hub(),
            },
            &mut stream,
            cluster.rank,
            cluster.world,
        )?;
        phase.finish(match &records {
            Some(service) => service.summary.clone(),
            None => "none".to_owned(),
        });
        Ok(Joined {
            streams: stream,
            transport: Arc::new(transport),
            records,
        })
    }
    #[cfg(not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce"))))]
    {
        let _ = (owner, cluster, stream, progress, routing);
        Err(NO_TRANSPORT.into())
    }
}

#[cfg(test)]
mod pool_tests {
    use super::*;
    use flare_helios::runtime_core::CacheAgreement;
    use std::net::{TcpListener, TcpStream};

    #[test]
    fn pool_approval_is_unanimous_and_waits_for_every_rank() {
        for peer_approved in [true, false] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            let zero = listener.accept().unwrap().0;
            let (ready, started) = std::sync::mpsc::channel();
            let zero = std::thread::spawn(move || {
                let approved = Membership::Zero(vec![RankStream::Tcp(zero)])
                    .pool_approved(true, 2)
                    .unwrap();
                ready.send(approved).unwrap();
                approved
            });
            assert!(
                started
                    .recv_timeout(std::time::Duration::from_millis(50))
                    .is_err()
            );
            let approved = Membership::Peer(RankStream::Tcp(peer))
                .pool_approved(peer_approved, 2)
                .unwrap();
            assert_eq!(approved, peer_approved);
            assert_eq!(started.recv().unwrap(), peer_approved);
            assert_eq!(zero.join().unwrap(), peer_approved);
        }
    }

    #[test]
    fn concurrency_selection_obeys_the_tightest_host() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let zero = listener.accept().unwrap().0;
        let select = |mut member: Membership, limit: usize| {
            (1..=8)
                .rev()
                .find(|&slots| member.all_ranks_accept(slots <= limit, 2).unwrap())
                .unwrap()
        };
        let zero =
            std::thread::spawn(move || select(Membership::Zero(vec![RankStream::Tcp(zero)]), 6));
        assert_eq!(select(Membership::Peer(RankStream::Tcp(peer)), 3), 3);
        assert_eq!(zero.join().unwrap(), 3);
    }

    #[test]
    fn device_pools_agreement_exchanges_cluster_minimum() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let peer = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let zero = listener.accept().unwrap().0;
        let zero_handle = std::thread::spawn(move || {
            Membership::Zero(vec![RankStream::Tcp(zero)])
                .device_pools(&[80 << 30, 16 << 30])
                .unwrap()
        });
        let peer_agreed = Membership::Peer(RankStream::Tcp(peer))
            .device_pools(&[64 << 30, 24 << 30])
            .unwrap();
        let expected = vec![64 << 30, 16 << 30];
        assert_eq!(peer_agreed, expected);
        assert_eq!(zero_handle.join().unwrap(), expected);
    }
}

#[cfg(all(
    test,
    target_os = "linux",
    any(target_arch = "aarch64", feature = "roce")
))]
mod routing_tests {
    use super::*;

    #[test]
    fn ranks_agree_on_switch_only_links_and_mesh_keeps_its_record() {
        let mesh = Routing {
            shape: Shape::Mesh,
            links: Links::All,
            roce: Selection::default(),
        };
        let switched = Routing {
            links: Links::Shared,
            ..mesh.clone()
        };
        assert_eq!(shape_record(&mesh, None), b"mesh");
        assert_eq!(shape_record(&switched, None), b"mesh switch-only");
        assert_eq!(shape_record(&mesh, Some(2)), b"mesh core-rails 2");
        assert!(agree_shape(
            &[shape_record(&mesh, Some(2)), shape_record(&mesh, Some(2))],
            &mesh,
            Some(2),
        )
        .is_ok());
        assert!(agree_shape(
            &[shape_record(&mesh, Some(2)), shape_record(&mesh, None)],
            &mesh,
            Some(2),
        )
        .is_err());
        let hairpin = Routing {
            shape: Shape::HairpinRing,
            ..mesh.clone()
        };
        assert_eq!(shape_record(&hairpin, None), b"hairpin-ring");
        assert!(agree_shape(&vec![shape_record(&hairpin, None); 4], &hairpin, None).is_ok());
        assert!(
            agree_shape(
                &[shape_record(&hairpin, None), shape_record(&mesh, None)],
                &hairpin,
                None,
            )
            .is_err()
        );
        assert!(agree_shape(&vec![shape_record(&switched, None); 2], &switched, None).is_ok());
        let error = agree_shape(
            &[shape_record(&mesh, None), shape_record(&switched, None)],
            &mesh,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("rank 1 selected RoCE transport shape mesh switch-only where this rank selected mesh"),
            "{error}"
        );
    }

    #[test]
    fn ranks_agree_on_the_traffic_class_and_ignore_device_names() {
        let lossless = Routing {
            shape: Shape::Ring,
            links: Links::Shared,
            roce: Selection {
                devices: vec!["rocep1s0f1".into(), "roceP2p1s0f1".into()],
                traffic_class: 106,
            },
        };
        assert_eq!(shape_record(&lossless, None), b"ring switch-only traffic-class 106");
        // Hosts name their devices differently; only the class must match.
        let other_host = Routing {
            roce: Selection {
                devices: vec!["mlx5_1".into()],
                traffic_class: 106,
            },
            ..lossless.clone()
        };
        assert!(
            agree_shape(
                &[shape_record(&other_host, None), shape_record(&lossless, None)],
                &lossless,
                None,
            )
            .is_ok()
        );
        let best_effort = Routing {
            roce: Selection::default(),
            ..lossless.clone()
        };
        assert_eq!(shape_record(&best_effort, None), b"ring switch-only");
        let error = agree_shape(
            &[shape_record(&lossless, None), shape_record(&best_effort, None)],
            &lossless,
            None,
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("rank 1 selected RoCE transport shape ring switch-only where this rank selected ring switch-only traffic-class 106"),
            "{error}"
        );
    }

    #[test]
    fn connected_log_distinguishes_logical_and_physical_rails_when_they_differ() {
        let topology = flare_helios::execution::roce_fabric::Topology {
            hcas: vec!["rocep1s0f0".into()],
            gid_indices: vec![3],
            traffic_class: 106,
            rails: 1,
            routes: vec![vec![], vec![(0, 0)]],
            direct: vec![false, true],
            hairpin_transit: vec![false, false],
            peer_ipv4s: Vec::new(),
            shape: Shape::Mesh,
            links: Links::All,
        };
        assert_eq!(
            format_connected(
                &topology,
                flare_helios::runtime_core::policy::RoceRailPlan {
                    core_rails: 1,
                    physical_rails: 1,
                    folded_shared_hca: false,
                },
            ),
            "1 rail per peer, traffic class 106: rank 1 direct rocep1s0f0"
        );
        assert_eq!(
            format_connected(
                &topology,
                flare_helios::runtime_core::policy::RoceRailPlan {
                    core_rails: 2,
                    physical_rails: 1,
                    folded_shared_hca: true,
                },
            ),
            "2 core rails over 1 physical rail per peer, traffic class 106: rank 1 direct rocep1s0f0"
        );
    }
}

#[cfg(all(
    test,
    not(all(target_os = "linux", any(target_arch = "aarch64", feature = "roce")))
))]
mod transport_tests {
    use super::*;

    #[test]
    fn unsupported_build_rejects_multi_host_serving() {
        assert!(
            require_transport()
                .unwrap_err()
                .to_string()
                .contains("--features roce")
        );
    }
}
