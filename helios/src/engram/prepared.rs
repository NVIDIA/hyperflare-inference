/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Immutable resident tables shared across preparation-owned rank processes.

use super::{Binding, Index, Plane, Planes, Shared, Table, reader};
use crate::{
    Result,
    execution::{Dtype, ExecutionManifest},
};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    os::fd::FromRawFd,
    path::PathBuf,
    sync::Arc,
};

/// A checkpoint range containing consecutive complete rows of a table plane.
#[derive(Clone, Debug)]
pub struct SourceSegment {
    pub path: PathBuf,
    pub offset: u64,
    pub nbytes: usize,
}

/// Ordered checkpoint ranges assembled into one resident plane without conversion.
#[derive(Clone, Debug)]
pub struct PlaneSource {
    pub segments: Vec<SourceSegment>,
    pub row_bytes: usize,
}

/// Table geometry and the prepared buffers consumed by native row delivery.
#[derive(Clone, Debug)]
pub struct TableSource {
    pub weights_plane: PlaneSource,
    pub heads: usize,
    pub weights: String,
    pub scales: Option<(PlaneSource, String)>,
    pub hashes: String,
    pub event: String,
    pub request: Option<String>,
}

/// Read-only RAM planes. Shared descriptors keep one physical copy across ranks;
/// delivery staging and CUDA events belong to each rank's native binding.
pub struct PreparedTables {
    index: Arc<Index>,
    data: Vec<(Arc<reader::Resident>, Option<Arc<reader::Resident>>)>,
}

impl PreparedTables {
    fn index(vocabulary: usize, sources: &[TableSource]) -> Result<Arc<Index>> {
        if vocabulary == 0 || sources.is_empty() {
            return Err("embedding catalog requires a vocabulary and tables".into());
        }
        let mut names = HashSet::new();
        let mut events = HashSet::new();
        let mut tables = Vec::new();
        let mut total_bytes = 0usize;
        for (table_idx, source) in sources.iter().enumerate() {
            if source.heads == 0
                || source.heads > 64
                || source.event.is_empty()
                || !events.insert(source.event.clone())
                || [&source.weights, &source.hashes]
                    .into_iter()
                    .chain(source.scales.iter().map(|(_, name)| name))
                    .chain(source.request.iter())
                    .any(|name| name.is_empty() || !names.insert(name.clone()))
            {
                return Err("invalid embedding table bindings or head count".into());
            }
            let mut rows = None;
            let mut validate_plane = |plane: &PlaneSource| -> Result<Plane> {
                if plane.row_bytes == 0 || plane.segments.is_empty() {
                    return Err("invalid embedding table source plane".into());
                }
                let mut nbytes = 0usize;
                for segment in &plane.segments {
                    if segment.path.as_os_str().is_empty()
                        || segment.nbytes == 0
                        || segment.nbytes % plane.row_bytes != 0
                        || segment
                            .offset
                            .checked_add(segment.nbytes as u64)
                            .is_none_or(|end| end > i64::MAX as u64)
                    {
                        return Err("invalid embedding table source segment".into());
                    }
                    nbytes = nbytes
                        .checked_add(segment.nbytes)
                        .ok_or("embedding source plane exceeds host range")?;
                }
                let count = nbytes / plane.row_bytes;
                total_bytes = total_bytes
                    .checked_add(nbytes)
                    .ok_or("resident embedding catalog exceeds host range")?;
                if rows
                    .replace(count)
                    .is_some_and(|previous| previous != count)
                {
                    return Err(
                        "embedding weight and scale planes have different row counts".into(),
                    );
                }
                Ok(Plane::single(0, 0, nbytes, plane.row_bytes))
            };
            let weights_plane = validate_plane(&source.weights_plane)?;
            let scales_plane = source
                .scales
                .as_ref()
                .map(|(plane, _)| validate_plane(plane))
                .transpose()?;
            tables.push(Table {
                layer: table_idx as u32,
                planes: Planes {
                    weights: weights_plane,
                    scales: scales_plane,
                },
                partition: None,
                heads: source.heads,
                per_rank: false,
                weights: source.weights.clone(),
                scales: source.scales.as_ref().map(|(_, name)| name.clone()),
                hashes: source.hashes.clone(),
                event: source.event.clone(),
                request: source.request.clone(),
                prefetch: None,
            });
        }
        Ok(Arc::new(Index { tables }))
    }

    /// Load checkpoint spans once into sealed RAM-backed files. Serving never
    /// opens or reads the checkpoint files after this constructor succeeds.
    pub fn load(vocabulary: usize, sources: &[TableSource]) -> Result<Self> {
        Self::load_inner(vocabulary, sources, None)
    }

    /// Load or attach sealed RAM-backed planes through a host shared-memory
    /// broker directory (`--embedding-table-shm <dir>`). The first replica
    /// populates and seals each plane (`F_SEAL_WRITE | F_SEAL_SHRINK |
    /// F_SEAL_GROW | F_SEAL_SEAL`); concurrent and subsequent replicas attach
    /// to the same physical RAM pages read-only and publish symmetric peer
    /// brokers so failover survives creator exit.
    pub fn load_with_shm(
        vocabulary: usize,
        sources: &[TableSource],
        shm_dir: &std::path::Path,
    ) -> Result<Self> {
        Self::load_inner(vocabulary, sources, Some(shm_dir))
    }

    fn load_inner(
        vocabulary: usize,
        sources: &[TableSource],
        shm_dir: Option<&std::path::Path>,
    ) -> Result<Self> {
        let index = Self::index(vocabulary, sources)?;
        let load_plane = |source: &PlaneSource, plane: &Plane| -> Result<Arc<reader::Resident>> {
            let segments = source
                .segments
                .iter()
                .map(|segment| {
                    let file = File::open(&segment.path)
                        .map_err(|error| format!("open embedding source segment: {error}"))?;
                    Ok((file, segment.offset, segment.nbytes))
                })
                .collect::<Result<Vec<_>>>()?;
            Ok(Arc::new(reader::Resident::load_segments_with_shm(
                plane, &segments, shm_dir,
            )?))
        };
        let mut data = Vec::new();
        for (source, table) in sources.iter().zip(&index.tables) {
            let weights = load_plane(&source.weights_plane, &table.planes.weights)?;
            let scales = source
                .scales
                .as_ref()
                .zip(table.planes.scales.as_ref())
                .map(|((src, _), plane)| load_plane(src, plane))
                .transpose()?;
            data.push((weights, scales));
        }
        Ok(Self { index, data })
    }

    /// Map shared resident planes received during rank setup. The caller keeps
    /// ownership of its descriptors; this object duplicates and retains them.
    pub fn from_shared(
        vocabulary: usize,
        sources: &[TableSource],
        descriptors: &[i32],
    ) -> Result<Self> {
        let index = Self::index(vocabulary, sources)?;
        let expected_descriptors: usize = index
            .tables
            .iter()
            .map(|table| 1 + usize::from(table.planes.scales.is_some()))
            .sum();
        if descriptors.len() != expected_descriptors {
            return Err("shared embedding descriptor count differs from its catalog".into());
        }
        let dup_plane = |plane: &Plane, descriptor: i32| -> Result<Arc<reader::Resident>> {
            let owned = unsafe { libc::fcntl(descriptor, libc::F_DUPFD_CLOEXEC, 0) };
            if owned < 0 {
                return Err(format!(
                    "duplicate resident embedding descriptor: {}",
                    std::io::Error::last_os_error()
                )
                .into());
            }
            let file = unsafe { File::from_raw_fd(owned) };
            Ok(Arc::new(reader::Resident::from_shared(file, plane)?))
        };
        let mut data = Vec::new();
        let mut cursor = descriptors.iter().copied();
        for table in &index.tables {
            let weights = dup_plane(&table.planes.weights, cursor.next().unwrap())?;
            let scales = table
                .planes
                .scales
                .as_ref()
                .map(|plane| dup_plane(plane, cursor.next().unwrap()))
                .transpose()?;
            data.push((weights, scales));
        }
        Ok(Self { index, data })
    }

    /// Borrowed file descriptors, ordered by table and then weight/scale plane.
    pub fn descriptors(&self) -> Vec<i32> {
        self.data
            .iter()
            .flat_map(|(weights, scales)| {
                std::iter::once(
                    weights
                        .descriptor()
                        .expect("prepared resident weights plane must be memfd-backed"),
                )
                .chain(scales.as_ref().map(|plane| {
                    plane
                        .descriptor()
                        .expect("prepared resident scales plane must be memfd-backed")
                }))
            })
            .collect()
    }

    pub fn nbytes(&self) -> usize {
        self.index
            .tables
            .iter()
            .flat_map(|table| table.planes.iter())
            .map(|plane| plane.nbytes)
            .sum()
    }

    /// Attach process-local native delivery to already captured graph buffers.
    /// Every diagnostic rank has its own staging and completion accounting;
    /// only the immutable resident table bytes are shared across processes.
    pub fn bind(
        &self,
        manifest: &ExecutionManifest,
        events: &HashMap<String, usize>,
    ) -> Result<Binding> {
        manifest.validate()?;
        let tokens = manifest
            .graphs
            .iter()
            .filter(|graph| super::consumes(graph.kind))
            .map(|graph| graph.packed_tokens())
            .max()
            .ok_or("embedding catalog lacks consumer graphs")?;
        let mut handles = Vec::new();
        for table in &self.index.tables {
            let handle = events
                .get(&table.event)
                .copied()
                .filter(|handle| *handle != 0)
                .ok_or("prepared embedding readiness event is missing")?;
            handles.push(handle);
            let rows = tokens
                .checked_mul(table.heads)
                .ok_or("embedding row capacity exceeds host range")?;
            let mut required = vec![
                (
                    &table.weights,
                    Dtype::Uint8,
                    rows,
                    table.planes.weights.row_bytes,
                ),
                (&table.hashes, Dtype::Int64, tokens, table.heads),
            ];
            if let (Some(name), Some(plane)) = (&table.scales, &table.planes.scales) {
                required.push((name, Dtype::Uint8, rows, plane.row_bytes));
            }
            for (name, dtype, height, width) in required {
                let buffer = manifest.buffer(name)?;
                if buffer.dtype != dtype
                    || buffer.shape.len() != 2
                    || buffer.shape[0] < height
                    || buffer.shape[1] != width
                    || buffer.strides != [width, 1]
                {
                    return Err(
                        "prepared embedding buffer geometry differs from its catalog".into(),
                    );
                }
            }
            if let Some(name) = &table.request {
                let request = manifest.buffer(name)?;
                if request.dtype != Dtype::Int64
                    || request.shape.len() != 1
                    || request.shape[0] <= rows
                    || request.strides != [1]
                    || request.address % 8 != 0
                {
                    return Err("invalid prepared embedding request mailbox".into());
                }
            } else if manifest
                .graphs
                .iter()
                .filter(|g| super::consumes(g.kind))
                .any(|graph| {
                    !graph.input_bindings.iter().any(|binding| {
                        binding.buffer_name == table.hashes
                            && binding.nbytes >= graph.packed_tokens() * table.heads * 8
                    })
                })
            {
                return Err("prepared embedding graph lacks its hash input binding".into());
            }
        }
        let stats = Arc::new(super::Stats::default());
        let readers = self
            .data
            .iter()
            .map(|(weights, scales)| {
                reader::Reader::resident(weights.clone(), scales.clone(), stats.clone())
            })
            .collect();
        Ok(Binding {
            shared: Shared::with_readers(
                self.index.clone(),
                readers,
                1,
                tokens,
                manifest.context,
                manifest.device,
                stats,
                None,
                false,
            )?,
            rank: 0,
            events: handles,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn separate_checkpoint_planes_are_shared_without_reopening_sources() {
        let root =
            std::env::temp_dir().join(format!("helios-embedding-sources-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let first = root.join("weights.bin");
        let second = root.join("scales.bin");
        let weights: Vec<_> = (0..9000).map(|i| (i * 13 + (i / 256) * 17) as u8).collect();
        let scales: Vec<_> = (0..1000).map(|i| (i * 17) as u8).collect();
        std::fs::write(&first, &weights).unwrap();
        std::fs::write(&second, &scales).unwrap();
        let sources = [TableSource {
            weights_plane: PlaneSource {
                segments: vec![
                    SourceSegment {
                        path: first.clone(),
                        offset: 37 + 4096,
                        nbytes: 4096,
                    },
                    SourceSegment {
                        path: first,
                        offset: 37,
                        nbytes: 4096,
                    },
                ],
                row_bytes: 256,
            },
            heads: 24,
            weights: "weights".into(),
            scales: Some((
                PlaneSource {
                    segments: vec![
                        SourceSegment {
                            path: second.clone(),
                            offset: 43 + 128,
                            nbytes: 128,
                        },
                        SourceSegment {
                            path: second,
                            offset: 43,
                            nbytes: 128,
                        },
                    ],
                    row_bytes: 8,
                },
                "scales".into(),
            )),
            hashes: "hashes".into(),
            event: "ready".into(),
            request: Some("requests".into()),
        }];
        let owner = PreparedTables::load(129280, &sources).unwrap();
        assert_eq!(owner.nbytes(), 8448);
        let peer = PreparedTables::from_shared(129280, &sources, &owner.descriptors()).unwrap();
        assert!(PreparedTables::from_shared(129280, &sources, &[-1, -1]).is_err());
        assert!(PreparedTables::from_shared(129280, &sources, &owner.descriptors()[..1]).is_err());
        std::fs::remove_dir_all(root).unwrap();
        drop(owner);
        let mut reader = reader::Reader::resident(
            peer.data[0].0.clone(),
            peer.data[0].1.clone(),
            Arc::default(),
        );
        let mut output = vec![0; 3 * (256 + 8)];
        reader
            .gather(&peer.index.tables[0].planes, &[31, -1, 0], &mut output)
            .unwrap();
        assert_eq!(&output[..256], &weights[37 + 15 * 256..37 + 16 * 256]);
        assert_eq!(&output[256..512], &[0; 256]);
        assert_eq!(&output[512..768], &weights[37 + 16 * 256..37 + 17 * 256]);
        assert_eq!(&output[768..776], &scales[43 + 15 * 8..43 + 16 * 8]);
        assert_eq!(&output[776..784], &[0; 8]);
        assert_eq!(&output[784..], &scales[43 + 16 * 8..43 + 17 * 8]);
        assert!(
            reader
                .gather(&peer.index.tables[0].planes, &[32], &mut vec![0; 264])
                .is_err()
        );
    }

    #[test]
    fn single_plane_table_shares_one_descriptor_and_gathers_rows() {
        let root = std::env::temp_dir().join(format!(
            "helios-embedding-single-{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&root).unwrap();
        let path = root.join("weights.bin");
        let row_bytes = 512;
        let weights: Vec<u8> = (0..100 + 16 * row_bytes)
            .map(|i| ((i * 19 + i / 64) & 0xFF) as u8)
            .collect();
        std::fs::write(&path, &weights).unwrap();
        let sources = [TableSource {
            weights_plane: PlaneSource {
                segments: vec![SourceSegment {
                    path,
                    offset: 37,
                    nbytes: 16 * row_bytes,
                }],
                row_bytes,
            },
            heads: 1,
            weights: "ple_weights".into(),
            scales: None,
            hashes: "ple_hashes".into(),
            event: "ple_ready".into(),
            request: Some("ple_requests".into()),
        }];
        let owner = PreparedTables::load(16, &sources).unwrap();
        assert_eq!(owner.descriptors().len(), 1);
        assert_eq!(owner.nbytes(), 16 * row_bytes);
        let peer = PreparedTables::from_shared(16, &sources, &owner.descriptors()).unwrap();
        assert!(PreparedTables::from_shared(16, &sources, &[]).is_err());
        assert!(PreparedTables::from_shared(16, &sources, &[-1, -1]).is_err());
        std::fs::remove_dir_all(root).unwrap();
        drop(owner);
        let mut reader = reader::Reader::resident(peer.data[0].0.clone(), None, Arc::default());
        let mut output = vec![0xA5; 3 * row_bytes];
        reader
            .gather(&peer.index.tables[0].planes, &[15, -1, 0], &mut output)
            .unwrap();
        assert_eq!(&output[..row_bytes], &weights[37 + 15 * row_bytes..37 + 16 * row_bytes]);
        assert_eq!(&output[row_bytes..2 * row_bytes], &vec![0u8; row_bytes]);
        assert_eq!(&output[2 * row_bytes..], &weights[37..37 + row_bytes]);
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn shm_dir_shares_sealed_memfd_supports_broker_failover_and_rejects_bad_peers() {
        use std::io::Write;
        use std::os::fd::AsRawFd;
        use std::os::unix::net::UnixListener;

        let tag = format!("helios-shm-{}", std::process::id());
        let root = std::env::temp_dir().join(&tag);
        let shm_dir = std::env::temp_dir().join(format!("fl-shm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&shm_dir);
        std::fs::create_dir_all(&root).unwrap();

        let w_path = root.join("weights.bin");
        let s_path = root.join("scales.bin");
        let weights: Vec<u8> = (0..10_000)
            .map(|i| ((i * 29 + i / 32) & 0xFF) as u8)
            .collect();
        let scales: Vec<u8> = (0..2_000).map(|i| ((i * 11 + 7) & 0xFF) as u8).collect();
        std::fs::write(&w_path, &weights).unwrap();
        std::fs::write(&s_path, &scales).unwrap();

        let sources = [TableSource {
            weights_plane: PlaneSource {
                segments: vec![SourceSegment {
                    path: w_path.clone(),
                    offset: 128,
                    nbytes: 16 * 256,
                }],
                row_bytes: 256,
            },
            heads: 4,
            weights: "weights".into(),
            scales: Some((
                PlaneSource {
                    segments: vec![SourceSegment {
                        path: s_path.clone(),
                        offset: 64,
                        nbytes: 16 * 8,
                    }],
                    row_bytes: 8,
                },
                "scales".into(),
            )),
            hashes: "hashes".into(),
            event: "ready".into(),
            request: Some("requests".into()),
        }];

        let w_file = File::open(&w_path).unwrap();
        let w_plane = Plane::single(0, 0, 16 * 256, 256);
        assert!(!super::super::shm::has_live_plane(
            &shm_dir,
            &w_plane,
            &[(&w_file, 128, 16 * 256)]
        ));

        // 1. Concurrent startup race: 6 replicas launch simultaneously against an empty shm_dir
        //    and all converge onto one strictly sealed memfd per plane.
        let barrier = Arc::new(std::sync::Barrier::new(6));
        let tables: Vec<PreparedTables> = std::thread::scope(|scope| {
            let handles: Vec<_> = (0..6)
                .map(|_| {
                    let b = barrier.clone();
                    let s = &sources;
                    let d = &shm_dir;
                    scope.spawn(move || {
                        b.wait();
                        PreparedTables::load_with_shm(129280, s, d).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let fd_ino = |fd: i32| -> (u64, u64, i32) {
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            assert_eq!(unsafe { libc::fstat(fd, &mut st) }, 0);
            let seals = unsafe { libc::fcntl(fd, libc::F_GET_SEALS) };
            (st.st_dev, st.st_ino, seals)
        };

        let expected_seals =
            libc::F_SEAL_WRITE | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_SEAL;
        let first_descs = tables[0].descriptors();
        assert_eq!(first_descs.len(), 2);
        let (w_dev, w_ino, w_seals) = fd_ino(first_descs[0]);
        let (s_dev, s_ino, s_seals) = fd_ino(first_descs[1]);
        assert_eq!(w_seals & expected_seals, expected_seals);
        assert_eq!(s_seals & expected_seals, expected_seals);
        let probe = [0xAAu8; 4];
        let write_rc = unsafe { libc::write(first_descs[0], probe.as_ptr().cast(), probe.len()) };
        assert_eq!(write_rc, -1);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );
        let mmap_rw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                4096,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                first_descs[0],
                0,
            )
        };
        assert_eq!(mmap_rw, libc::MAP_FAILED);
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::EPERM)
        );

        for peer in &tables[1..] {
            let descs = peer.descriptors();
            assert_eq!(fd_ino(descs[0]), (w_dev, w_ino, w_seals));
            assert_eq!(fd_ino(descs[1]), (s_dev, s_ino, s_seals));
        }
        drop(tables);
        assert!(!super::super::shm::has_live_plane(
            &shm_dir,
            &w_plane,
            &[(&w_file, 128, 16 * 256)]
        ));

        // 2. Symmetric broker failover: creator populates, peer B attaches, creator drops,
        //    has_live_plane stays true, peer B gathers cleanly, AND newcomer peer C attaches
        //    to the exact same memfd inode from peer B's broker without reloading.
        let owner = PreparedTables::load_with_shm(129280, &sources, &shm_dir).unwrap();
        let owner_ino = fd_ino(owner.descriptors()[0]).1;
        assert!(super::super::shm::has_live_plane(
            &shm_dir,
            &w_plane,
            &[(&w_file, 128, 16 * 256)]
        ));
        let survivor = PreparedTables::load_with_shm(129280, &sources, &shm_dir).unwrap();
        assert_eq!(fd_ino(survivor.descriptors()[0]).1, owner_ino);
        drop(owner);
        assert!(super::super::shm::has_live_plane(
            &shm_dir,
            &w_plane,
            &[(&w_file, 128, 16 * 256)]
        ));
        let newcomer = PreparedTables::load_with_shm(129280, &sources, &shm_dir).unwrap();
        assert_eq!(fd_ino(newcomer.descriptors()[0]).1, owner_ino);

        let mut reader = reader::Reader::resident(
            newcomer.data[0].0.clone(),
            newcomer.data[0].1.clone(),
            Arc::default(),
        );
        let mut out = vec![0u8; 2 * (256 + 8)];
        reader
            .gather(&newcomer.index.tables[0].planes, &[15, 0], &mut out)
            .unwrap();
        assert_eq!(&out[..256], &weights[128 + 15 * 256..128 + 16 * 256]);
        assert_eq!(&out[256..512], &weights[128..128 + 256]);
        assert_eq!(&out[512..520], &scales[64 + 15 * 8..64 + 16 * 8]);
        assert_eq!(&out[520..528], &scales[64..64 + 8]);
        drop(reader);
        drop(newcomer);
        drop(survivor);
        assert!(!super::super::shm::has_live_plane(
            &shm_dir,
            &w_plane,
            &[(&w_file, 128, 16 * 256)]
        ));

        // 3. Stale dead socket recovery (simulating a SIGKILLed prior holder).
        let dead_sock = super::super::shm::test_plane_socket_path(
            &shm_dir,
            &w_plane,
            &[(&w_file, 128, 16 * 256)],
            "999999-0",
        );
        {
            let _dead_listener = UnixListener::bind(&dead_sock).unwrap();
        }
        assert!(dead_sock.exists());
        let recovered = PreparedTables::load_with_shm(129280, &sources, &shm_dir).unwrap();
        assert!(!dead_sock.exists(), "stale dead socket should be reaped");
        let rec_ino = fd_ino(recovered.descriptors()[0]).1;
        let peer2 = PreparedTables::load_with_shm(129280, &sources, &shm_dir).unwrap();
        assert_eq!(fd_ino(peer2.descriptors()[0]).1, rec_ino);
        drop(peer2);
        drop(recovered);

        // 4. Fail-closed rejection of unsealed memfd AND tampered-content sealed memfd.
        let digest =
            super::super::shm::plane_digest(&w_plane, &[(&w_file, 128, 16 * 256)]).unwrap();
        let rogue_sock = super::super::shm::test_plane_socket_path(
            &shm_dir,
            &w_plane,
            &[(&w_file, 128, 16 * 256)],
            "0-rogue",
        );
        let _ = std::fs::remove_file(&rogue_sock);
        let rogue_listener = UnixListener::bind(&rogue_sock).unwrap();
        let plane_len = w_plane.resident_bytes().unwrap();
        let rogue = std::thread::spawn(move || {
            let (stream, _) = rogue_listener.accept().unwrap();
            let unsealed_fd = unsafe {
                libc::memfd_create(
                    c"unsealed-test".as_ptr(),
                    libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                )
            };
            assert!(unsealed_fd >= 0);
            let f = unsafe { File::from_raw_fd(unsealed_fd) };
            f.set_len(plane_len as u64).unwrap();
            super::super::shm::test_send_fd(&stream, &digest, f.as_raw_fd()).unwrap();
        });
        let err = PreparedTables::load_with_shm(129280, &sources, &shm_dir)
            .err()
            .expect("unsealed memfd must be rejected");
        assert!(
            err.to_string().contains("immutable"),
            "unexpected error: {err}"
        );
        rogue.join().unwrap();
        let _ = std::fs::remove_file(&rogue_sock);

        let rogue_listener = UnixListener::bind(&rogue_sock).unwrap();
        let rogue_tampered = std::thread::spawn(move || {
            let (stream, _) = rogue_listener.accept().unwrap();
            let bad_fd = unsafe {
                libc::memfd_create(
                    c"tampered-test".as_ptr(),
                    libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
                )
            };
            assert!(bad_fd >= 0);
            let mut f = unsafe { File::from_raw_fd(bad_fd) };
            f.write_all(&vec![0xFFu8; plane_len]).unwrap();
            let rc = unsafe { libc::fcntl(f.as_raw_fd(), libc::F_ADD_SEALS, expected_seals) };
            assert_eq!(rc, 0);
            super::super::shm::test_send_fd(&stream, &digest, f.as_raw_fd()).unwrap();
        });
        let err = PreparedTables::load_with_shm(129280, &sources, &shm_dir)
            .err()
            .expect("tampered sealed memfd must be rejected by spot-check");
        assert!(
            err.to_string().contains("differ from local checkpoint"),
            "unexpected error: {err}"
        );
        rogue_tampered.join().unwrap();

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&shm_dir);
    }
}
