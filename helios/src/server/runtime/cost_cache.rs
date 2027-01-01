/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Persistent, stale graph duration priors for authenticated single-device and
//! in-process multi-GPU (local TP) cores.

use super::super::{GraphCostCacheLocation, TransferPoolScope};
use crate::{
    execution::ExecutionManifest,
    model::ModelConfig,
    scheduler::{RequestScheduler, RetainedGraphCost},
};
use ring::rand::{SecureRandom, SystemRandom};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::OpenOptionsExt,
    path::PathBuf,
};

type CacheResult<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const SCHEMA: u32 = 5;
const MAX_BYTES: u64 = 1024 * 1024;
/// Largest accepted difference between a stored and a loaded pool capacity, as
/// a divisor of the larger one. Automatic sizing reads free memory at load, so
/// an uncapped pool changes by a few granules whenever other processes do.
const POOL_TOLERANCE_DIVISOR: u64 = 20;

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
struct Scope {
    core: [u8; 32],
    gpus: Vec<[u8; 16]>,
    executable: [u8; 32],
    cuda_driver: i32,
    kernel_driver: Option<String>,
    abi: u32,
    prepared_sequence_tokens: usize,
    max_sequence_tokens: usize,
    max_active: usize,
    prefill_chunk_size: usize,
    embedding_table_storage: Option<String>,
    graphs: Vec<String>,
}

#[derive(Deserialize)]
struct Header {
    schema: u32,
}

#[derive(Serialize, Deserialize)]
struct Stored {
    schema: u32,
    scope: Scope,
    transfer_pools: Vec<TransferPoolScope>,
    costs: Vec<RetainedGraphCost>,
}

pub(super) struct Cache {
    path: PathBuf,
    scope: Scope,
    /// Capacities of this server, compared with a stored record.
    transfer_pools: Vec<TransferPoolScope>,
    /// Capacities of the cold start behind the restored timings, if any.
    restored_pools: Option<Vec<TransferPoolScope>>,
}

fn similar_capacity(stored: u64, loaded: u64) -> bool {
    stored.abs_diff(loaded) <= stored.max(loaded) / POOL_TOLERANCE_DIVISOR
}

/// Ranks and channels must match in load order. An absent pool never matches a
/// nonempty one.
fn similar_pools(stored: &[TransferPoolScope], loaded: &[TransferPoolScope]) -> bool {
    stored.len() == loaded.len()
        && stored.iter().zip(loaded).all(|(stored, loaded)| {
            stored.rank == loaded.rank
                && stored.channel == loaded.channel
                && similar_capacity(stored.device_bytes, loaded.device_bytes)
                && similar_capacity(stored.host_bytes, loaded.host_bytes)
        })
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn topology_filename(core: &[u8; 32], gpus: &[[u8; 16]]) -> String {
    if gpus.len() == 1 {
        format!("{}-{}.json", hex(core), hex(&gpus[0]))
    } else {
        let mut digest = Sha256::new();
        digest.update((gpus.len() as u64).to_le_bytes());
        for uuid in gpus {
            digest.update(uuid);
        }
        let group: [u8; 32] = digest.finalize().into();
        format!("{}-tp{}-{}.json", hex(core), gpus.len(), hex(&group[..16]))
    }
}

fn executable_digest() -> CacheResult<[u8; 32]> {
    let mut file = File::open("/proc/self/exe")?;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(digest.finalize().into())
}

impl Cache {
    pub(super) fn new(
        location: GraphCostCacheLocation,
        rank_devices: &[i32],
        model: &ModelConfig,
        manifest: &ExecutionManifest,
    ) -> CacheResult<Self> {
        if rank_devices.is_empty() {
            return Err("graph cost cache requires at least one GPU device".into());
        }
        let mut gpus = Vec::with_capacity(rank_devices.len());
        for &device in rank_devices {
            gpus.push(crate::cuda::device_uuid(device)?);
        }
        let mut graphs: Vec<_> = manifest
            .graphs
            .iter()
            .map(|graph| {
                format!(
                    "{:?}:{}:{}:{}:{}:{}:{:?}:{}",
                    graph.kind,
                    graph.batch_capacity,
                    graph.draft_tokens,
                    graph.token_capacity,
                    graph.prefill_capacity,
                    graph.packed_token_capacity,
                    graph.sampling_mode,
                    graph.name
                )
            })
            .collect();
        graphs.sort_unstable();
        let scope = Scope {
            core: location.core,
            gpus,
            executable: executable_digest()?,
            cuda_driver: crate::cuda::driver_version()?,
            kernel_driver: fs::read_to_string("/proc/driver/nvidia/version").ok(),
            abi: manifest.abi_version,
            prepared_sequence_tokens: model.prepared_sequence_tokens,
            max_sequence_tokens: model.limits.max_sequence_tokens,
            max_active: manifest.max_active,
            prefill_chunk_size: model.limits.prefill_chunk_size,
            embedding_table_storage: manifest
                .engram
                .as_ref()
                .map(|binding| binding.storage_scope().to_owned()),
            graphs,
        };
        // A runtime upgrade replaces the incompatible record instead of
        // accumulating one file per executable.
        let path = location
            .root
            .join(topology_filename(&scope.core, &scope.gpus));
        Ok(Self {
            path,
            scope,
            transfer_pools: location.transfer_pools,
            restored_pools: None,
        })
    }

    fn read_matching(&self) -> CacheResult<Option<Stored>> {
        let file = match File::open(&self.path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        let mut bytes = Vec::new();
        file.take(MAX_BYTES + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("graph cost cache exceeds size limit".into());
        }
        let header: Header = serde_json::from_slice(&bytes)?;
        if header.schema != SCHEMA {
            return Ok(None);
        }
        let stored: Stored = serde_json::from_slice(&bytes)?;
        if stored.schema != SCHEMA
            || stored.scope != self.scope
            || !similar_pools(&stored.transfer_pools, &self.transfer_pools)
        {
            return Ok(None);
        }
        Ok(Some(stored))
    }

    pub(super) fn load(&mut self, scheduler: &mut RequestScheduler) -> CacheResult<usize> {
        let Some(stored) = self.read_matching()? else {
            return Ok(0);
        };
        let restored = scheduler.restore_graph_costs(&stored.costs)?;
        if restored > 0 {
            // A save writes every retained timing, including those not measured
            // again. Keeping the capacities of the cold start stops successive
            // changes within the tolerance from adding up.
            self.restored_pools = Some(stored.transfer_pools);
        }
        Ok(restored)
    }

    fn write_records(&self, costs: &[RetainedGraphCost]) -> CacheResult<usize> {
        let count = costs
            .iter()
            .filter(|cost| cost.nanos != 0 || cost.spec_deep_nanos.is_some_and(|d| d != 0))
            .count();
        if count == 0 {
            return Ok(0);
        }
        let bytes = serde_json::to_vec(&serde_json::json!({
            "schema": SCHEMA,
            "scope": &self.scope,
            "transfer_pools": self.restored_pools.as_ref().unwrap_or(&self.transfer_pools),
            "costs": costs,
        }))?;
        if bytes.len() as u64 > MAX_BYTES {
            return Err("graph cost cache exceeds size limit".into());
        }
        let parent = self
            .path
            .parent()
            .ok_or("graph cost cache requires a directory")?;
        fs::create_dir_all(parent)?;
        // Distinct temporary names allow independent writers to publish
        // complete snapshots without truncating a live file.
        let mut nonce = [0u8; 16];
        SystemRandom::new()
            .fill(&mut nonce)
            .map_err(|_| "cannot create cache temporary name")?;
        let temporary = parent.join(format!(".graph-cost-{}.tmp", hex(&nonce)));
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&temporary)?;
        let result = (|| -> std::io::Result<()> {
            file.write_all(&bytes)?;
            file.sync_all()?;
            drop(file);
            fs::rename(&temporary, &self.path)?;
            File::open(parent)?.sync_all()?;
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&temporary);
        }
        result?;
        Ok(count)
    }

    pub(super) fn save(&self, scheduler: &RequestScheduler) -> CacheResult<usize> {
        self.write_records(&scheduler.retained_graph_costs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Cache {
        fn read_records(&self) -> CacheResult<Option<Vec<RetainedGraphCost>>> {
            Ok(self.read_matching()?.map(|stored| stored.costs))
        }
    }

    struct Directory(PathBuf);
    impl Drop for Directory {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn fixture() -> (Directory, Cache) {
        let mut nonce = [0u8; 16];
        SystemRandom::new().fill(&mut nonce).unwrap();
        let directory = Directory(
            std::env::temp_dir().join(format!("flare-graph-cost-{}", hex(&nonce))),
        );
        let gpus = vec![[2; 16], [3; 16], [4; 16]];
        let path = directory.0.join(topology_filename(&[1; 32], &gpus));
        let cache = Cache {
            path,
            scope: Scope {
                core: [1; 32],
                gpus,
                executable: [3; 32],
                cuda_driver: 13020,
                kernel_driver: Some("driver".into()),
                abi: 1,
                prepared_sequence_tokens: 262144,
                max_sequence_tokens: 262144,
                max_active: 8,
                prefill_chunk_size: 4096,
                embedding_table_storage: None,
                graphs: vec!["Decode:1".into()],
            },
            transfer_pools: Vec::new(),
            restored_pools: None,
        };
        (directory, cache)
    }

    fn cost(key: &str, nanos: u64) -> RetainedGraphCost {
        RetainedGraphCost {
            key: key.into(),
            nanos,
            spec_deep_nanos: None,
            prefill_context_slope_ns: None,
        }
    }

    #[test]
    fn graph_cost_cache_round_trips_and_replaces_a_complete_file() {
        let (_directory, cache) = fixture();
        assert!(cache.read_records().unwrap().is_none());
        let first = vec![cost("Decode:1", 100), cost("Decode:2", 0)];
        assert_eq!(cache.write_records(&first).unwrap(), 1);
        assert_eq!(cache.read_records().unwrap(), Some(first));
        let second = vec![
            RetainedGraphCost {
                key: "Speculative:4:1:2:0:8".into(),
                nanos: 200,
                spec_deep_nanos: Some(350),
                prefill_context_slope_ns: None,
            },
            RetainedGraphCost {
                key: "Prefill:1:0:4096:0:0".into(),
                nanos: 300,
                spec_deep_nanos: None,
                prefill_context_slope_ns: Some(42.5),
            },
        ];
        assert_eq!(cache.write_records(&second).unwrap(), 2);
        assert_eq!(cache.read_records().unwrap(), Some(second.clone()));
        assert_eq!(cache.write_records(&[cost("Decode:1", 0)]).unwrap(), 0);
        assert_eq!(cache.read_records().unwrap(), Some(second));
        assert_eq!(
            fs::read_dir(cache.path.parent().unwrap()).unwrap().count(),
            1
        );
    }

    #[test]
    fn graph_cost_cache_rejects_changed_identity_topology_and_corrupt_or_oversized_records() {
        let (_directory, mut cache) = fixture();
        let costs = vec![cost("Decode:1", 100)];
        cache.write_records(&costs).unwrap();
        cache.scope.core[0] ^= 1;
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.core[0] ^= 1;
        // Single GPU UUID change or rank reorder must invalidate TP3 cache.
        cache.scope.gpus[1][0] ^= 1;
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.gpus[1][0] ^= 1;
        cache.scope.gpus.swap(0, 1);
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.gpus.swap(0, 1);
        // GPU count change must invalidate cache.
        let popped = cache.scope.gpus.pop().unwrap();
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.gpus.push(popped);
        cache.scope.executable[0] ^= 1;
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.executable[0] ^= 1;
        cache.scope.cuda_driver += 1;
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.cuda_driver -= 1;
        cache.scope.max_sequence_tokens -= 1;
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.max_sequence_tokens += 1;
        cache.scope.graphs.push("Prefill:1".into());
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.graphs.pop();
        cache.scope.embedding_table_storage =
            Some("resident=0/1,cache=67108864,scales=0,prefetch=0,workers=1".into());
        assert!(cache.read_records().unwrap().is_none());
        cache.scope.embedding_table_storage = None;
        assert_eq!(cache.read_records().unwrap(), Some(costs.clone()));
        let too_large = vec![cost(&"x".repeat(MAX_BYTES as usize), 1)];
        assert!(cache.write_records(&too_large).is_err());
        assert_eq!(cache.read_records().unwrap(), Some(costs));
        fs::write(&cache.path, b"{").unwrap();
        assert!(cache.read_records().is_err());
        fs::write(&cache.path, vec![0; MAX_BYTES as usize + 1]).unwrap();
        assert!(cache.read_records().is_err());
    }

    #[test]
    fn transfer_pool_capacities_must_match_per_rank_and_channel() {
        let (_directory, mut cache) = fixture();
        let costs = vec![cost("Decode:1", 100)];
        let pool = |rank, channel: &str, device_bytes, host_bytes| TransferPoolScope {
            rank,
            channel: channel.to_owned(),
            device_bytes,
            host_bytes,
        };
        cache.transfer_pools = vec![
            pool(0, "weights", 8192, 4096),
            pool(0, "data", 4096, 0),
            pool(1, "weights", 4096, 8192),
        ];
        assert_eq!(cache.write_records(&costs).unwrap(), 1);
        assert_eq!(cache.read_records().unwrap(), Some(costs.clone()));

        // A change to one channel or its rank can affect which
        // transfers can hit a pool, even when GPU topology and graphs match.
        for (index, changed) in [
            (0, pool(0, "weights", 4096, 4096)),
            (0, pool(0, "weights", 8192, 0)),
            (1, pool(0, "other", 4096, 0)),
            (2, pool(2, "weights", 4096, 8192)),
        ] {
            let original = std::mem::replace(&mut cache.transfer_pools[index], changed);
            assert_eq!(cache.read_records().unwrap(), None);
            cache.transfer_pools[index] = original;
        }
        assert_eq!(cache.read_records().unwrap(), Some(costs));
        cache.transfer_pools.clear();
        assert_eq!(cache.read_records().unwrap(), None);
    }

    #[test]
    fn automatic_pool_sizing_jitter_keeps_priors_within_tolerance() {
        const GRANULE: u64 = 2 << 20;
        const GIB: u64 = 1 << 30;
        let (_directory, mut cache) = fixture();
        let costs = vec![cost("Decode:1", 100)];
        let pools = |device_bytes, host_bytes| {
            vec![TransferPoolScope {
                rank: 0,
                channel: "weights".to_owned(),
                device_bytes,
                host_bytes,
            }]
        };
        cache.transfer_pools = pools(20 * GIB, 40 * GIB);
        cache.write_records(&costs).unwrap();

        for (device, host, matches) in [
            (20 * GIB - GRANULE, 40 * GIB + GRANULE, true),
            (19 * GIB, 38 * GIB, true),
            (19 * GIB - GRANULE, 40 * GIB, false),
            (20 * GIB, 38 * GIB - GRANULE, false),
            (20 * GIB, 43 * GIB, false),
            (20 * GIB, 0, false),
            (0, 40 * GIB, false),
        ] {
            cache.transfer_pools = pools(device, host);
            assert_eq!(
                cache.read_records().unwrap().is_some(),
                matches,
                "device {device} host {host}"
            );
        }

        // An absent host pool matches only an absent host pool.
        cache.transfer_pools = pools(20 * GIB, 0);
        cache.write_records(&costs).unwrap();
        assert_eq!(cache.read_records().unwrap(), Some(costs));
        cache.transfer_pools = pools(20 * GIB, GRANULE);
        assert_eq!(cache.read_records().unwrap(), None);
        assert!(similar_capacity(u64::MAX, u64::MAX));
    }

    #[test]
    fn successive_pool_changes_within_tolerance_do_not_accumulate() {
        const GIB: u64 = 1 << 30;
        let (_directory, mut cache) = fixture();
        let pools = |host_bytes| {
            vec![TransferPoolScope {
                rank: 0,
                channel: "weights".to_owned(),
                device_bytes: 20 * GIB,
                host_bytes,
            }]
        };
        let cold = || {
            let mut scheduler = crate::scheduler::tests::scheduler(2, 4, 40);
            scheduler
                .graph_durations(&crate::scheduler::tests::duration_graphs(2))
                .unwrap();
            scheduler
        };
        cache.transfer_pools = pools(40 * GIB);
        let measured = cache
            .save(&crate::scheduler::tests::scheduler(2, 4, 40))
            .unwrap();
        assert!(measured > 0);

        // Each start restores the timings, serves nothing and saves on shutdown.
        for host in [41 * GIB, 42 * GIB, 39 * GIB, 38 * GIB, 42 * GIB] {
            cache.transfer_pools = pools(host);
            cache.restored_pools = None;
            let mut scheduler = cold();
            assert_eq!(cache.load(&mut scheduler).unwrap(), measured, "host {host}");
            assert_eq!(cache.save(&scheduler).unwrap(), measured);
        }

        // Within 5% of the previous start, but not of the measured capacity.
        cache.transfer_pools = pools(44 * GIB);
        cache.restored_pools = None;
        assert_eq!(cache.load(&mut cold()).unwrap(), 0);

        // A cold start records its own capacity.
        cache
            .save(&crate::scheduler::tests::scheduler(2, 4, 40))
            .unwrap();
        cache.transfer_pools = pools(46 * GIB);
        assert_eq!(cache.load(&mut cold()).unwrap(), measured);

        // Another load still compares records with this server's 46 GiB, not
        // with the restored 44 GiB: 48 GiB matches and 42 GiB does not.
        for (host, restored) in [(48 * GIB, measured), (42 * GIB, 0)] {
            let other = Cache {
                path: cache.path.clone(),
                scope: serde_json::from_value(serde_json::to_value(&cache.scope).unwrap())
                    .unwrap(),
                transfer_pools: pools(host),
                restored_pools: None,
            };
            other
                .save(&crate::scheduler::tests::scheduler(2, 4, 40))
                .unwrap();
            assert_eq!(cache.load(&mut cold()).unwrap(), restored, "host {host}");
        }
    }

    #[test]
    fn records_without_transfer_pool_scope_are_cold_misses() {
        let (_directory, cache) = fixture();
        cache.write_records(&[cost("Decode:1", 100)]).unwrap();
        let mut stored: serde_json::Value =
            serde_json::from_slice(&fs::read(&cache.path).unwrap()).unwrap();
        stored["schema"] = 4.into();
        stored.as_object_mut().unwrap().remove("transfer_pools");
        fs::write(&cache.path, serde_json::to_vec(&stored).unwrap()).unwrap();
        assert_eq!(cache.read_records().unwrap(), None);
    }

    #[test]
    fn embedding_table_storage_round_trips_and_rejects_mismatched_or_schema_three_records() {
        let (_directory, mut cache) = fixture();
        let costs = vec![cost("Decode:1", 100)];
        let disk = "resident=0/1,cache=67108864,scales=0,prefetch=0,workers=2".to_owned();
        let ram = "resident=1/1,cache=0,scales=0,prefetch=0,workers=0".to_owned();

        cache.scope.embedding_table_storage = Some(disk.clone());
        assert_eq!(cache.write_records(&costs).unwrap(), 1);
        assert_eq!(cache.read_records().unwrap(), Some(costs.clone()));

        cache.scope.embedding_table_storage = Some(ram);
        assert!(cache.read_records().unwrap().is_none());

        cache.scope.embedding_table_storage = None;
        assert!(cache.read_records().unwrap().is_none());

        // Schema-3 payloads omit `embedding_table_storage` and must return Ok(None)
        // rather than failing full deserialization.
        let mut schema_three = serde_json::json!({
            "schema": 3,
            "scope": &cache.scope,
            "costs": &costs,
        });
        schema_three["scope"]
            .as_object_mut()
            .unwrap()
            .remove("embedding_table_storage");
        fs::write(&cache.path, serde_json::to_vec(&schema_three).unwrap()).unwrap();
        assert!(cache.read_records().unwrap().is_none());

        cache.scope.embedding_table_storage = Some(disk);
        assert!(cache.read_records().unwrap().is_none());
    }
}
