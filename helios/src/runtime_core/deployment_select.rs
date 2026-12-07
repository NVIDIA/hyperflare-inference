/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Capability-based deployment selection for multi-deployment payload cores.
//!
//! When a payload core contains multiple deployments for one `(architecture, tensor_parallel)`
//! topology, selection evaluates every authenticated deployment purely from its structural
//! capabilities (`Capacity::DEVICE_POOL`, `Execution.async_transfers`, `ExternalExtentTable`,
//! concurrency, and speculative widths) and pre-context memory feasibility against the target
//! devices and [`LoadOptions`]. No deployment variant names or policy labels exist in metadata
//! or selection logic.
//!
//! When the caller specifies no pool overrides, selection prefers deployments in strict residency
//! order: pure-VRAM fixed residency first whenever it fits, then fixed residency backed by
//! mapped-host weights, then pooled deployments without external disk extents (if present), and
//! finally pooled asynchronous-transfer deployments (which then fill pinned host RAM before
//! spilling cold extents to disk as a last resort).

use crate::{
    Result,
    core::schema::{self, wire as pwire},
};

use super::{
    DeviceCapability, KvCacheLimit, LoadOptions, MemoryLimit,
    format::invalid,
    memory::{
        HEADROOM_BYTES, MemorySnapshot, async_transfer_device_reserve_from_specs, limited_budget,
    },
    protobuf::wire as rwire,
};

/// Conservative allowance for CUDA context creation, module images, and graph runtime structures
/// when estimating pre-context device memory feasibility before `cuCtxCreate`.
const PRE_CONTEXT_OVERHEAD_BYTES: u64 = 512 << 20;

/// Per-rank static and runtime-sized memory profile extracted from one authenticated `RankBody`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankMemoryProfile {
    pub rank: u32,
    pub fixed_device_bytes: u64,
    pub fixed_mapped_host_bytes: u64,
    pub device_pools: Vec<DevicePoolBounds>,
    pub kv_page_unit_bytes: u64,
    pub kv_page_alignment: u64,
    pub kv_page_maximum: u64,
    pub state_row_unit_bytes: u64,
    pub state_row_alignment: u64,
    pub state_row_maximum: u64,
    /// `(alignment, max_host_pool_bytes)` for every declared `Execution.async_transfers` channel.
    pub async_channels: Vec<(u32, u64)>,
    pub has_external_extents: bool,
}

/// Bounds of one runtime-sized `Capacity::DEVICE_POOL` allocation on one rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DevicePoolBounds {
    pub min_bytes: u64,
    pub max_bytes: u64,
    pub alignment: u64,
}

/// Structural capabilities and memory requirements of one authenticated deployment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeploymentCapabilities {
    pub index: usize,
    pub deployment_id: String,
    pub hardware_identity: String,
    pub architecture: [i32; 2],
    pub tensor_parallel: u32,
    pub cluster_world: Option<u32>,
    pub has_device_pool: bool,
    pub has_async_transfers: bool,
    pub has_external_extents: bool,
    pub has_mapped_host_weights: bool,
    pub max_active: u64,
    pub speculative_widths: Vec<u64>,
    pub max_draft_tokens: u64,
    pub has_decode_graph: bool,
    pub spec_state_rows_per_request: u64,
    pub plain_state_rows_per_request: u64,
    pub max_sequence_tokens: u64,
    pub page_tokens: u64,
    pub reserve_bytes: u64,
    pub ranks: Vec<RankMemoryProfile>,
}

/// Selection inputs supplied by a caller before CUDA contexts are created.
#[derive(Clone, Debug, Default)]
pub struct CapabilitySelection {
    /// Pre-context capabilities of the target local CUDA devices (one per local rank).
    pub devices: Vec<DeviceCapability>,
    /// Available and total host RAM for discrete mapped-host and async-transfer sizing.
    /// When `None`, Helios queries the local host budget when needed.
    pub host_ram: Option<MemorySnapshot>,
    /// Effective serving load options (memory limits, pool limits, concurrency, speculation).
    pub options: LoadOptions,
}

/// Pre-context capabilities observed on one host serving a single rank of a multi-host deployment.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct RankCapability {
    /// Observed GPU capability for this rank's local device, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<DeviceCapability>,
    /// Raw host RAM snapshot on this rank's host, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub host_ram: Option<MemorySnapshot>,
}

/// Outcome of capability-based deployment selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SelectedDeployment {
    pub index: usize,
    pub deployment_id: String,
    /// Short human-readable summary of why this deployment was selected among multiple candidates.
    pub summary: String,
}

impl DeploymentCapabilities {
    /// Extract structural capabilities from an authenticated `DeploymentBody` and its `RankBody`s.
    pub fn from_bodies(
        index: usize,
        hardware_identity: &str,
        deployment: &pwire::DeploymentBody,
        ranks: &[pwire::RankBody],
    ) -> Result<Self> {
        if deployment.architecture.len() != 2 {
            return Err(invalid("deployment architecture must specify [major, minor]"));
        }
        let architecture = [deployment.architecture[0], deployment.architecture[1]];
        let contract = deployment.contract.as_ref();
        let page_tokens = contract.map_or(0, |c| c.page_tokens).max(1);
        let max_sequence_tokens = contract.map_or(0, |c| c.max_sequence_tokens);
        let reserve_bytes = contract.and_then(|c| c.reserve_bytes).unwrap_or(0);
        let speculative_widths = contract
            .map(|c| c.speculative_widths.clone())
            .unwrap_or_default();
        let execution_graphs = ranks
            .first()
            .and_then(|r| r.execution.as_ref())
            .map(|e| e.graphs.as_slice())
            .unwrap_or(&[]);
        let has_decode_graph = execution_graphs.is_empty()
            || execution_graphs.iter().any(|g| g.kind == "decode");
        let max_draft_tokens = if execution_graphs.is_empty() {
            speculative_widths
                .iter()
                .copied()
                .max()
                .unwrap_or(1)
                .saturating_sub(1)
        } else {
            execution_graphs
                .iter()
                .filter(|g| g.kind == "speculative" && g.draft_source == 1)
                .filter_map(|g| g.draft_tokens)
                .max()
                .unwrap_or(0) as u64
        };
        let model_graphs = contract
            .and_then(|c| c.model_contract.as_ref())
            .map(|m| m.graphs.as_slice())
            .unwrap_or(&[]);
        let spec_state_rows_per_request = model_graphs
            .iter()
            .map(|g| g.state_rows_per_request)
            .max()
            .unwrap_or(1)
            .max(1);
        let plain_state_rows_per_request = model_graphs
            .iter()
            .filter(|g| g.kind != rwire::GraphOperation::Speculative as i32)
            .map(|g| g.state_rows_per_request)
            .max()
            .unwrap_or(1)
            .max(1);
        let mut max_active = contract.and_then(|c| c.max_active).unwrap_or(0);
        if max_active == 0 {
            max_active = ranks
                .first()
                .and_then(|r| r.execution.as_ref())
                .map_or(1, |e| e.max_active)
                .max(1);
        }

        let mut has_device_pool = false;
        let mut has_async_transfers = false;
        let mut has_external_extents = false;
        let mut has_mapped_host_weights = false;
        let mut rank_profiles = Vec::with_capacity(ranks.len());

        for rank in ranks {
            let mut fixed_device_bytes = 0u64;
            let mut fixed_mapped_host_bytes = 0u64;
            let mut mapped_host_allocations = std::collections::HashSet::new();
            let mut device_pools = Vec::new();
            let mut kv_page_unit_bytes = 0u64;
            let mut kv_page_alignment = 1u64;
            let mut kv_page_maximum = u64::MAX;
            let mut state_row_unit_bytes = 0u64;
            let mut state_row_alignment = 1u64;
            let mut state_row_maximum = 0u64;

            for alloc in &rank.allocations {
                if let Some(sizing) = &alloc.sizing {
                    match rwire::Capacity::try_from(sizing.capacity) {
                        Ok(rwire::Capacity::DevicePool) => {
                            has_device_pool = true;
                            let (min_bytes, max_bytes) = schema::sizing_bounds_bytes(
                                sizing.unit_bytes,
                                sizing.minimum,
                                sizing.maximum,
                                alloc.alignment,
                            )
                            .ok_or_else(|| invalid("device pool sizing bounds overflow"))?;
                            device_pools.push(DevicePoolBounds {
                                min_bytes,
                                max_bytes,
                                alignment: alloc.alignment,
                            });
                        }
                        Ok(rwire::Capacity::KvPages) => {
                            kv_page_unit_bytes = kv_page_unit_bytes
                                .checked_add(sizing.unit_bytes)
                                .ok_or_else(|| invalid("KV page size overflow"))?;
                            kv_page_alignment = kv_page_alignment.max(alloc.alignment.max(1));
                            kv_page_maximum = kv_page_maximum.min(sizing.maximum);
                        }
                        Ok(rwire::Capacity::StateRows) => {
                            state_row_unit_bytes = state_row_unit_bytes
                                .checked_add(sizing.unit_bytes)
                                .ok_or_else(|| invalid("state row size overflow"))?;
                            state_row_alignment = state_row_alignment.max(alloc.alignment.max(1));
                            state_row_maximum = sizing.maximum;
                        }
                        Err(_) => {}
                    }
                } else {
                    match rwire::Memory::try_from(alloc.memory) {
                        Ok(rwire::Memory::Device) => {
                            fixed_device_bytes = fixed_device_bytes
                                .checked_add(alloc.nbytes)
                                .ok_or_else(|| invalid("fixed device memory overflow"))?;
                        }
                        Ok(rwire::Memory::MappedHost) => {
                            fixed_mapped_host_bytes = fixed_mapped_host_bytes
                                .checked_add(alloc.nbytes)
                                .ok_or_else(|| invalid("fixed mapped host memory overflow"))?;
                            mapped_host_allocations.insert(alloc.name.as_str());
                        }
                        Ok(rwire::Memory::Peer) | Err(_) => {}
                    }
                }
            }
            if !mapped_host_allocations.is_empty()
                && (rank.initializers.iter().any(|init| {
                    mapped_host_allocations.contains(init.allocation.as_str())
                        && is_weight_payload(init.source.as_ref())
                }) || rank.strided_initializers.iter().any(|strided| {
                    is_weight_payload(strided.source.as_ref())
                        && strided
                            .fields
                            .iter()
                            .any(|field| mapped_host_allocations.contains(field.allocation.as_str()))
                }))
            {
                has_mapped_host_weights = true;
            }
            if kv_page_maximum == u64::MAX {
                kv_page_maximum = 0;
            }

            let async_channels: Vec<(u32, u64)> = rank
                .execution
                .as_ref()
                .map(|exec| {
                    exec.async_transfers
                        .iter()
                        .map(|c| (c.alignment, c.max_host_pool_bytes))
                        .collect()
                })
                .unwrap_or_default();
            if !async_channels.is_empty() {
                has_async_transfers = true;
            }
            let rank_has_extents = !rank.external_extents.is_empty()
                || rank.execution.as_ref().is_some_and(|exec| {
                    exec.async_transfers
                        .iter()
                        .any(|channel| !channel.extents.is_empty())
                });
            if rank_has_extents {
                has_external_extents = true;
            }

            rank_profiles.push(RankMemoryProfile {
                rank: rank.rank,
                fixed_device_bytes,
                fixed_mapped_host_bytes,
                device_pools,
                kv_page_unit_bytes,
                kv_page_alignment,
                kv_page_maximum,
                state_row_unit_bytes,
                state_row_alignment,
                state_row_maximum,
                async_channels,
                has_external_extents: rank_has_extents,
            });
        }

        let tensor_parallel = if deployment.tensor_parallel == 0 {
            ranks.len() as u32
        } else {
            deployment.tensor_parallel
        };

        Ok(Self {
            index,
            deployment_id: deployment.deployment_id.clone(),
            hardware_identity: hardware_identity.to_owned(),
            architecture,
            tensor_parallel,
            cluster_world: deployment.cluster.as_ref().map(|c| c.world),
            has_device_pool,
            has_async_transfers,
            has_external_extents,
            has_mapped_host_weights,
            max_active,
            speculative_widths,
            max_draft_tokens,
            has_decode_graph,
            spec_state_rows_per_request,
            plain_state_rows_per_request,
            max_sequence_tokens,
            page_tokens,
            reserve_bytes,
            ranks: rank_profiles,
        })
    }

    /// Structural preference rank: pure-VRAM residency first, then resident deployments backed by
    /// mapped-host weights, then non-disk pooled, then disk-capable pooled offload, broken
    /// deterministically by `deployment_id`.
    pub fn structural_rank(&self) -> (bool, bool, bool, bool, &str) {
        (
            self.has_external_extents,
            self.has_async_transfers,
            self.has_device_pool,
            self.has_mapped_host_weights,
            self.deployment_id.as_str(),
        )
    }

    /// Concise structural capability label for operator logs and diagnostics.
    pub fn mode_label(&self) -> &'static str {
        match (
            self.has_device_pool,
            self.has_async_transfers,
            self.has_external_extents,
            self.has_mapped_host_weights,
        ) {
            (false, false, false, false) => "resident",
            (false, false, false, true) => "resident + mapped host",
            (true, true, true, _) => "pooled + async offload",
            (true, true, false, _) => "pooled + async",
            (true, false, _, _) => "pooled",
            (false, true, _, _) => "async",
            (false, false, true, _) => "external extents",
        }
    }

    /// Return `Ok(())` when this deployment satisfies the requested serving capabilities in
    /// `options`, or a diagnostic explanation naming this deployment when it does not.
    pub fn check_requested_capabilities(
        &self,
        options: &LoadOptions,
    ) -> std::result::Result<(), String> {
        if let Some(req_active) = options.max_concurrency
            && self.max_active < req_active as u64
        {
            return Err(format!(
                "{}: max_active {} < requested {}",
                self.deployment_id, self.max_active, req_active
            ));
        }
        if let Some(req_draft) = options.mtp_draft_tokens {
            if req_draft == 0 && !self.has_decode_graph {
                return Err(format!(
                    "{}: does not include non-speculative decode graphs (re-export with --include-no-mtp)",
                    self.deployment_id
                ));
            }
            if req_draft > 0 && req_draft as u64 > self.max_draft_tokens {
                return Err(format!(
                    "{}: supports at most {} speculative draft tokens, requested {}",
                    self.deployment_id, self.max_draft_tokens, req_draft
                ));
            }
        }
        if options.pool_vram_limit.is_some() && !self.has_device_pool {
            return Err(format!(
                "{}: no runtime-sized DEVICE_POOL for --pool-vram",
                self.deployment_id
            ));
        }
        if options.pool_ram_limit.is_some() && !self.has_async_transfers {
            return Err(format!(
                "{}: no async transfer channel for --pool-ram",
                self.deployment_id
            ));
        }
        Ok(())
    }

    /// Default serving headroom reserved beyond fixed allocations, minimum pools, and minimum
    /// caches when no explicit `--memory-limit` overrides it. Matches `memory.rs::headroom`.
    pub fn serving_headroom_bytes(&self) -> u64 {
        self.reserve_bytes.saturating_add(HEADROOM_BYTES)
    }

    /// Minimum aligned `Capacity::DEVICE_POOL` bytes required on `rank`.
    pub fn min_device_pool_bytes(rank: &RankMemoryProfile) -> Result<u64> {
        rank.device_pools.iter().try_fold(0u64, |acc, pool| {
            acc.checked_add(pool.min_bytes)
                .ok_or_else(|| invalid("minimum device pool footprint overflow"))
        })
    }

    /// Minimum device-memory bytes required on one rank before serving starts (excluding serving
    /// headroom and any implicit integrated host/system reserve).
    ///
    /// When `integrated` is true, fixed mapped-host allocations share unified DRAM with device
    /// allocations and `async_host_ram` is ignored because integrated `AsyncTransfer` host pools
    /// auto-clamp to remaining unified DRAM. When `integrated` is false,
    /// `total_fixed_mapped_host_bytes` contributes only its GPU page tables (`ceil(bytes / 512)`)
    /// and `async_host_ram` bounds discrete `AsyncTransfer` reserves.
    pub fn min_rank_device_bytes(
        &self,
        rank: &RankMemoryProfile,
        options: &LoadOptions,
        integrated: bool,
        local_ranks: usize,
        total_fixed_mapped_host_bytes: u64,
        async_host_ram: MemorySnapshot,
    ) -> Result<u64> {
        Ok(self
            .rank_minimums(
                rank,
                options,
                integrated,
                local_ranks,
                total_fixed_mapped_host_bytes,
                async_host_ram,
            )?
            .total())
    }

    fn rank_minimums(
        &self,
        rank: &RankMemoryProfile,
        options: &LoadOptions,
        integrated: bool,
        local_ranks: usize,
        total_fixed_mapped_host_bytes: u64,
        async_host_ram: MemorySnapshot,
    ) -> Result<RankMinimums> {
        let fixed = if integrated {
            rank.fixed_device_bytes
                .saturating_add(rank.fixed_mapped_host_bytes)
                .saturating_add(PRE_CONTEXT_OVERHEAD_BYTES)
        } else {
            rank.fixed_device_bytes
                .saturating_add(PRE_CONTEXT_OVERHEAD_BYTES)
                .saturating_add(total_fixed_mapped_host_bytes.div_ceil(512))
        };
        let min_pools = Self::min_device_pool_bytes(rank)?;
        let min_cache = self.min_cache_bytes(rank, options)?;
        let async_budget = if integrated {
            async_transfer_device_reserve_from_specs(
                &rank.async_channels,
                0,
                0,
                1,
                options.pool_ram_limit,
                true,
            )
        } else {
            async_transfer_device_reserve_from_specs(
                &rank.async_channels,
                async_host_ram.free,
                async_host_ram.total,
                local_ranks.max(1),
                options.pool_ram_limit,
                false,
            )
        };
        Ok(RankMinimums {
            fixed,
            min_pools,
            min_cache,
            async_reserve: async_budget.device_reserve,
        })
    }

    /// Evaluate pre-context memory and pool feasibility on one host's local `devices` and
    /// `host_ram`.
    pub fn check_feasibility(
        &self,
        devices: &[DeviceCapability],
        host_ram: MemorySnapshot,
        requested_rank: Option<u32>,
        options: &LoadOptions,
    ) -> Result<Feasibility> {
        check_deployment_feasibility(self, devices, host_ram, requested_rank, options)
    }

    /// Minimum physical cache bytes (execution state rows + minimum KV pages) required on `rank`
    /// under `options`.
    fn min_cache_bytes(&self, rank: &RankMemoryProfile, options: &LoadOptions) -> Result<u64> {
        let active = options
            .max_concurrency
            .map(|n| n as u64)
            .unwrap_or(self.max_active)
            .clamp(1, self.max_active.max(1));
        let speculating = options.mtp_draft_tokens != Some(0) && self.max_draft_tokens > 0;
        let rows_per_request = if speculating {
            self.spec_state_rows_per_request
        } else {
            self.plain_state_rows_per_request
        }
        .max(1);
        let execution_rows = active
            .checked_mul(rows_per_request)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| invalid("execution row count overflow"))?;
        let state_bytes = if rank.state_row_unit_bytes > 0 {
            let align = rank.state_row_alignment.max(1);
            let span = schema::align_up_product(rank.state_row_unit_bytes, execution_rows, align)
                .ok_or_else(|| invalid("minimum state row footprint overflow"))?;
            let saved = super::cache_memory::sentinel_saved_bytes(rank.state_row_unit_bytes, align);
            span.saturating_sub(saved)
        } else {
            0
        };
        let min_pages = match options.kv_cache_limit {
            KvCacheLimit::Memory => {
                let target = active.saturating_mul(8192u64.div_ceil(self.page_tokens.max(1)));
                if rank.kv_page_maximum > 0 {
                    target.min(rank.kv_page_maximum)
                } else {
                    target
                }
            }
            KvCacheLimit::Context | KvCacheLimit::Concurrency => active,
        };
        let kv_bytes = if rank.kv_page_unit_bytes > 0 && min_pages > 0 {
            let align = rank.kv_page_alignment.max(1);
            schema::align_up_product(rank.kv_page_unit_bytes, min_pages, align)
                .ok_or_else(|| invalid("minimum KV cache footprint overflow"))?
        } else {
            0
        };
        state_bytes
            .checked_add(kv_bytes)
            .ok_or_else(|| invalid("minimum cache footprint overflow"))
    }
}

fn is_weight_payload(source: Option<&pwire::PayloadUse>) -> bool {
    source.is_some_and(|use_| {
        matches!(
            pwire::PayloadRole::try_from(use_.role),
            Ok(pwire::PayloadRole::Weights | pwire::PayloadRole::TunedWeights)
        )
    })
}

#[derive(Clone, Copy, Debug)]
struct RankMinimums {
    fixed: u64,
    min_pools: u64,
    min_cache: u64,
    async_reserve: u64,
}

impl RankMinimums {
    fn total(self) -> u64 {
        self.fixed
            .saturating_add(self.min_pools)
            .saturating_add(self.min_cache)
            .saturating_add(self.async_reserve)
    }
}

/// Scope of a pre-context feasibility rejection on one host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InfeasibilityScope {
    /// Rejection applies to the whole host (shared integrated DRAM, host RAM for fixed
    /// mapped-host weights, missing deployment rank, or insufficient local device count).
    Host,
    /// Rejection applies to one or more specific target GPUs on the host.
    Device,
}

/// Result of pre-context deployment feasibility checking on one host.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Feasibility {
    Feasible,
    Infeasible {
        scope: InfeasibilityScope,
        reason: String,
    },
}

fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1u64 << 30) as f64)
}

fn check_device_pool_minimums(
    rank: &RankMemoryProfile,
    avail_after_async: u64,
    min_cache: u64,
    device_total: u64,
    pool_vram_limit: Option<super::PoolMemoryLimit>,
) -> Option<String> {
    if rank.device_pools.is_empty() {
        return None;
    }
    let mut rem = avail_after_async;
    for (idx, pool) in rank.device_pools.iter().enumerate() {
        let later_mins: u64 = rank.device_pools[idx + 1..]
            .iter()
            .fold(0u64, |acc, later| acc.saturating_add(later.min_bytes));
        let avail_for_pool = rem.saturating_sub(min_cache.saturating_add(later_mins));
        let cap_bytes = pool_vram_limit.map(|limit| limit.cap_bytes(avail_for_pool, device_total));
        let chosen = crate::async_transfer::resolve_pool_bytes(
            avail_for_pool,
            cap_bytes,
            pool.max_bytes,
            pool.alignment,
        );
        if chosen < pool.min_bytes {
            return Some(format!(
                "rank {} device pool requires >= {}, cap/memory allows {}",
                rank.rank,
                format_gib(pool.min_bytes),
                format_gib(chosen),
            ));
        }
        rem = rem.saturating_sub(chosen);
    }
    None
}

fn check_deployment_feasibility(
    cap: &DeploymentCapabilities,
    devices: &[DeviceCapability],
    host_ram: MemorySnapshot,
    requested_rank: Option<u32>,
    options: &LoadOptions,
) -> Result<Feasibility> {
    if devices.is_empty() {
        return Ok(Feasibility::Feasible);
    }
    let host_prefix = requested_rank.map_or(String::new(), |rank| format!("rank {rank} "));
    let selected_ranks: Vec<&RankMemoryProfile> = match requested_rank {
        Some(rank_id) => {
            let Some(rank) = cap.ranks.iter().find(|r| r.rank == rank_id) else {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason: format!("rank {rank_id} is not present in deployment"),
                });
            };
            vec![rank]
        }
        // Rank zero of a multi-host deployment runs only rank 0 locally on host 0; cluster-wide
        // feasibility across remote hosts uses `select_cluster_deployment`.
        None if cap.cluster_world.is_some() => {
            let Some(rank) = cap.ranks.iter().find(|r| r.rank == 0) else {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason: "rank 0 is not present in deployment".into(),
                });
            };
            vec![rank]
        }
        None => cap.ranks.iter().collect(),
    };
    if devices.len() < selected_ranks.len() {
        return Ok(Feasibility::Infeasible {
            scope: InfeasibilityScope::Host,
            reason: format!(
                "{host_prefix}requires {} devices, but only {} were provided",
                selected_ranks.len(),
                devices.len()
            ),
        });
    }
    for (rank, dev) in selected_ranks.iter().zip(devices.iter()) {
        if dev.architecture != cap.architecture {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "rank {} targets SM{}.{}, device is SM{}.{}",
                    rank.rank,
                    cap.architecture[0],
                    cap.architecture[1],
                    dev.architecture[0],
                    dev.architecture[1],
                ),
            });
        }
    }
    let headroom = cap.serving_headroom_bytes();
    let discrete_ranks = devices
        .iter()
        .take(selected_ranks.len())
        .filter(|d| !d.integrated)
        .count();
    let integrated_count = devices
        .iter()
        .take(selected_ranks.len())
        .filter(|d| d.integrated)
        .count();

    // Shared unified-DRAM feasibility across all local integrated GPUs, matching `memory.rs`.
    if integrated_count > 0 {
        let mut shared_fixed = 0u64;
        let mut shared_min_total = 0u64;
        let mut shared_memory: Option<MemorySnapshot> = None;
        let mut integrated_ranks = Vec::with_capacity(integrated_count);

        for (rank, dev) in selected_ranks.iter().zip(devices.iter()) {
            if !dev.integrated {
                continue;
            }
            shared_memory = Some(match shared_memory {
                None => dev.memory,
                Some(prev) => MemorySnapshot {
                    free: prev.free.min(dev.memory.free),
                    total: prev.total.min(dev.memory.total),
                },
            });
            let mins = cap.rank_minimums(rank, options, true, 1, 0, MemorySnapshot::default())?;
            shared_fixed = shared_fixed.saturating_add(mins.fixed);
            shared_min_total = shared_min_total.saturating_add(mins.total());
            integrated_ranks.push((rank, dev, mins.min_pools, mins.min_cache));
        }

        let memory = shared_memory.unwrap();
        let Some(post_load_free) = memory.free.min(memory.total).checked_sub(shared_fixed) else {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                reason: format!(
                    "{host_prefix}needs {} > {} free unified memory",
                    format_gib(shared_min_total),
                    format_gib(memory.free.min(memory.total)),
                ),
            });
        };
        let post_load_memory = MemorySnapshot {
            free: post_load_free,
            total: memory.total,
        };
        let avail_after_fixed = match limited_budget(
            post_load_memory,
            shared_fixed,
            options.memory_limit,
            headroom,
            true,
            0,
        ) {
            Ok(avail) => avail,
            Err(_) => {
                let budget_cap = options
                    .memory_limit
                    .and_then(|l| l.occupied_bytes(memory.total))
                    .unwrap_or(memory.free);
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason: format!(
                        "{host_prefix}needs {} > {} unified budget",
                        format_gib(shared_min_total),
                        format_gib(budget_cap),
                    ),
                });
            }
        };
        // Match `memory.rs`: apply `limited_budget` and divide across local integrated ranks
        // before computing `AsyncTransfer` reserves and checking `DEVICE_POOL` minimums.
        let per_rank_avail = avail_after_fixed / (integrated_count as u64);
        for (rank, dev, min_pools, min_cache) in integrated_ranks {
            let ram_avail = per_rank_avail.saturating_sub(min_cache.saturating_add(min_pools));
            let async_budget = async_transfer_device_reserve_from_specs(
                &rank.async_channels,
                ram_avail,
                if host_ram.total > 0 {
                    host_ram.total
                } else {
                    dev.memory.total
                },
                1,
                options.pool_ram_limit,
                true,
            );
            let post_fixed_needed = min_pools
                .saturating_add(min_cache)
                .saturating_add(async_budget.device_reserve);
            if post_fixed_needed > per_rank_avail {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason: format!(
                        "{host_prefix}needs {} > {} available unified memory",
                        format_gib(
                            shared_fixed.saturating_add(
                                post_fixed_needed.saturating_mul(integrated_count as u64)
                            )
                        ),
                        format_gib(shared_fixed.saturating_add(avail_after_fixed)),
                    ),
                });
            }
            if let Some(reason) = check_device_pool_minimums(
                rank,
                per_rank_avail.saturating_sub(async_budget.device_reserve),
                min_cache,
                dev.memory.total,
                options.pool_vram_limit,
            ) {
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Host,
                    reason,
                });
            }
        }
    }

    // Aggregate fixed `MappedHost` feasibility across all local discrete ranks before per-rank
    // VRAM checks, and subtract those fixed host bytes from the RAM available to async transfers.
    let total_fixed_mapped_host = selected_ranks
        .iter()
        .zip(devices.iter())
        .filter(|(_, dev)| !dev.integrated)
        .fold(0u64, |acc, (rank, _)| {
            acc.saturating_add(rank.fixed_mapped_host_bytes)
        });
    if discrete_ranks > 0 && host_ram.total > 0 && total_fixed_mapped_host > host_ram.free {
        return Ok(Feasibility::Infeasible {
            scope: InfeasibilityScope::Host,
            reason: format!(
                "{host_prefix}needs {} fixed mapped host memory > {} available host RAM",
                format_gib(total_fixed_mapped_host),
                format_gib(host_ram.free),
            ),
        });
    }
    let async_host_ram = MemorySnapshot {
        free: flare_selene::offload::host_pool_budget_from(
            host_ram.free.saturating_sub(total_fixed_mapped_host),
            host_ram.total,
            0,
            options.pool_ram_limit.is_none(),
        ),
        total: host_ram.total,
    };

    // Per-rank feasibility for discrete GPUs.
    for (rank, dev) in selected_ranks.iter().zip(devices.iter()) {
        if dev.integrated {
            continue;
        }
        let mins = cap.rank_minimums(
            rank,
            options,
            false,
            discrete_ranks.max(1),
            total_fixed_mapped_host,
            async_host_ram,
        )?;
        let Some(post_load_free) = dev.memory.free.min(dev.memory.total).checked_sub(mins.fixed)
        else {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "rank {} needs {} > {} free",
                    rank.rank,
                    format_gib(mins.total()),
                    format_gib(dev.memory.free.min(dev.memory.total)),
                ),
            });
        };
        let post_load_memory = MemorySnapshot {
            free: post_load_free,
            total: dev.memory.total,
        };
        let avail_after_fixed = match limited_budget(
            post_load_memory,
            mins.fixed,
            options.memory_limit,
            headroom,
            false,
            0,
        ) {
            Ok(avail) => avail,
            Err(_) => {
                let budget_cap = options
                    .memory_limit
                    .and_then(|l| l.occupied_bytes(dev.memory.total))
                    .unwrap_or(dev.memory.free);
                return Ok(Feasibility::Infeasible {
                    scope: InfeasibilityScope::Device,
                    reason: format!(
                        "rank {} needs {} > {} budget",
                        rank.rank,
                        format_gib(mins.total()),
                        format_gib(budget_cap),
                    ),
                });
            }
        };
        let post_fixed_needed = mins
            .min_pools
            .saturating_add(mins.min_cache)
            .saturating_add(mins.async_reserve);
        if post_fixed_needed > avail_after_fixed {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason: format!(
                    "rank {} needs {} > {} available",
                    rank.rank,
                    format_gib(mins.fixed.saturating_add(post_fixed_needed)),
                    format_gib(mins.fixed.saturating_add(avail_after_fixed)),
                ),
            });
        }
        if let Some(reason) = check_device_pool_minimums(
            rank,
            avail_after_fixed.saturating_sub(mins.async_reserve),
            mins.min_cache,
            dev.memory.total,
            options.pool_vram_limit,
        ) {
            return Ok(Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                reason,
            });
        }
    }
    Ok(Feasibility::Feasible)
}

fn select_from_matching<'a>(
    mut matching: Vec<&'a DeploymentCapabilities>,
    target_arch: Option<[i32; 2]>,
    options: &LoadOptions,
    target_label: &str,
    mut check: impl FnMut(&DeploymentCapabilities) -> Result<Option<String>>,
) -> Result<SelectedDeployment> {
    if let Some(arch) = target_arch {
        let arch_matching: Vec<&DeploymentCapabilities> = matching
            .iter()
            .copied()
            .filter(|c| c.architecture == arch)
            .collect();
        if !arch_matching.is_empty() {
            matching = arch_matching;
        }
    }

    // Check that we are not silently ambiguous across distinct tensor-parallel sizes when the
    // caller did not specify one and provided no device count to resolve it.
    let distinct_tps: std::collections::BTreeSet<u32> =
        matching.iter().map(|c| c.tensor_parallel).collect();
    if distinct_tps.len() > 1 {
        let available: Vec<u32> = distinct_tps.into_iter().collect();
        return Err(invalid(format!(
            "core holds deployments for multiple tensor-parallel sizes {available:?}; select one with --tensor-parallel or --gpus"
        )));
    }

    // Preserve single-deployment error semantics: when only one deployment matches topology,
    // return it directly so downstream loader diagnostics remain unchanged, except when the
    // caller explicitly disables speculation on an MTP-only core (where `--include-no-mtp` is
    // more actionable than the downstream init-graph error).
    if matching.len() == 1 {
        let only = matching[0];
        if options.mtp_draft_tokens == Some(0) && !only.has_decode_graph {
            return Err(invalid(format!(
                "{}: does not include non-speculative decode graphs (re-export with --include-no-mtp)",
                only.deployment_id
            )));
        }
        return Ok(SelectedDeployment {
            index: only.index,
            deployment_id: only.deployment_id.clone(),
            summary: format!("{} ({})", only.deployment_id, only.mode_label()),
        });
    }

    // Stage 2: Requested runtime capability filters.
    let mut cap_rejections: Vec<String> = Vec::new();
    let mut capable: Vec<&DeploymentCapabilities> = Vec::new();
    for &cand in &matching {
        match cand.check_requested_capabilities(options) {
            Ok(()) => capable.push(cand),
            Err(reason) => cap_rejections.push(reason),
        }
    }
    if capable.is_empty() {
        return Err(invalid(format!(
            "no deployment satisfies the requested serving capabilities ({})",
            cap_rejections.join("; ")
        )));
    }

    // Stage 3: Pre-context memory feasibility check.
    let mut feasible: Vec<&DeploymentCapabilities> = Vec::new();
    let mut mem_rejections: Vec<String> = Vec::new();
    for &cand in &capable {
        match check(cand)? {
            None => feasible.push(cand),
            Some(reason) => mem_rejections.push(format!("{}: {reason}", cand.deployment_id)),
        }
    }
    if feasible.is_empty() {
        let mut all_reasons = cap_rejections;
        all_reasons.extend(mem_rejections);
        return Err(invalid(format!(
            "no deployment fits the {target_label} and serving limits ({})",
            all_reasons.join("; ")
        )));
    }

    // Stage 4: Pure structural ranking (resident -> non-disk pooled -> pooled async offload).
    feasible.sort_by(|a, b| a.structural_rank().cmp(&b.structural_rank()));
    let chosen = feasible[0];
    let mut summary = format!("{} ({})", chosen.deployment_id, chosen.mode_label());
    if !mem_rejections.is_empty() {
        summary.push_str(&format!("; skipped {}", mem_rejections.join(", ")));
    } else if !cap_rejections.is_empty() {
        summary.push_str(&format!("; filtered {}", cap_rejections.join(", ")));
    }
    Ok(SelectedDeployment {
        index: chosen.index,
        deployment_id: chosen.deployment_id.clone(),
        summary,
    })
}

/// Select one deployment from `candidates` using only structural capabilities, topology,
/// target device capabilities, and serving options.
pub fn select_deployment(
    candidates: &[DeploymentCapabilities],
    requested_tp: Option<u32>,
    requested_rank: Option<u32>,
    selection: &CapabilitySelection,
) -> Result<SelectedDeployment> {
    if candidates.is_empty() {
        return Err(invalid("core holds no prepared deployment"));
    }

    let effective_tp = requested_tp.or_else(|| {
        if !selection.devices.is_empty() && requested_rank.is_none() {
            let distinct_tps: std::collections::BTreeSet<u32> =
                candidates.iter().map(|c| c.tensor_parallel).collect();
            if distinct_tps.len() == 1 {
                distinct_tps.into_iter().next()
            } else {
                Some(selection.devices.len() as u32)
            }
        } else {
            None
        }
    });

    let matching: Vec<&DeploymentCapabilities> = candidates
        .iter()
        .filter(|c| effective_tp.is_none_or(|tp| c.tensor_parallel == tp))
        .filter(|c| {
            requested_rank.is_none_or(|rank| c.ranks.iter().any(|r| r.rank == rank))
        })
        .collect();

    if matching.is_empty() {
        let available: Vec<u32> = candidates.iter().map(|c| c.tensor_parallel).collect();
        return Err(invalid(match effective_tp {
            Some(tp) => format!(
                "core has no tensor-parallel size {tp} deployment (available: {available:?})"
            ),
            None => format!("core has no matching deployment (available TP sizes: {available:?})"),
        }));
    }

    let host_ram = selection
        .host_ram
        .unwrap_or_else(|| super::memory::host_ram_bytes().unwrap_or_default());
    select_from_matching(
        matching,
        selection.devices.first().map(|d| d.architecture),
        &selection.options,
        "target GPU memory",
        |cand| {
            match check_deployment_feasibility(
                cand,
                &selection.devices,
                host_ram,
                requested_rank,
                &selection.options,
            )? {
                Feasibility::Feasible => Ok(None),
                Feasibility::Infeasible { reason, .. } => Ok(Some(reason)),
            }
        },
    )
}

/// Select one multi-host deployment across a cluster of per-rank hosts.
///
/// Each entry in `ranks` corresponds to one host running rank `r` (`0..world`) with its own GPU
/// and host RAM. A candidate deployment is feasible only when every rank that reported device
/// capabilities fits on its own host without sharing host RAM or unified DRAM across hosts.
pub fn select_cluster_deployment(
    candidates: &[DeploymentCapabilities],
    requested_tp: Option<u32>,
    ranks: &[RankCapability],
    options: &LoadOptions,
) -> Result<SelectedDeployment> {
    if candidates.is_empty() {
        return Err(invalid("core holds no prepared deployment"));
    }
    let world = u32::try_from(ranks.len())
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| invalid("cluster deployment selection requires at least one rank"))?;

    let matching: Vec<&DeploymentCapabilities> = candidates
        .iter()
        .filter(|c| c.cluster_world == Some(world))
        .filter(|c| requested_tp.is_none_or(|tp| c.tensor_parallel == tp))
        .filter(|c| (0..world).all(|rank| c.ranks.iter().any(|r| r.rank == rank)))
        .collect();

    if matching.is_empty() {
        let available: Vec<u32> = candidates.iter().map(|c| c.tensor_parallel).collect();
        return Err(invalid(format!(
            "core has no {world}-rank multi-host deployment (available TP sizes: {available:?})"
        )));
    }

    select_from_matching(
        matching,
        ranks.iter().find_map(|r| r.device.map(|d| d.architecture)),
        options,
        "cluster GPU memory",
        |cand| {
            for (rank_idx, rank_cap) in ranks.iter().enumerate() {
                let Some(dev) = rank_cap.device else {
                    continue;
                };
                let host_ram = rank_cap.host_ram.unwrap_or_default();
                if let Feasibility::Infeasible { reason, .. } = check_deployment_feasibility(
                    cand,
                    std::slice::from_ref(&dev),
                    host_ram,
                    Some(rank_idx as u32),
                    options,
                )? {
                    return Ok(Some(reason));
                }
            }
            Ok(None)
        },
    )
}

/// Default `MemoryLimit::Reserve` helper exposed for tests and diagnostic formatting.
#[allow(dead_code)]
pub(crate) fn _memory_limit_marker(_: MemoryLimit) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_core::PoolMemoryLimit;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    fn qwen38_resident(index: usize) -> DeploymentCapabilities {
        DeploymentCapabilities {
            index,
            deployment_id: "gb202-tp1-fixed".into(),
            hardware_identity: "gb202".into(),
            architecture: [12, 0],
            tensor_parallel: 1,
            cluster_world: None,
            has_device_pool: false,
            has_async_transfers: false,
            has_external_extents: false,
            has_mapped_host_weights: false,
            max_active: 16,
            speculative_widths: vec![1, 6],
            max_draft_tokens: 5,
            has_decode_graph: true,
            spec_state_rows_per_request: 1,
            plain_state_rows_per_request: 1,
            max_sequence_tokens: 262_144,
            page_tokens: 64,
            reserve_bytes: 2 * GIB,
            ranks: vec![RankMemoryProfile {
                rank: 0,
                fixed_device_bytes: 69 * GIB,
                fixed_mapped_host_bytes: 64 * MIB,
                device_pools: vec![],
                kv_page_unit_bytes: 64 * 1024,
                kv_page_alignment: 2 * MIB,
                kv_page_maximum: 65536,
                state_row_unit_bytes: 4 * MIB,
                state_row_alignment: 2 * MIB,
                state_row_maximum: 256,
                async_channels: vec![],
                has_external_extents: false,
            }],
        }
    }

    fn qwen38_pooled(index: usize) -> DeploymentCapabilities {
        DeploymentCapabilities {
            index,
            deployment_id: "gb202-tp1-pooled".into(),
            hardware_identity: "gb202".into(),
            architecture: [12, 0],
            tensor_parallel: 1,
            cluster_world: None,
            has_device_pool: true,
            has_async_transfers: true,
            has_external_extents: true,
            has_mapped_host_weights: false,
            max_active: 16,
            speculative_widths: vec![1, 6],
            max_draft_tokens: 5,
            has_decode_graph: true,
            spec_state_rows_per_request: 1,
            plain_state_rows_per_request: 1,
            max_sequence_tokens: 262_144,
            page_tokens: 64,
            reserve_bytes: 2 * GIB,
            ranks: vec![RankMemoryProfile {
                rank: 0,
                fixed_device_bytes: 6 * GIB,
                fixed_mapped_host_bytes: 64 * MIB,
                device_pools: vec![DevicePoolBounds {
                    min_bytes: 338 * MIB,
                    max_bytes: 64 * GIB,
                    alignment: 2 * MIB,
                }],
                kv_page_unit_bytes: 64 * 1024,
                kv_page_alignment: 2 * MIB,
                kv_page_maximum: 65536,
                state_row_unit_bytes: 4 * MIB,
                state_row_alignment: 2 * MIB,
                state_row_maximum: 256,
                async_channels: vec![(4096, 64 * GIB)],
                has_external_extents: true,
            }],
        }
    }

    fn discrete_gpu(free_gib: u64, total_gib: u64) -> DeviceCapability {
        DeviceCapability {
            architecture: [12, 0],
            integrated: false,
            memory: MemorySnapshot {
                free: free_gib * GIB,
                total: total_gib * GIB,
            },
            multi_processor_count: Some(188),
        }
    }

    fn ram(free: u64, total: u64) -> MemorySnapshot {
        MemorySnapshot { free, total }
    }

    #[test]
    fn zero_flag_automatic_selects_resident_on_96g_and_pooled_on_32g() {
        // Put pooled first in catalog to verify selection never depends on catalog order.
        let candidates = vec![qwen38_pooled(0), qwen38_resident(1)];

        // 96 GiB GPU with zero flags -> automatically chooses fixed residency.
        let sel_96 = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_96.deployment_id, "gb202-tp1-fixed");

        // 32 GiB GPU with zero flags -> resident cannot fit, automatically chooses pooled/async.
        let sel_32 = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_32.deployment_id, "gb202-tp1-pooled");
        assert!(sel_32.summary.contains("skipped gb202-tp1-fixed"));

        // 32 GiB GPU with minimal host RAM (disk offload last resort) still selects pooled/async.
        let sel_32_low_ram = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(512 * MIB, 16 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_32_low_ram.deployment_id, "gb202-tp1-pooled");
    }

    #[test]
    fn explicit_memory_and_pool_limits_route_by_capability_and_enforce_minimum() {
        let candidates = vec![qwen38_resident(0), qwen38_pooled(1)];

        // --memory-limit 32G on 96 GiB GPU -> resident exceeds 32 GiB -> selects pooled/async.
        let sel_mem = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(32 * GIB)),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel_mem.deployment_id, "gb202-tp1-pooled");

        // --pool-vram 22G on 96 GiB GPU -> requires DEVICE_POOL -> selects pooled/async.
        let sel_vram_pool = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(22 * GIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel_vram_pool.deployment_id, "gb202-tp1-pooled");

        // --pool-ram 32G on 96 GiB GPU -> requires AsyncTransfer -> selects pooled/async.
        let sel_ram_pool = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    pool_ram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(32 * GIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel_ram_pool.deployment_id, "gb202-tp1-pooled");

        // --pool-vram 100M below Sizing.minimum (338 MiB) -> rejects clearly.
        let err = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("device pool requires"), "{err}");

        // --memory-limit 4G cannot fit even the pooled deployment's 6 GiB fixed weights -> rejects.
        let err_tiny = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(4 * GIB)),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_tiny.contains("gb202-tp1-fixed") && err_tiny.contains("gb202-tp1-pooled"), "{err_tiny}");
    }

    #[test]
    fn multi_rank_tp_intersects_feasibility_across_all_ranks() {
        let mut res_tp2 = qwen38_resident(0);
        res_tp2.deployment_id = "gb202-tp2-fixed".into();
        res_tp2.tensor_parallel = 2;
        let mut r1 = res_tp2.ranks[0].clone();
        r1.rank = 1;
        res_tp2.ranks[0].fixed_device_bytes = 36 * GIB;
        r1.fixed_device_bytes = 36 * GIB;
        res_tp2.ranks.push(r1);

        let mut pool_tp2 = qwen38_pooled(1);
        pool_tp2.deployment_id = "gb202-tp2-pooled".into();
        pool_tp2.tensor_parallel = 2;
        let mut p1 = pool_tp2.ranks[0].clone();
        p1.rank = 1;
        pool_tp2.ranks[0].fixed_device_bytes = 4 * GIB;
        p1.fixed_device_bytes = 4 * GIB;
        pool_tp2.ranks.push(p1);

        // GPU 0 has 96 GiB free, GPU 1 has only 24 GiB free -> TP2 fixed fails on rank 1,
        // so both ranks select TP2 pooled.
        let chosen = select_deployment(
            &[res_tp2, pool_tp2],
            Some(2),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96), discrete_gpu(24, 32)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(chosen.deployment_id, "gb202-tp2-pooled");
    }

    #[test]
    fn integrated_gpu_aggregates_unified_dram_across_local_ranks() {
        let mut res = qwen38_resident(0);
        res.architecture = [12, 1];
        res.ranks[0].fixed_device_bytes = 110 * GIB;

        let mut pooled = qwen38_pooled(1);
        pooled.architecture = [12, 1];
        pooled.ranks[0].fixed_device_bytes = 12 * GIB;

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        // 110 GiB fixed + reserve + min KV > 112 GiB free unified DRAM -> falls back to pooled.
        let chosen = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(chosen.deployment_id, "gb202-tp1-pooled");

        // Smaller 69 GiB fixed model fits in 128 GiB unified DRAM -> selects resident.
        res.ranks[0].fixed_device_bytes = 69 * GIB;
        let chosen_res = select_deployment(
            &[res, pooled],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(chosen_res.deployment_id, "gb202-tp1-fixed");
    }

    #[test]
    fn state_row_estimate_uses_contract_rows_and_validates_decode_and_draft_depth() {
        let mut res = qwen38_resident(0);
        res.max_active = 32;
        res.ranks[0].fixed_device_bytes = 75 * GIB;
        res.ranks[0].state_row_unit_bytes = 122_014_720;
        res.has_decode_graph = false;

        let mut pooled = qwen38_pooled(1);
        pooled.max_active = 32;
        pooled.has_decode_graph = false;

        // With state_rows_per_request = 1 (33 rows ~= 3.75 GiB, not 225 rows ~= 25.6 GiB),
        // 75 GiB fixed + 3.75 GiB state + min KV fits on 96 GiB GPU -> selects resident.
        let sel = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    mtp_draft_tokens: Some(5),
                    ..LoadOptions::default()
                },
            },
        )
        .unwrap();
        assert_eq!(sel.deployment_id, "gb202-tp1-fixed");

        // Requesting --mtp-draft-tokens 0 on MTP-only deployments rejects cleanly.
        let err = select_deployment(
            &[res.clone(), pooled],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    mtp_draft_tokens: Some(0),
                    ..LoadOptions::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("non-speculative decode graphs"), "{err}");

        // Single-deployment MTP-only core also emits the --include-no-mtp hint.
        let single_err = select_deployment(
            &[res],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions {
                    mtp_draft_tokens: Some(0),
                    ..LoadOptions::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(single_err.contains("--include-no-mtp"), "{single_err}");
    }

    #[test]
    fn mapped_host_weight_deployment_ranks_after_pure_vram_and_checks_host_ram() {
        let pure_vram = qwen38_resident(0);
        let mut mapped_host = qwen38_resident(1);
        mapped_host.deployment_id = "gb202-tp1-mapped-host".into();
        mapped_host.has_mapped_host_weights = true;
        mapped_host.ranks[0].fixed_device_bytes = 20 * GIB;
        mapped_host.ranks[0].fixed_mapped_host_bytes = 250 * GIB;
        let pooled = qwen38_pooled(2);

        assert_eq!(pure_vram.mode_label(), "resident");
        assert_eq!(mapped_host.mode_label(), "resident + mapped host");
        assert_eq!(pooled.mode_label(), "pooled + async offload");

        // On 96 GiB VRAM + 512 GiB RAM, all three fit -> pure VRAM wins.
        let candidates = vec![pooled.clone(), mapped_host.clone(), pure_vram.clone()];
        let sel_vram = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(450 * GIB, 512 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_vram.deployment_id, "gb202-tp1-fixed");

        // On 32 GiB VRAM + 512 GiB RAM, pure VRAM fails -> mapped-host resident beats pooled.
        let sel_mapped = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(450 * GIB, 512 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_mapped.deployment_id, "gb202-tp1-mapped-host");

        // On 32 GiB VRAM + 128 GiB RAM, 250 GiB mapped host cannot fit -> falls back to pooled.
        let sel_pooled = select_deployment(
            &candidates,
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(31, 32)],
                host_ram: Some(ram(110 * GIB, 128 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(sel_pooled.deployment_id, "gb202-tp1-pooled");
        assert!(
            sel_pooled.summary.contains("fixed mapped host memory"),
            "{}",
            sel_pooled.summary
        );
    }

    #[test]
    fn from_bodies_detects_mapped_host_weights_only_for_weight_initializers() {
        let base_deployment = pwire::DeploymentBody {
            deployment_id: "dep-0".into(),
            architecture: vec![12, 0],
            tensor_parallel: 1,
            ..Default::default()
        };
        let weight_use = |role: pwire::PayloadRole| pwire::PayloadUse {
            slice: Some(pwire::PayloadSlice {
                payload_id: vec![1; 32],
                offset: 0,
                nbytes: 4096,
            }),
            role: role as i32,
        };
        let mapped_alloc = pwire::Allocation {
            name: "host_buf".into(),
            nbytes: 4096,
            alignment: 4096,
            address: Some(0x1000_0000),
            memory: rwire::Memory::MappedHost as i32,
            sizing: None,
            relocations: vec![],
        };

        // Uninitialized MappedHost mailbox does not set `has_mapped_host_weights`.
        let mailbox_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![mapped_alloc.clone()],
            ..Default::default()
        };
        let mailbox_cap =
            DeploymentCapabilities::from_bodies(0, "gb202", &base_deployment, &[mailbox_rank])
                .unwrap();
        assert!(!mailbox_cap.has_mapped_host_weights);

        // InitialState in MappedHost does not set `has_mapped_host_weights`.
        let state_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![mapped_alloc.clone()],
            initializers: vec![pwire::Initializer {
                allocation: "host_buf".into(),
                destination_offset: 0,
                source: Some(weight_use(pwire::PayloadRole::InitialState)),
            }],
            ..Default::default()
        };
        let state_cap =
            DeploymentCapabilities::from_bodies(0, "gb202", &base_deployment, &[state_rank])
                .unwrap();
        assert!(!state_cap.has_mapped_host_weights);

        // StridedInitializer with Weights targeting MappedHost sets `has_mapped_host_weights`.
        let strided_rank = pwire::RankBody {
            rank: 0,
            allocations: vec![mapped_alloc],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(weight_use(pwire::PayloadRole::Weights)),
                record_stride: 4096,
                record_count: 1,
                fields: vec![pwire::StridedField {
                    allocation: "host_buf".into(),
                    destination_offset: 0,
                    destination_stride: 4096,
                    source_offset: 0,
                    nbytes: 4096,
                    inner_count: 0,
                    inner_source_stride: 0,
                    inner_destination_stride: 0,
                }],
            }],
            ..Default::default()
        };
        let strided_cap =
            DeploymentCapabilities::from_bodies(0, "gb202", &base_deployment, &[strided_rank])
                .unwrap();
        assert!(strided_cap.has_mapped_host_weights);
    }

    #[test]
    fn serving_headroom_matches_memory_headroom_without_artificial_gib_floor() {
        let mut cap = qwen38_resident(0);
        cap.reserve_bytes = 0;
        assert_eq!(cap.serving_headroom_bytes(), HEADROOM_BYTES);

        cap.reserve_bytes = 512 * MIB;
        assert_eq!(cap.serving_headroom_bytes(), 512 * MIB + HEADROOM_BYTES);

        cap.reserve_bytes = 2 * GIB;
        assert_eq!(cap.serving_headroom_bytes(), 2 * GIB + HEADROOM_BYTES);
    }

    #[test]
    fn integrated_gpu_enforces_pool_vram_minimum_and_budgets_before_async_reserve() {
        let mut res = qwen38_resident(0);
        res.deployment_id = "gb10-tp1-fixed".into();
        res.hardware_identity = "gb10".into();
        res.architecture = [12, 1];
        res.ranks[0].fixed_device_bytes = 69 * GIB;

        let mut pooled = qwen38_pooled(1);
        pooled.deployment_id = "gb10-tp1-pooled".into();
        pooled.hardware_identity = "gb10".into();
        pooled.architecture = [12, 1];
        pooled.ranks[0].fixed_device_bytes = 12 * GIB;

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };

        // `--pool-vram 100M` below Sizing.minimum (338 MiB) must reject on integrated GPUs too.
        let err_bytes = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_bytes.contains("device pool requires"), "{err_bytes}");

        // `--pool-vram 0.001` (128 MiB of 128 GiB) below Sizing.minimum must also reject.
        let err_frac = select_deployment(
            &[res.clone(), pooled.clone()],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions {
                    pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Fraction(0.001))),
                    ..Default::default()
                },
            },
        )
        .unwrap_err()
        .to_string();
        assert!(err_frac.contains("device pool requires"), "{err_frac}");

        // `--memory-limit 40G --pool-ram 64G` on 128 GiB Spark: `limited_budget` must run before
        // `async_transfer_device_reserve_from_specs` so the host pool clamps within the 40 GiB
        // budget (matching `memory.rs`) instead of sizing against unbudgeted 112 GiB free RAM and
        // falsely rejecting the pooled deployment.
        let chosen = select_deployment(
            &[res, pooled],
            Some(1),
            None,
            &CapabilitySelection {
                devices: vec![spark_128g],
                host_ram: Some(ram(112 * GIB, 128 * GIB)),
                options: LoadOptions {
                    memory_limit: Some(MemoryLimit::Bytes(40 * GIB)),
                    pool_ram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(64 * GIB))),
                    ..Default::default()
                },
            },
        )
        .unwrap();
        assert_eq!(chosen.deployment_id, "gb10-tp1-pooled");
    }

    #[test]
    fn multi_host_rank_zero_local_check_and_cluster_negotiation_respect_per_host_budgets() {
        let make_tp2_cluster = |id: &str,
                                arch: [i32; 2],
                                fixed_gib: u64,
                                mapped_gib: u64,
                                pooled: bool| {
            let mut dep = if pooled {
                qwen38_pooled(1)
            } else {
                qwen38_resident(0)
            };
            dep.deployment_id = id.into();
            dep.architecture = arch;
            dep.tensor_parallel = 2;
            dep.cluster_world = Some(2);
            dep.has_mapped_host_weights = mapped_gib > 0;
            dep.ranks[0].fixed_device_bytes = fixed_gib * GIB;
            dep.ranks[0].fixed_mapped_host_bytes = mapped_gib * GIB;
            let mut r1 = dep.ranks[0].clone();
            r1.rank = 1;
            dep.ranks.push(r1);
            dep
        };

        // Local rank-0 check on a 1-GPU host with a multi-host TP2 core must evaluate rank 0 on
        // the single local GPU rather than demanding 2 local devices on one host.
        let res_disc = make_tp2_cluster("gb202-tp2-fixed", [12, 0], 45, 0, false);
        let mapped_disc = make_tp2_cluster("gb202-tp2-mapped", [12, 0], 20, 120, false);
        let pool_disc = make_tp2_cluster("gb202-tp2-pooled", [12, 0], 6, 0, true);
        let local_r0 = select_deployment(
            &[res_disc.clone(), pool_disc.clone()],
            Some(2),
            None,
            &CapabilitySelection {
                devices: vec![discrete_gpu(94, 96)],
                host_ram: Some(ram(200 * GIB, 256 * GIB)),
                options: LoadOptions::default(),
            },
        )
        .unwrap();
        assert_eq!(local_r0.deployment_id, "gb202-tp2-fixed");

        // Cluster-wide negotiation: rank 0 has 96 GiB, rank 1 has 32 GiB -> picks pooled.
        let cluster_disc = select_cluster_deployment(
            &[res_disc.clone(), pool_disc.clone()],
            Some(2),
            &[
                RankCapability {
                    device: Some(discrete_gpu(94, 96)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
                RankCapability {
                    device: Some(discrete_gpu(31, 32)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(cluster_disc.deployment_id, "gb202-tp2-pooled");
        assert!(
            cluster_disc.summary.contains("rank 1"),
            "{}",
            cluster_disc.summary
        );

        // Per-host RAM independence: rank 0 has 512 GiB RAM, rank 1 has 64 GiB RAM ->
        // mapped-host resident needing 120 GiB per host fails on rank 1 -> picks pooled.
        let cluster_ram = select_cluster_deployment(
            &[mapped_disc, pool_disc.clone()],
            Some(2),
            &[
                RankCapability {
                    device: Some(discrete_gpu(31, 32)),
                    host_ram: Some(ram(450 * GIB, 512 * GIB)),
                },
                RankCapability {
                    device: Some(discrete_gpu(31, 32)),
                    host_ram: Some(ram(56 * GIB, 64 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(cluster_ram.deployment_id, "gb202-tp2-pooled");
        assert!(
            cluster_ram.summary.contains("rank 1")
                && cluster_ram.summary.contains("fixed mapped host memory"),
            "{}",
            cluster_ram.summary
        );

        // Two 128 GiB GB10 hosts each holding one rank of a 75 GiB/rank resident deployment:
        // each host has its own 128 GiB unified DRAM (must NOT sum to 150 GiB on one host).
        let res_spark = make_tp2_cluster("gb10-tp2-fixed", [12, 1], 75, 0, false);
        let pool_spark = make_tp2_cluster("gb10-tp2-pooled", [12, 1], 12, 0, true);
        let spark = |free_gib: u64| DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: free_gib * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        let spark_res = select_cluster_deployment(
            &[res_spark.clone(), pool_spark.clone()],
            Some(2),
            &[
                RankCapability {
                    device: Some(spark(112)),
                    host_ram: Some(ram(112 * GIB, 128 * GIB)),
                },
                RankCapability {
                    device: Some(spark(112)),
                    host_ram: Some(ram(112 * GIB, 128 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(spark_res.deployment_id, "gb10-tp2-fixed");

        // When rank 1 has only 60 GiB free unified DRAM, cluster falls back to pooled.
        let spark_pool = select_cluster_deployment(
            &[res_spark, pool_spark],
            Some(2),
            &[
                RankCapability {
                    device: Some(spark(112)),
                    host_ram: Some(ram(112 * GIB, 128 * GIB)),
                },
                RankCapability {
                    device: Some(spark(60)),
                    host_ram: Some(ram(60 * GIB, 128 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap();
        assert_eq!(spark_pool.deployment_id, "gb10-tp2-pooled");
        assert!(spark_pool.summary.contains("rank 1"), "{}", spark_pool.summary);

        // When rank 1 cannot fit even the pooled deployment, reject with a rank-1 diagnostic.
        let err = select_cluster_deployment(
            &[res_disc, pool_disc],
            Some(2),
            &[
                RankCapability {
                    device: Some(discrete_gpu(94, 96)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
                RankCapability {
                    device: Some(discrete_gpu(4, 32)),
                    host_ram: Some(ram(200 * GIB, 256 * GIB)),
                },
            ],
            &LoadOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("gb202-tp2-fixed")
                && err.contains("gb202-tp2-pooled")
                && err.contains("rank 1"),
            "{err}"
        );
    }

    #[test]
    fn feasibility_classifies_host_vs_device_scope_and_cluster_rejects_ambiguous_tp() {
        let mut mapped = qwen38_resident(0);
        mapped.has_mapped_host_weights = true;
        mapped.ranks[0].fixed_device_bytes = 20 * GIB;
        mapped.ranks[0].fixed_mapped_host_bytes = 250 * GIB;
        assert!(matches!(
            mapped
                .check_feasibility(
                    &[discrete_gpu(31, 32)],
                    ram(110 * GIB, 128 * GIB),
                    None,
                    &LoadOptions::default(),
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));

        let pooled = qwen38_pooled(1);
        assert!(matches!(
            pooled
                .check_feasibility(
                    &[discrete_gpu(31, 32)],
                    ram(200 * GIB, 256 * GIB),
                    None,
                    &LoadOptions {
                        pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                        ..Default::default()
                    },
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Device,
                ..
            }
        ));

        let spark_128g = DeviceCapability {
            architecture: [12, 1],
            integrated: true,
            memory: MemorySnapshot {
                free: 112 * GIB,
                total: 128 * GIB,
            },
            multi_processor_count: Some(48),
        };
        let mut spark_pooled = qwen38_pooled(2);
        spark_pooled.architecture = [12, 1];
        assert!(matches!(
            spark_pooled
                .check_feasibility(
                    &[spark_128g],
                    ram(112 * GIB, 128 * GIB),
                    None,
                    &LoadOptions {
                        pool_vram_limit: Some(PoolMemoryLimit(MemoryLimit::Bytes(100 * MIB))),
                        ..Default::default()
                    },
                )
                .unwrap(),
            Feasibility::Infeasible {
                scope: InfeasibilityScope::Host,
                ..
            }
        ));

        let mut tp2_a = qwen38_resident(0);
        tp2_a.deployment_id = "gb202-tp2".into();
        tp2_a.tensor_parallel = 2;
        tp2_a.cluster_world = Some(2);
        let mut r1 = tp2_a.ranks[0].clone();
        r1.rank = 1;
        tp2_a.ranks.push(r1);
        let mut tp4_b = tp2_a.clone();
        tp4_b.index = 1;
        tp4_b.deployment_id = "gb202-tp4".into();
        tp4_b.tensor_parallel = 4;
        let err = select_cluster_deployment(
            &[tp2_a, tp4_b],
            None,
            &[RankCapability::default(), RankCapability::default()],
            &LoadOptions::default(),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("multiple tensor-parallel sizes"), "{err}");
    }
}
