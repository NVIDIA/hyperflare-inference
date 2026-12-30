/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Pure, hardware-independent serving policy engine for zero-argument `flare run <CORE>`.
//!
//! Every decision in this module operates strictly on plain value types (probed hardware
//! snapshots, deployment summaries, fabric adjacency, and operator overrides) with zero CUDA,
//! NVML, filesystem, or network side effects. Runtime loaders (`helios`), the desktop library
//! (`flare`), and the CLI (`flare-cli`) share this module for GPU subset/NVLink placement and
//! fail-closed busy-GPU checks, Hub hardware/TP planning, KV sizing and host-RAM waterfalls,
//! embedding tiering, sleep/wake semantics, RoCE shape inference, and Orbit targeting, while
//! `deployment_select.rs` owns multi-deployment manifest capability and memory-feasibility
//! selection.

use crate::{
    engram::Storage,
    execution::{
        roce_fabric::Shape,
        roce_proxy::{RoceSeqAbi, abi::ROCE_MAX_RAILS},
    },
    runtime_core::{
        DeviceCapability, KvCacheExtend, KvCacheLimit, MemoryLimit, NumericMemoryLimit,
        memory::{DEFAULT_KV_TARGET, MemorySnapshot, limited_budget},
    },
};
use std::time::Duration;

/// Default per-request KV token floor used by automatic concurrency fitting.
pub const AUTO_KV_FLOOR_TOKENS_PER_SLOT: u64 = 8_192;

/// Preferred minimum concurrency floor retained before automatic fitting cuts `max_sequence_tokens`.
pub const PREFERRED_MIN_CONCURRENCY: u64 = 2;

/// Automatic concurrency ceiling on dedicated unified-memory hosts when `--max-concurrency` is omitted.
pub const UNIFIED_DEDICATED_AUTO_CONCURRENCY_CAP: u64 = 8;

/// Automatic concurrency ceiling on shared unified-memory workstations when `--max-concurrency` and `--memory-limit` are omitted.
pub const UNIFIED_SHARED_AUTO_CONCURRENCY_CAP: u64 = 4;

/// Additional KV cache tokens budgeted per extra concurrent slot beyond the first on shared unified-memory workstations under `--kv-cache-limit auto`.
pub const UNIFIED_SHARED_EXTRA_SLOT_KV_TOKENS: u64 = 32_768;

/// Maximum automatic disk row-cache size for auxiliary embedding tables on discrete GPUs (4 GiB).
pub const DEFAULT_DISCRETE_EMBEDDING_CACHE_CAP: u64 = 4 << 30;

/// Maximum automatic disk row-cache size for auxiliary embedding tables on unified-memory GPUs (1 GiB).
pub const DEFAULT_UNIFIED_EMBEDDING_CACHE_CAP: u64 = 1 << 30;

/// Device memory architecture and host sharing class governing automatic memory,
/// concurrency, and KV-cache defaults.
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum DeviceMemoryClass {
    /// Dedicated accelerator VRAM with separate host system RAM.
    #[default]
    Discrete,
    /// Dedicated inference host with a unified CPU/GPU physical DRAM pool (for example DGX Spark or Jetson).
    UnifiedDedicated,
    /// Unified CPU/GPU physical DRAM shared with an active interactive desktop (for example Windows SM121 workstations).
    UnifiedShared,
}

impl DeviceMemoryClass {
    /// True when CPU and GPU share one physical DRAM pool.
    pub const fn is_unified(self) -> bool {
        !matches!(self, Self::Discrete)
    }

    /// Explicit conservatism rank (`Discrete < UnifiedDedicated < UnifiedShared`) used to
    /// select the most restrictive policy across heterogeneous ranks independently of enum
    /// declaration order.
    pub const fn conservatism_rank(self) -> u8 {
        match self {
            Self::Discrete => 0,
            Self::UnifiedDedicated => 1,
            Self::UnifiedShared => 2,
        }
    }

    /// Promote `UnifiedShared` concurrency and KV policy to `UnifiedDedicated` when an explicit
    /// `--memory-limit` (`greedy` or numeric) defines the serving memory envelope.
    pub const fn with_memory_limit(self, limit: Option<MemoryLimit>) -> Self {
        match (self, limit) {
            (Self::UnifiedShared, Some(_)) => Self::UnifiedDedicated,
            _ => self,
        }
    }
}

impl std::fmt::Display for DeviceMemoryClass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Discrete => "discrete",
            Self::UnifiedDedicated => "unified_dedicated",
            Self::UnifiedShared => "unified_shared",
        })
    }
}

/// Return the most conservative memory class across a set of ranks (`UnifiedShared` > `UnifiedDedicated` > `Discrete`).
pub fn most_conservative_memory_class(
    classes: impl IntoIterator<Item = DeviceMemoryClass>,
) -> DeviceMemoryClass {
    classes
        .into_iter()
        .max_by_key(|class| class.conservatism_rank())
        .unwrap_or(DeviceMemoryClass::Discrete)
}

/// One GPU visible to the process (already filtered by `CUDA_VISIBLE_DEVICES`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisibleGpu {
    /// Ordinal relative to `CUDA_VISIBLE_DEVICES` (or raw ordinal when unset).
    pub ordinal: i32,
    /// Compute capability as `[major, minor]`.
    pub architecture: [i32; 2],
    /// Flare hardware platform slug (for example `"gb202"`, `"gb10"`), or `None` if unsupported.
    pub platform: Option<&'static str>,
    /// Probed device memory architecture and host sharing class.
    pub memory_class: DeviceMemoryClass,
    pub total_bytes: u64,
    pub free_bytes: u64,
}

impl VisibleGpu {
    /// True on unified-memory SoCs where CPU and GPU share one physical DRAM pool.
    pub const fn is_unified(&self) -> bool {
        self.memory_class.is_unified()
    }
}

/// Host GPU inventory and pairwise NVLink peer-to-peer connectivity over indices into `gpus`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GpuTopology {
    pub gpus: Vec<VisibleGpu>,
    /// Undirected pairs `(i, j)` of indices into `gpus` that have bidirectional NVLink P2P.
    pub nvlink_pairs: Vec<(usize, usize)>,
}

impl GpuTopology {
    /// Returns true iff every distinct pair of indices in `subset` has bidirectional NVLink P2P.
    pub fn all_nvlink_p2p(&self, subset: &[usize]) -> bool {
        if subset.len() < 2 {
            return false;
        }
        for i in 0..subset.len() {
            for j in (i + 1)..subset.len() {
                let (a, b) = (subset[i], subset[j]);
                let linked = self
                    .nvlink_pairs
                    .iter()
                    .any(|&(u, v)| (u == a && v == b) || (u == b && v == a));
                if !linked {
                    return false;
                }
            }
        }
        true
    }
}

/// Summary of one prepared deployment for hardware placement and TP ranking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeploymentCandidate {
    pub id: String,
    pub tensor_parallel: u32,
    pub architecture: [i32; 2],
    /// True when the deployment keeps weights resident on the device.
    pub resident: bool,
    /// Automatic workstation ceiling selected with this deployment.
    pub shared_ceiling: SharedMemoryCeiling,
    /// Minimum per-GPU bytes needed to load fixed weights, mandatory pools, and minimum KV.
    pub min_per_gpu_bytes: u64,
}

/// Outcome of automatic GPU and deployment selection.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuDeploymentSelection {
    pub deployment_id: String,
    pub tensor_parallel: u32,
    pub gpus: Vec<i32>,
    pub used_nvlink_clique: bool,
}

/// Structured placement rejection distinguishing structural non-fit from occupied GPUs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PlacementError {
    /// No visible GPU matches any prepared deployment architecture.
    NoCompatibleGpu { available_arches: Vec<[i32; 2]> },
    /// Fewer compatible GPUs exist than the smallest deployment requires.
    InsufficientCompatibleGpus { required: u32, available: usize },
    /// A compatible GPU at a lower ordinal has sufficient total VRAM but is currently occupied.
    BusyCompatibleGpu {
        ordinal: i32,
        free_bytes: u64,
        required_bytes: u64,
    },
    /// No deployment fits within device total VRAM and/or `--memory-limit`.
    Infeasible { reason: String },
}

impl std::fmt::Display for PlacementError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoCompatibleGpu { available_arches } => write!(
                f,
                "no visible GPU matches any prepared deployment architecture (visible: {available_arches:?})"
            ),
            Self::InsufficientCompatibleGpus { required, available } => write!(
                f,
                "core requires at least {required} compatible GPU(s), but only {available} visible"
            ),
            Self::BusyCompatibleGpu {
                ordinal,
                free_bytes,
                required_bytes,
            } => write!(
                f,
                "compatible GPU {ordinal} is busy ({:.2} GiB free < {:.2} GiB required); free it or select GPUs explicitly with --gpus",
                *free_bytes as f64 / (1u64 << 30) as f64,
                *required_bytes as f64 / (1u64 << 30) as f64,
            ),
            Self::Infeasible { reason } => f.write_str(reason),
        }
    }
}

/// Automatic shared-workstation budget, applied to free memory before context creation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SharedMemoryCeiling {
    installed_ram_bytes: Option<u64>,
    /// Used only to skip retry steps that cannot raise the budget during selection.
    initial_free_bytes: u64,
    /// A successful retry fixes the fraction for placement and loading.
    pub(super) free_percent: Option<u8>,
}

impl SharedMemoryCeiling {
    const MAX_FREE_PERCENT: u8 = 80;

    /// Resolve automatic sizing from the target host, preserving any successful retry.
    pub fn for_devices(self, devices: &[DeviceCapability]) -> Self {
        if self.free_percent.is_some() {
            return self;
        }
        let installed_ram_bytes = devices
            .iter()
            .filter(|d| d.memory_class == DeviceMemoryClass::UnifiedShared)
            .filter_map(|d| d.installed_ram_bytes)
            .filter(|&bytes| bytes > 0)
            .min();
        let initial_free_bytes = ServingMemoryBudget::unified_snapshot(
            devices.iter().map(|d| (d.memory_class, d.memory)),
        )
        .map_or(0, |(_, memory)| memory.free.min(memory.total));
        Self { installed_ram_bytes, initial_free_bytes, ..self }
    }

    pub(super) fn trials(self) -> impl Iterator<Item = Self> {
        let free = self.initial_free_bytes;
        let initial = self.occupied(free);
        (55..=Self::MAX_FREE_PERCENT)
            .step_by(5)
            .map(move |percent| Self {
                free_percent: Some(percent),
                ..self
            })
            .filter(move |trial| trial.occupied(free) > initial)
    }

    fn occupied(self, free: u64) -> u64 {
        let fraction = |percent: u8| (u128::from(free) * u128::from(percent) / 100) as u64;
        let target = self.installed_ram_bytes.unwrap_or(free) / 2;
        // A retry may only raise the default, even if free memory changes before loading.
        let retry = self.free_percent.map_or(0, fraction);
        target.max(retry).min(fraction(Self::MAX_FREE_PERCENT))
    }
}

/// Resolved per-device serving memory budget combining explicit user limits with device-class
/// defaults. Only numeric overrides replace the core, driver, and unified host reserves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServingMemoryBudget {
    pub(super) numeric: Option<NumericMemoryLimit>,
    /// Maximum occupied bytes, shared across local ranks on integrated GPUs.
    pub occupied: Option<u64>,
}

impl ServingMemoryBudget {
    pub fn for_device(
        limit: Option<MemoryLimit>,
        memory_class: DeviceMemoryClass,
        total: u64,
    ) -> Self {
        Self::for_snapshot(
            limit,
            memory_class,
            MemorySnapshot { free: total, total },
            Default::default(),
        )
    }

    fn for_snapshot(
        limit: Option<MemoryLimit>,
        memory_class: DeviceMemoryClass,
        memory: MemorySnapshot,
        shared_ceiling: SharedMemoryCeiling,
    ) -> Self {
        let numeric = limit.and_then(MemoryLimit::numeric);
        let occupied = match (limit, numeric) {
            (None, _) if memory_class == DeviceMemoryClass::UnifiedShared => {
                Some(shared_ceiling.occupied(memory.free.min(memory.total)))
            }
            (_, Some(limit)) => limit.occupied_bytes(memory.total),
            _ => None,
        };
        Self { numeric, occupied }
    }

    /// Resolve the shared serving memory budget across all unified-memory ranks on one host,
    /// combining their most conservative unified memory class with the smallest observed
    /// `free` and `total` snapshots.
    pub fn for_unified_host(
        limit: Option<MemoryLimit>,
        shared_ceiling: SharedMemoryCeiling,
        devices: impl IntoIterator<Item = (DeviceMemoryClass, MemorySnapshot)>,
    ) -> Option<(DeviceMemoryClass, MemorySnapshot, Self)> {
        let (unified_class, memory) = Self::unified_snapshot(devices)?;
        let budget = Self::for_snapshot(limit, unified_class, memory, shared_ceiling);
        Some((unified_class, memory, budget))
    }

    pub(super) fn unified_snapshot(
        devices: impl IntoIterator<Item = (DeviceMemoryClass, MemorySnapshot)>,
    ) -> Option<(DeviceMemoryClass, MemorySnapshot)> {
        let mut iter = devices.into_iter().filter(|(class, _)| class.is_unified());
        let (mut unified_class, mut memory) = iter.next()?;
        for (class, snap) in iter {
            unified_class = most_conservative_memory_class([unified_class, class]);
            memory.free = memory.free.min(snap.free);
            memory.total = memory.total.min(snap.total);
        }
        Some((unified_class, memory))
    }

    pub fn shared_unified_ceiling(self) -> bool {
        self.numeric.is_none() && self.occupied.is_some()
    }

    pub(super) fn ceiling_hint(self, required: u64) -> &'static str {
        if self.shared_unified_ceiling() && self.occupied.is_some_and(|cap| required > cap) {
            ". Use --memory-limit greedy to remove the shared unified-memory ceiling"
        } else {
            ""
        }
    }

    fn bound(self, bytes: u64) -> u64 {
        match self.numeric {
            Some(NumericMemoryLimit::Reserve(reserve)) => bytes.saturating_sub(reserve),
            _ => bytes.min(self.occupied.unwrap_or(bytes)),
        }
    }
}

impl VisibleGpu {
    fn serving_budget(
        &self,
        limit: Option<MemoryLimit>,
        shared_ceiling: SharedMemoryCeiling,
        free: u64,
    ) -> ServingMemoryBudget {
        ServingMemoryBudget::for_snapshot(
            limit,
            self.memory_class,
            MemorySnapshot { free, total: self.total_bytes },
            shared_ceiling,
        )
    }
}

/// Enumerate all `k`-combinations of `items` in ascending lexicographical order.
fn combinations(items: &[usize], k: usize) -> Vec<Vec<usize>> {
    fn recurse(
        items: &[usize],
        k: usize,
        start: usize,
        cur: &mut Vec<usize>,
        out: &mut Vec<Vec<usize>>,
    ) {
        if cur.len() == k {
            out.push(cur.clone());
            return;
        }
        let remaining_needed = k - cur.len();
        if items.len() - start < remaining_needed {
            return;
        }
        for i in start..=(items.len() - remaining_needed) {
            cur.push(items[i]);
            recurse(items, k, i + 1, cur, out);
            cur.pop();
        }
    }
    let mut out = Vec::new();
    let mut cur = Vec::with_capacity(k);
    recurse(items, k, 0, &mut cur, &mut out);
    out
}

/// Select the preferred `(deployment, gpu_ordinals)` according to Principle 9:
/// - Filter incompatible GPU architectures automatically within `CUDA_VISIBLE_DEVICES`.
/// - Evaluate resident deployments before offloaded deployments.
/// - Choose the largest feasible tensor-parallel size across compatible GPUs.
/// - Prefer full pairwise NVLink P2P cliques when `tp >= 2`.
/// - Fail closed (`BusyCompatibleGpu`) if a compatible GPU in the target lower-ordinal subset
///   has enough total capacity under `--memory-limit` but is currently occupied by another job.
pub fn select_deployment_and_gpus(
    topology: &GpuTopology,
    candidates: &[DeploymentCandidate],
    explicit_gpus: Option<&[i32]>,
    explicit_tp: Option<u32>,
    explicit_deployment: Option<&str>,
    memory_limit: Option<MemoryLimit>,
) -> Result<GpuDeploymentSelection, PlacementError> {
    if candidates.is_empty() {
        return Err(PlacementError::Infeasible {
            reason: "core holds no prepared deployment".into(),
        });
    }

    let mut pool: Vec<&DeploymentCandidate> = candidates
        .iter()
        .filter(|c| explicit_deployment.is_none_or(|id| c.id == id))
        .filter(|c| explicit_tp.is_none_or(|tp| c.tensor_parallel == tp))
        .collect();
    if pool.is_empty() {
        return Err(PlacementError::Infeasible {
            reason: "no prepared deployment matches the requested deployment/TP constraint".into(),
        });
    }

    let effective_gpu_free = |gpu: &VisibleGpu, cand: &DeploymentCandidate| {
        gpu.serving_budget(memory_limit, cand.shared_ceiling, gpu.free_bytes)
            .bound(gpu.free_bytes.min(gpu.total_bytes))
    };
    let ceiling_hint = |indices: &[usize], cand: &DeploymentCandidate| {
        let required = cand.min_per_gpu_bytes;
        indices.iter().find_map(|&index| {
            let gpu = &topology.gpus[index];
            // Explicit placement checks live availability. Automatic placement
            // checks structural capacity before reporting a busy GPU separately.
            let available = if explicit_gpus.is_some() {
                gpu.free_bytes.min(gpu.total_bytes)
            } else {
                gpu.total_bytes
            };
            let policy = gpu.serving_budget(memory_limit, cand.shared_ceiling, available);
            let hint = policy.ceiling_hint(required);
            (required <= available && !hint.is_empty()).then_some(hint)
        }).unwrap_or("")
    };

    // If `--gpus` is explicit, restrict candidate TPs to that exact GPU count and evaluate those GPUs.
    if let Some(requested_ordinals) = explicit_gpus {
        if requested_ordinals.is_empty() {
            return Err(PlacementError::Infeasible {
                reason: "--gpus cannot be empty".into(),
            });
        }
        let mut selected_indices = Vec::with_capacity(requested_ordinals.len());
        for &ord in requested_ordinals {
            let Some(pos) = topology.gpus.iter().position(|g| g.ordinal == ord) else {
                return Err(PlacementError::Infeasible {
                    reason: format!("GPU {ord} is not visible"),
                });
            };
            selected_indices.push(pos);
        }
        let tp = requested_ordinals.len() as u32;
        pool.retain(|c| c.tensor_parallel == tp);
        if pool.is_empty() {
            return Err(PlacementError::Infeasible {
                reason: format!("core has no tensor-parallel size {tp} deployment"),
            });
        }
        // Resident before offloaded.
        pool.sort_by_key(|c| !c.resident);
        let mut last_reason = String::new();
        for cand in pool {
            let arch_ok = selected_indices
                .iter()
                .all(|&idx| topology.gpus[idx].architecture == cand.architecture);
            if !arch_ok {
                last_reason = format!(
                    "deployment {} targets SM{}.{}",
                    cand.id, cand.architecture[0], cand.architecture[1]
                );
                continue;
            }
            let fits_free = selected_indices
                .iter()
                .all(|&idx| effective_gpu_free(&topology.gpus[idx], cand) >= cand.min_per_gpu_bytes);
            if fits_free {
                return Ok(GpuDeploymentSelection {
                    deployment_id: cand.id.clone(),
                    tensor_parallel: cand.tensor_parallel,
                    gpus: requested_ordinals.to_vec(),
                    used_nvlink_clique: topology.all_nvlink_p2p(&selected_indices),
                });
            }
            last_reason = format!(
                "deployment {} needs {:.2} GiB per GPU{}",
                cand.id,
                cand.min_per_gpu_bytes as f64 / (1u64 << 30) as f64,
                ceiling_hint(&selected_indices, cand),
            );
        }
        return Err(PlacementError::Infeasible {
            reason: last_reason,
        });
    }

    // Automatic placement: filter to GPUs matching at least one candidate architecture.
    let any_arch_match = topology
        .gpus
        .iter()
        .any(|g| pool.iter().any(|c| c.architecture == g.architecture));
    if !any_arch_match {
        let mut arches: Vec<[i32; 2]> = topology.gpus.iter().map(|g| g.architecture).collect();
        arches.sort();
        arches.dedup();
        return Err(PlacementError::NoCompatibleGpu {
            available_arches: arches,
        });
    }

    // Order candidates: resident first, then largest TP first, preserving manifest order on ties.
    pool.sort_by(|a, b| {
        b.resident
            .cmp(&a.resident)
            .then_with(|| b.tensor_parallel.cmp(&a.tensor_parallel))
    });

    let mut min_required_tp = u32::MAX;
    let mut max_compatible_count = 0usize;
    let mut last_infeasible = String::new();

    for cand in pool {
        let tp = cand.tensor_parallel as usize;
        min_required_tp = min_required_tp.min(cand.tensor_parallel);
        let compatible: Vec<usize> = topology
            .gpus
            .iter()
            .enumerate()
            .filter(|(_, g)| g.architecture == cand.architecture)
            .map(|(idx, _)| idx)
            .collect();
        max_compatible_count = max_compatible_count.max(compatible.len());
        if compatible.len() < tp {
            continue;
        }

        // First check whether any compatible subset has structural total capacity under
        // `--memory-limit`. If none does, this deployment cannot fit on this hardware class and
        // selection falls through to a narrower/offloaded deployment.
        let all_subsets = combinations(&compatible, tp);
        let cap_fitting: Vec<Vec<usize>> = all_subsets
            .into_iter()
            .filter(|subset| {
                subset.iter().all(|&idx| {
                    let gpu = &topology.gpus[idx];
                    gpu.serving_budget(memory_limit, cand.shared_ceiling, gpu.total_bytes)
                        .bound(gpu.total_bytes)
                        >= cand.min_per_gpu_bytes
                })
            })
            .collect();
        if cap_fitting.is_empty() {
            last_infeasible = format!(
                "deployment {} (TP{}) needs {:.2} GiB per GPU, exceeding device capacity/limit{}",
                cand.id,
                cand.tensor_parallel,
                cand.min_per_gpu_bytes as f64 / (1u64 << 30) as f64,
                ceiling_hint(&compatible, cand),
            );
            continue;
        }

        // Pick the canonical target subset for this deployment: lowest-ordinal full NVLink P2P
        // clique if one exists, otherwise the lowest-ordinal compatible subset.
        let target_subset = if tp >= 2 {
            cap_fitting
                .iter()
                .find(|subset| topology.all_nvlink_p2p(subset))
                .cloned()
                .unwrap_or_else(|| cap_fitting[0].clone())
        } else {
            cap_fitting[0].clone()
        };

        // Fail closed if any GPU in the target lower-ordinal subset is occupied by another job
        // rather than silently migrating to higher ordinals or silently shrinking TP/offload.
        if let Some(&busy_idx) = target_subset.iter().find(|&&idx| {
            effective_gpu_free(&topology.gpus[idx], cand) < cand.min_per_gpu_bytes
        }) {
            let gpu = &topology.gpus[busy_idx];
            return Err(PlacementError::BusyCompatibleGpu {
                ordinal: gpu.ordinal,
                free_bytes: effective_gpu_free(gpu, cand),
                required_bytes: cand.min_per_gpu_bytes,
            });
        }

        let ordinals = target_subset
            .iter()
            .map(|&idx| topology.gpus[idx].ordinal)
            .collect();
        return Ok(GpuDeploymentSelection {
            deployment_id: cand.id.clone(),
            tensor_parallel: cand.tensor_parallel,
            gpus: ordinals,
            used_nvlink_clique: topology.all_nvlink_p2p(&target_subset),
        });
    }

    if max_compatible_count < min_required_tp as usize && min_required_tp != u32::MAX {
        return Err(PlacementError::InsufficientCompatibleGpus {
            required: min_required_tp,
            available: max_compatible_count,
        });
    }

    Err(PlacementError::Infeasible {
        reason: if last_infeasible.is_empty() {
            "no prepared deployment fits available GPU memory".into()
        } else {
            last_infeasible
        },
    })
}

/// Hardware plan computed before contacting Hugging Face for a prepared core download.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HubHardwarePlan {
    pub platform: &'static str,
    pub compatible_gpu_count: usize,
}

/// Ordered `<revision>-tp<K>` fallback branches tried descending from `max_tp.max(1)` down to `1`
/// when the primary platform branch returns HTTP 404.
pub fn hub_revision_fallbacks(revision: &str, max_tp: usize) -> Vec<String> {
    (1..=max_tp.max(1))
        .rev()
        .map(|tp| format!("{revision}-tp{tp}"))
        .collect()
}

/// Derive the Hugging Face platform revision and eligible compatible GPU count from visible GPUs.
///
/// Automatically skips unsupported display GPUs when `explicit_gpus` is omitted, and fails closed
/// when multiple distinct Flare-supported platforms are visible without `--gpus` or `--revision`.
pub fn plan_hub_hardware(
    gpus: &[VisibleGpu],
    explicit_gpus: Option<&[i32]>,
) -> Result<HubHardwarePlan, String> {
    let considered: Vec<&VisibleGpu> = if let Some(explicit) = explicit_gpus {
        let mut selected = Vec::with_capacity(explicit.len());
        for &ord in explicit {
            let gpu = gpus
                .iter()
                .find(|g| g.ordinal == ord)
                .ok_or_else(|| format!("GPU {ord} is not visible; specify --revision"))?;
            selected.push(gpu);
        }
        selected
    } else {
        gpus.iter().filter(|g| g.platform.is_some()).collect()
    };

    if considered.is_empty() {
        return Err("no supported NVIDIA GPU visible; specify --revision".into());
    }

    let mut chosen_platform: Option<&'static str> = None;
    for gpu in &considered {
        let platform = gpu.platform.ok_or_else(|| {
            format!(
                "GPU {} has unsupported architecture SM{}.{}; specify --revision",
                gpu.ordinal, gpu.architecture[0], gpu.architecture[1]
            )
        })?;
        if let Some(prev) = chosen_platform
            && prev != platform
        {
            return Err(format!(
                "visible GPUs span multiple platforms ({prev}, {platform}); select one with --gpus or specify --revision"
            ));
        }
        chosen_platform = Some(platform);
    }

    let platform = chosen_platform.unwrap();
    let count = considered.len();

    Ok(HubHardwarePlan {
        platform,
        compatible_gpu_count: count,
    })
}

/// Choose tensor-parallel deployment sizes to acquire from a multi-TP Hub core.
///
/// Selects explicit `--tensor-parallel` if provided, the sole exported TP if only one exists,
/// or the largest exported TP `<= compatible_gpu_count`.
pub fn select_hub_tp_sizes(
    available_tps: &[u32],
    compatible_gpu_count: usize,
    explicit_tp: &[u32],
) -> Result<Vec<u32>, String> {
    let mut unique: Vec<u32> = available_tps.to_vec();
    unique.sort_unstable();
    unique.dedup();
    if unique.is_empty() {
        return Err("core holds no prepared deployment".into());
    }
    if !explicit_tp.is_empty() {
        let mut req = explicit_tp.to_vec();
        req.sort_unstable();
        req.dedup();
        for &size in &req {
            if !unique.contains(&size) {
                return Err(format!(
                    "core exports no deployment with tensor-parallel size {size} (available: {unique:?})"
                ));
            }
        }
        return Ok(req);
    }
    if unique.len() == 1 {
        return Ok(unique);
    }
    let max_local = u32::try_from(compatible_gpu_count).unwrap_or(u32::MAX);
    if let Some(&widest) = unique.iter().rev().find(|&&tp| tp <= max_local) {
        return Ok(vec![widest]);
    }
    Err(format!(
        "core holds deployments for tensor-parallel sizes {unique:?}, none fitting {compatible_gpu_count} compatible GPU(s); select a size with --tensor-parallel or --gpus"
    ))
}

/// Maximum automatic concurrency (`--max-concurrency` omitted) for a device memory class.
///
/// Unified-memory LPDDR5x bandwidth saturates around batch size 4..8, so dedicated unified
/// hosts cap automatic concurrency at 8 (bounding `STATE_ROWS`, CUDA graph uploads, and KV
/// priority reservation ahead of optional embedding RAM promotion), while shared unified
/// workstations cap automatic concurrency at 4 unless `--memory-limit` promotes the budget to
/// `UnifiedDedicated`.
pub const fn automatic_concurrency_ceiling(
    memory_class: DeviceMemoryClass,
    memory_limit: Option<MemoryLimit>,
    prepared_active: u64,
) -> u64 {
    let prepared = if prepared_active == 0 {
        1
    } else {
        prepared_active
    };
    match memory_class.with_memory_limit(memory_limit) {
        DeviceMemoryClass::Discrete => prepared,
        DeviceMemoryClass::UnifiedDedicated => {
            if prepared < UNIFIED_DEDICATED_AUTO_CONCURRENCY_CAP {
                prepared
            } else {
                UNIFIED_DEDICATED_AUTO_CONCURRENCY_CAP
            }
        }
        DeviceMemoryClass::UnifiedShared => {
            if prepared < UNIFIED_SHARED_AUTO_CONCURRENCY_CAP {
                prepared
            } else {
                UNIFIED_SHARED_AUTO_CONCURRENCY_CAP
            }
        }
    }
}

/// Whether automatic concurrency fitting (`--max-concurrency` omitted) steps concurrency down
/// at `active` to preserve the sequence-length KV target before allowing KV capacity to shrink
/// toward the `8,192`-token/slot survival floor.
///
/// Explicit `--kv-cache-limit <TOKENS>` enforces its token target down to concurrency 1; all
/// other modes step concurrency down only while `active > PREFERRED_MIN_CONCURRENCY` (`2`),
/// holding `active = 2` before cutting sequence length and dropping `2 -> 1` only when
/// `minimum_pages(2)` cannot fit.
pub const fn enforces_context_before_concurrency(mode: KvCacheLimit, active: u64) -> bool {
    match mode {
        KvCacheLimit::Tokens(_) => active > 1,
        _ => active > PREFERRED_MIN_CONCURRENCY,
    }
}

/// Desired KV pages during Stage-1 automatic concurrency fitting (`active > 2`, or `active > 1`
/// for explicit `KvCacheLimit::Tokens`).
///
/// - Explicit `KvCacheLimit::Tokens(t)`: `t / page_width`.
/// - Resident cores (`!has_device_pool`): one full `max_sequence_tokens` sequence plus
///   `min(max_sequence_tokens, 8,192)` tokens for each additional concurrent slot
///   (`context + (active - 1) * min(context, 8,192)`), plus `active * draft_page_offset`.
/// - `DEVICE_POOL` cores without an explicit `--pool-vram-limit`: `min(context, 128 Ki)` tokens,
///   matching the `DEFAULT_KV_TARGET` budget withheld from optional `DEVICE_POOL` growth.
/// - `DEVICE_POOL` cores with an explicit `--pool-vram-limit`: `minimum_pages`.
///
/// Always clamped to `[minimum_pages, min(ceiling_pages, virtual_pages)]`.
#[allow(clippy::too_many_arguments)]
pub fn automatic_stage1_kv_target_pages(
    mode: KvCacheLimit,
    has_device_pool: bool,
    has_explicit_pool_vram_limit: bool,
    context: u64,
    active: u64,
    page_width: u64,
    draft_page_offset: u64,
    minimum_pages: u64,
    ceiling_pages: Option<u64>,
    virtual_pages: u64,
) -> u64 {
    if page_width == 0 || virtual_pages == 0 {
        return 0;
    }
    let raw_pages = match mode {
        KvCacheLimit::Tokens(tokens) => tokens.get() / page_width,
        _ if has_device_pool && has_explicit_pool_vram_limit => minimum_pages,
        _ if has_device_pool => DEFAULT_KV_TARGET.min(context).div_ceil(page_width),
        _ => {
            let extra_slots = active.saturating_sub(1);
            let extra_tokens = extra_slots
                .saturating_mul(AUTO_KV_FLOOR_TOKENS_PER_SLOT.min(context));
            let total_tokens = context.saturating_add(extra_tokens);
            total_tokens
                .div_ceil(page_width)
                .saturating_add(draft_page_offset.saturating_mul(active))
        }
    };
    let cap = ceiling_pages.map_or(virtual_pages, |limit| limit.min(virtual_pages));
    raw_pages.min(cap).max(minimum_pages.min(cap))
}

/// Resolved KV page bounds separating automatic concurrency floor from upper ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedKvLimit {
    /// Core has no KV cache (`zero_kv`); `Auto` is a clean no-op.
    ZeroKvNoop,
    /// Uncapped KV growth (`memory` mode) with the `8,192`-token/slot minimum floor.
    Uncapped { minimum_pages: u64 },
    /// Capped KV growth with an explicit minimum floor and upper page ceiling.
    Capped {
        minimum_pages: u64,
        maximum_pages: u64,
        /// True when derived from `KvCacheLimit::Auto` on shared unified memory.
        from_unified_auto: bool,
    },
}

/// Effective KV limit label reported by `flare plan` and startup diagnostics.
pub fn effective_kv_limit_label(
    mode: KvCacheLimit,
    memory_class: DeviceMemoryClass,
    memory_limit: Option<MemoryLimit>,
) -> String {
    match mode {
        KvCacheLimit::Auto => match memory_class.with_memory_limit(memory_limit) {
            DeviceMemoryClass::Discrete | DeviceMemoryClass::UnifiedDedicated => "memory".into(),
            DeviceMemoryClass::UnifiedShared => "shared".into(),
        },
        other => other.to_string(),
    }
}

/// Resolve `--kv-cache-limit` into concrete minimum floor and optional upper ceiling pages.
///
/// Key invariants:
/// - `Discrete` and `UnifiedDedicated` (including `UnifiedShared` promoted by `--memory-limit`):
///   `KvCacheLimit::Auto` resolves to `Uncapped` (`memory` mode) with the `8,192`-token/slot
///   minimum floor.
/// - `UnifiedShared` (`--memory-limit` omitted): `KvCacheLimit::Auto` caps growth at
///   `context + (active - 1) * min(context, 32,768)` tokens (`+ active * draft_pages`) so small
///   models do not pin the entire shared unified-memory budget at startup, while retaining
///   the `8,192`-token/request progressive-concurrency floor (clamped when `context < 8,192`).
#[allow(clippy::too_many_arguments)]
pub fn resolve_kv_cache_limit(
    mode: KvCacheLimit,
    zero_kv: bool,
    memory_class: DeviceMemoryClass,
    memory_limit: Option<MemoryLimit>,
    context: u64,
    active: u64,
    page_tokens: u64,
    draft_page_offset: u64,
) -> Result<ResolvedKvLimit, String> {
    if zero_kv {
        return match mode {
            KvCacheLimit::Auto => Ok(ResolvedKvLimit::ZeroKvNoop),
            _ => Err("KV cache limits are not supported for models without a KV cache".into()),
        };
    }
    if context == 0 || page_tokens == 0 {
        return Err("KV cache limit requires a positive context and page size".into());
    }
    let effective_class = memory_class.with_memory_limit(memory_limit);
    let is_shared_auto =
        mode == KvCacheLimit::Auto && effective_class == DeviceMemoryClass::UnifiedShared;

    if mode == KvCacheLimit::Memory || (mode == KvCacheLimit::Auto && !is_shared_auto) {
        let minimum_pages = active
            .checked_mul(AUTO_KV_FLOOR_TOKENS_PER_SLOT.div_ceil(page_tokens))
            .ok_or_else(|| "minimum KV storage overflows page capacity".to_owned())?;
        return Ok(ResolvedKvLimit::Uncapped { minimum_pages });
    }

    let draft_total = draft_page_offset
        .checked_mul(active)
        .ok_or_else(|| "KV draft storage overflows page capacity".to_owned())?;
    let maximum_pages = match mode {
        KvCacheLimit::Tokens(tokens) => tokens.get() / page_tokens,
        KvCacheLimit::Context => context
            .div_ceil(page_tokens)
            .checked_add(draft_total)
            .ok_or_else(|| "KV cache limit overflows page capacity".to_owned())?,
        KvCacheLimit::Concurrency => context
            .div_ceil(page_tokens)
            .checked_mul(active)
            .and_then(|n| n.checked_add(draft_total))
            .ok_or_else(|| "KV cache limit overflows page capacity".to_owned())?,
        KvCacheLimit::Auto => {
            let extra_slots = active.saturating_sub(1);
            let extra_tokens = extra_slots
                .checked_mul(UNIFIED_SHARED_EXTRA_SLOT_KV_TOKENS.min(context))
                .ok_or_else(|| "KV cache limit overflows page capacity".to_owned())?;
            context
                .checked_add(extra_tokens)
                .ok_or_else(|| "KV cache limit overflows page capacity".to_owned())?
                .div_ceil(page_tokens)
                .checked_add(draft_total)
                .ok_or_else(|| "KV cache limit overflows page capacity".to_owned())?
        }
        KvCacheLimit::Memory => unreachable!(),
    };

    let minimum_pages = if is_shared_auto {
        // Retain the 8,192-token/slot automatic-concurrency floor (clamped when context < 8,192)
        // so tight shared unified-memory hosts step down concurrency instead of thrashing.
        let per_slot_tokens = AUTO_KV_FLOOR_TOKENS_PER_SLOT.min(context);
        let floor = active
            .checked_mul(per_slot_tokens.div_ceil(page_tokens))
            .ok_or_else(|| "minimum KV storage overflows page capacity".to_owned())?;
        let min_history_plus_draft = draft_page_offset
            .checked_add(1)
            .and_then(|n| n.checked_mul(active))
            .ok_or_else(|| "minimum KV storage overflows page capacity".to_owned())?;
        floor.max(min_history_plus_draft).min(maximum_pages)
    } else {
        draft_page_offset
            .checked_add(1)
            .and_then(|n| n.checked_mul(active))
            .ok_or_else(|| "minimum KV storage overflows page capacity".to_owned())?
    };

    if minimum_pages > maximum_pages {
        return Err(format!(
            "KV cache limit {mode} allows {maximum_pages} pages, but concurrency {active} requires at least {minimum_pages} pages of {page_tokens} tokens for history and draft storage"
        ));
    }

    Ok(ResolvedKvLimit::Capped {
        minimum_pages,
        maximum_pages,
        from_unified_auto: is_shared_auto,
    })
}

/// Compute the discrete-GPU KV floor in logical pages for guarded `--kv-cache-extend auto`:
/// `max(128K tokens, 1 * max_sequence_tokens) + draft_pages * active`, clamped to `virtual_pages`
/// and any active KV ceiling.
pub fn discrete_auto_kv_floor_pages(
    context: u64,
    page_tokens: u64,
    draft_page_offset: u64,
    active: u64,
    ceiling_pages: Option<u64>,
    virtual_pages: u64,
) -> u64 {
    if page_tokens == 0 || virtual_pages == 0 {
        return 0;
    }
    let floor_tokens = DEFAULT_KV_TARGET.max(context);
    let base_pages = floor_tokens.div_ceil(page_tokens);
    let with_draft = base_pages.saturating_add(draft_page_offset.saturating_mul(active));
    let cap = ceiling_pages.map_or(virtual_pages, |c| c.min(virtual_pages));
    with_draft.min(cap)
}

/// Core auxiliary embedding-table byte geometry for automatic tiering.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EmbeddingProfile {
    pub has_tables: bool,
    pub has_scale_planes: bool,
    pub has_prefetch_mailboxes: bool,
    pub weight_bytes: u64,
    pub scale_bytes: u64,
    /// Size of the smallest complete logical table eligible for whole-table RAM promotion.
    pub smallest_table_weight_bytes: u64,
    /// Fixed staging and prefetch queue overhead required regardless of tier.
    pub staging_and_queue_bytes: u64,
}

impl EmbeddingProfile {
    pub fn total_ram_bytes(&self) -> u64 {
        self.weight_bytes
            .saturating_add(self.scale_bytes)
            .saturating_add(self.staging_and_queue_bytes)
    }
}

/// Resolved auxiliary embedding-table storage decision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedEmbeddingPlan {
    pub storage: Storage,
    pub cache_bytes: u64,
    pub resident_scales: bool,
    pub prefetch_enabled: bool,
    /// True when row-cache allocation must defer past GPU `cuMemAlloc` on unified memory.
    pub defer_row_cache: bool,
}

impl Default for ResolvedEmbeddingPlan {
    fn default() -> Self {
        Self {
            storage: Storage::Disk,
            cache_bytes: 0,
            resident_scales: false,
            prefetch_enabled: false,
            defer_row_cache: false,
        }
    }
}

/// Choose automatic embedding storage tier (`ram` -> `disk` with whole-table promotion -> `disk`
/// with bounded row cache) within `available_budget`.
pub fn resolve_auto_embedding_plan(
    profile: EmbeddingProfile,
    available_budget: u64,
    integrated: bool,
    explicit_storage: Option<Storage>,
    explicit_cache_bytes: Option<u64>,
    explicit_resident_scales: Option<bool>,
    no_prefetch: bool,
) -> ResolvedEmbeddingPlan {
    if !profile.has_tables {
        return ResolvedEmbeddingPlan::default();
    }

    // Explicit storage override preserves operator intent.
    if let Some(storage) = explicit_storage {
        let is_disk = storage == Storage::Disk;
        let resident_scales = profile.has_scale_planes
            && is_disk
            && explicit_resident_scales.unwrap_or(!integrated);
        let cache_bytes = if storage == Storage::Ram {
            0
        } else {
            explicit_cache_bytes.unwrap_or_else(|| {
                if integrated {
                    DEFAULT_UNIFIED_EMBEDDING_CACHE_CAP
                } else {
                    DEFAULT_DISCRETE_EMBEDDING_CACHE_CAP
                }
            })
        };
        return ResolvedEmbeddingPlan {
            storage,
            cache_bytes,
            resident_scales,
            prefetch_enabled: cache_bytes != 0
                && is_disk
                && profile.has_prefetch_mailboxes
                && !no_prefetch,
            defer_row_cache: integrated && is_disk && cache_bytes != 0,
        };
    }

    // Automatic tiering (`--embedding-table-storage auto`):
    // 1. Full RAM if all tables + scales + staging fit comfortably in `available_budget`.
    if explicit_cache_bytes.is_none() && available_budget >= profile.total_ram_bytes() {
        return ResolvedEmbeddingPlan {
            storage: Storage::Ram,
            cache_bytes: 0,
            resident_scales: false,
            prefetch_enabled: false,
            defer_row_cache: false,
        };
    }

    let budget_after_staging = available_budget.saturating_sub(profile.staging_and_queue_bytes);
    let default_cap = if integrated {
        DEFAULT_UNIFIED_EMBEDDING_CACHE_CAP
    } else {
        DEFAULT_DISCRETE_EMBEDDING_CACHE_CAP
    };

    // 2. Disk with whole-table promotion if at least one complete logical table fits inside the budget.
    let promo_resident_scales =
        profile.has_scale_planes && explicit_resident_scales.unwrap_or(!integrated);
    let scale_budget = if promo_resident_scales {
        profile.scale_bytes
    } else {
        0
    };
    let promo_usable = explicit_cache_bytes
        .unwrap_or_else(|| budget_after_staging.saturating_sub(scale_budget));
    if profile.smallest_table_weight_bytes > 0
        && promo_usable >= profile.smallest_table_weight_bytes
    {
        return ResolvedEmbeddingPlan {
            storage: Storage::Disk,
            cache_bytes: promo_usable,
            resident_scales: promo_resident_scales,
            prefetch_enabled: promo_usable != 0
                && profile.has_prefetch_mailboxes
                && !no_prefetch,
            defer_row_cache: integrated && promo_usable != 0,
        };
    }

    // 3. Disk with auto-sized row cache capped cleanly so it never blows `--memory-limit`.
    let resident_scales = profile.has_scale_planes
        && explicit_resident_scales
            .unwrap_or(!integrated && budget_after_staging >= profile.scale_bytes);
    let scale_cost = if resident_scales {
        profile.scale_bytes
    } else {
        0
    };
    let cache_bytes = explicit_cache_bytes.unwrap_or_else(|| {
        budget_after_staging
            .saturating_sub(scale_cost)
            .min(default_cap)
    });
    ResolvedEmbeddingPlan {
        storage: Storage::Disk,
        cache_bytes,
        resident_scales,
        prefetch_enabled: cache_bytes != 0 && profile.has_prefetch_mailboxes && !no_prefetch,
        defer_row_cache: integrated && cache_bytes != 0,
    }
}

/// Inputs to the discrete-GPU host-RAM priority waterfall.
#[derive(Clone, Copy, Debug)]
pub struct DiscreteHostMemoryRequest {
    pub host_ram_free: u64,
    pub host_ram_total: u64,
    /// Subtract Selene's scaled host OS/service reserve from `host_ram_free`.
    /// `model.rs` passes `true` for the OS-reserve-protected embedding pass, whereas `memory.rs`
    /// passes `false` because `host_ram_free` there is already post-reserve.
    pub apply_host_reserve: bool,
    /// Optional Windows WDDM non-local pinned memory cap (`None` on Linux).
    pub wddm_non_local_budget: Option<u64>,
    pub fixed_mapped_host: u64,
    pub local_ranks: u64,
    /// Device VRAM KV capacity achievable without host VMM spill (post-`DEVICE_POOL`).
    pub vram_kv_pages: u64,
    /// Maximum allowed total KV pages per rank (`min(ceiling, virtual_extent)`), or `0` if unbounded.
    pub kv_max_pages: u64,
    /// Logical tokens per KV page (used by `KvCacheExtend::Tokens`).
    pub page_width: u64,
    /// Target KV floor for guarded `KvCacheExtend::Auto`.
    pub kv_floor_pages: u64,
    /// Total spillable KV bytes per logical page per rank.
    pub spillable_bytes_per_page_per_rank: u64,
    pub kv_extend_mode: KvCacheExtend,
    pub host_vmm_supported: bool,
    pub has_spillable_kv: bool,
    /// Maximum pinned host RAM the model's `async_transfers` (`HOST_POOL`) can usefully consume.
    pub async_host_pool_wanted_bytes: u64,
    pub embedding: EmbeddingProfile,
    pub explicit_embedding_storage: Option<Storage>,
    pub explicit_embedding_cache_bytes: Option<u64>,
    pub explicit_resident_scales: Option<bool>,
    pub no_embedding_prefetch: bool,
}

/// Deterministic output of the discrete-GPU host-RAM waterfall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DiscreteHostMemoryPlan {
    /// True when guarded `auto` (or explicit `ram`/`tokens`) spills KV to host VMM.
    pub kv_extend_active: bool,
    /// Host RAM bytes reserved across all local ranks for online host-VMM KV pages.
    pub kv_extend_host_bytes: u64,
    /// Target total KV pages (device + host) planned for online KV extension.
    pub kv_extend_target_pages: u64,
    /// Host RAM budget available to `Execution.async_transfers` (`HOST_POOL`).
    pub async_host_pool_budget_bytes: u64,
    pub embedding: ResolvedEmbeddingPlan,
}

/// Execute the deterministic discrete-GPU host-RAM waterfall:
/// 0. Subtract fixed `MappedHost` and optional host OS reserve (bounded by WDDM non-local cap for pinned tiers).
/// 1. Online KV extension (`auto` up to `kv_floor_pages` only when `vram_kv_pages < kv_floor_pages`,
///    protecting up to 50% of pinned RAM for `HOST_POOL` when `HOST_POOL` is present;
///    `tokens` up to target tokens; `ram` splitting 50/50 ahead of `HOST_POOL` when `HOST_POOL` is
///    present and claiming remaining pinned RAM up to `kv_max_pages`).
/// 2. `HOST_POOL` (`Execution.async_transfers`), bounded by remaining pinned budget.
/// 3. `--embedding-table-storage auto` (`ram` -> `disk` with promotion or bounded row cache) from remaining general host RAM.
pub fn plan_discrete_host_memory(req: DiscreteHostMemoryRequest) -> DiscreteHostMemoryPlan {
    discrete_host_budgets(req, 0).0
}

/// A pre-load snapshot includes mandatory embedding storage. Keep it available to
/// the embedding resolver, but exclude it from the bytes KV and transfers can spend.
pub(super) fn discrete_host_budgets(
    req: DiscreteHostMemoryRequest,
    reserved_embedding_bytes: u64,
) -> (DiscreteHostMemoryPlan, u64) {
    let ranks = req.local_ranks.max(1);
    let os_reserve = if req.apply_host_reserve {
        flare_selene::offload::host_reserve_bytes(req.host_ram_total)
    } else {
        0
    };
    let general_initial = req
        .host_ram_free
        .saturating_sub(req.fixed_mapped_host)
        .saturating_sub(os_reserve);
    let pinned_initial = req
        .wddm_non_local_budget
        .map_or(general_initial, |wddm| {
            general_initial.min(wddm.saturating_sub(req.fixed_mapped_host))
        })
        .saturating_sub(reserved_embedding_bytes);

    let bytes_per_page_total = req
        .spillable_bytes_per_page_per_rank
        .saturating_mul(ranks);
    let max_extra_pages = |target_pages: u64| -> u64 {
        let clamped = if req.kv_max_pages > 0 {
            target_pages.min(req.kv_max_pages)
        } else {
            target_pages
        };
        clamped.saturating_sub(req.vram_kv_pages)
    };
    let spill_pages = |missing_pages: u64, budget: u64| -> (bool, u64, u64) {
        if missing_pages == 0 || bytes_per_page_total == 0 || budget == 0 {
            return (false, 0, req.vram_kv_pages);
        }
        let needed_bytes = missing_pages.saturating_mul(bytes_per_page_total);
        let granted_bytes = needed_bytes.min(budget);
        let granted_pages = granted_bytes / bytes_per_page_total;
        let exact_bytes = granted_pages.saturating_mul(bytes_per_page_total);
        if granted_pages == 0 {
            (false, 0, req.vram_kv_pages)
        } else {
            (
                true,
                exact_bytes,
                req.vram_kv_pages.saturating_add(granted_pages),
            )
        }
    };

    // Step 1 + Step 2: Online KV extension and `HOST_POOL` share the pinned budget.
    let (
        kv_extend_active,
        kv_extend_host_bytes,
        kv_extend_target_pages,
        async_host_pool_budget_bytes,
        async_consumed,
    ) = match req.kv_extend_mode {
        KvCacheExtend::Off => {
            let async_consumed = req.async_host_pool_wanted_bytes.min(pinned_initial);
            (false, 0, req.vram_kv_pages, pinned_initial, async_consumed)
        }
        KvCacheExtend::Auto => {
            if !req.host_vmm_supported || !req.has_spillable_kv {
                let async_consumed = req.async_host_pool_wanted_bytes.min(pinned_initial);
                (false, 0, req.vram_kv_pages, pinned_initial, async_consumed)
            } else {
                let missing = max_extra_pages(req.kv_floor_pages);
                if missing > 0 && req.async_host_pool_wanted_bytes > 0 {
                    // Protect at least 50% of pinned host RAM for `HOST_POOL` on tight pooled
                    // MoE hosts (matching `KvCacheExtend::Ram`), then let KV spill use any
                    // remaining pinned RAM not consumed by `HOST_POOL` up to `kv_floor_pages`.
                    let kv_share = (pinned_initial / 2)
                        .min(missing.saturating_mul(bytes_per_page_total));
                    let pool_budget = pinned_initial.saturating_sub(kv_share);
                    let async_consumed = req.async_host_pool_wanted_bytes.min(pool_budget);
                    let kv_budget = pinned_initial.saturating_sub(async_consumed);
                    let (active, kv_bytes, target_pages) = spill_pages(missing, kv_budget);
                    if active {
                        (true, kv_bytes, target_pages, pool_budget, async_consumed)
                    } else {
                        let full_async = req.async_host_pool_wanted_bytes.min(pinned_initial);
                        (false, 0, req.vram_kv_pages, pinned_initial, full_async)
                    }
                } else {
                    let (active, kv_bytes, target_pages) = spill_pages(missing, pinned_initial);
                    let pool_budget = pinned_initial.saturating_sub(kv_bytes);
                    let async_consumed = req.async_host_pool_wanted_bytes.min(pool_budget);
                    (active, kv_bytes, target_pages, pool_budget, async_consumed)
                }
            }
        }
        KvCacheExtend::Tokens(tokens) => {
            let (active, kv_bytes, target_pages) =
                if !req.host_vmm_supported || !req.has_spillable_kv || req.page_width == 0 {
                    (false, 0, req.vram_kv_pages)
                } else {
                    let target = tokens.get().div_ceil(req.page_width);
                    spill_pages(max_extra_pages(target), pinned_initial)
                };
            let pool_budget = pinned_initial.saturating_sub(kv_bytes);
            let async_consumed = req.async_host_pool_wanted_bytes.min(pool_budget);
            (active, kv_bytes, target_pages, pool_budget, async_consumed)
        }
        KvCacheExtend::Ram => {
            if !req.host_vmm_supported
                || !req.has_spillable_kv
                || bytes_per_page_total == 0
                || pinned_initial == 0
            {
                let async_consumed = req.async_host_pool_wanted_bytes.min(pinned_initial);
                (false, 0, req.vram_kv_pages, pinned_initial, async_consumed)
            } else {
                let max_ram_pages = if req.kv_max_pages > 0 {
                    req.kv_max_pages.saturating_sub(req.vram_kv_pages)
                } else {
                    pinned_initial / bytes_per_page_total
                };
                if req.async_host_pool_wanted_bytes > 0 {
                    // Split pinned host RAM 50/50 ahead of `HOST_POOL` (preserving `HOST_POOL`
                    // capacity on pooled MoE cores); KV extend then uses all remaining pinned RAM
                    // not consumed by `HOST_POOL` up to `kv_max_pages`.
                    let kv_share = (pinned_initial / 2)
                        .min(max_ram_pages.saturating_mul(bytes_per_page_total));
                    let pool_budget = pinned_initial.saturating_sub(kv_share);
                    let async_consumed = req.async_host_pool_wanted_bytes.min(pool_budget);
                    let kv_budget = pinned_initial.saturating_sub(async_consumed);
                    let (active, kv_bytes, target_pages) = spill_pages(max_ram_pages, kv_budget);
                    (active, kv_bytes, target_pages, pool_budget, async_consumed)
                } else {
                    let (active, kv_bytes, target_pages) =
                        spill_pages(max_ram_pages, pinned_initial);
                    let pool_budget = pinned_initial.saturating_sub(kv_bytes);
                    (active, kv_bytes, target_pages, pool_budget, 0)
                }
            }
        }
    };

    // Step 3: Auxiliary embedding tables (`--embedding-table-storage auto`) from remaining host RAM.
    let general_for_embeddings = general_initial
        .saturating_sub(kv_extend_host_bytes)
        .saturating_sub(async_consumed);
    let embedding = resolve_auto_embedding_plan(
        req.embedding,
        general_for_embeddings,
        false,
        req.explicit_embedding_storage,
        req.explicit_embedding_cache_bytes,
        req.explicit_resident_scales,
        req.no_embedding_prefetch,
    );

    let plan = DiscreteHostMemoryPlan {
        kv_extend_active,
        kv_extend_host_bytes,
        kv_extend_target_pages,
        async_host_pool_budget_bytes,
        embedding,
    };
    (plan, general_for_embeddings)
}

/// Inputs to the unified-memory DRAM waterfall (DGX Spark / Windows SM121 workstations).
#[derive(Clone, Copy, Debug)]
pub struct UnifiedMemoryRequest {
    /// Probed unified device memory class (`UnifiedDedicated` or `UnifiedShared`).
    pub memory_class: DeviceMemoryClass,
    /// Pre-allocation unified DRAM snapshot (`free` still includes `fixed_model_bytes`).
    pub memory: MemorySnapshot,
    pub memory_limit: Option<MemoryLimit>,
    pub shared_ceiling: SharedMemoryCeiling,
    pub default_headroom: u64,
    pub fixed_model_bytes: u64,
    pub min_device_pool_bytes: u64,
    /// Exact bytes needed for KV cache priority reserved ahead of optional embedding promotion.
    pub kv_concurrency_context_bytes: u64,
    pub embedding: EmbeddingProfile,
    pub explicit_embedding_storage: Option<Storage>,
    pub explicit_embedding_cache_bytes: Option<u64>,
    pub explicit_resident_scales: Option<bool>,
    pub no_embedding_prefetch: bool,
}

/// Deterministic output of the unified-memory DRAM waterfall.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnifiedMemoryPlan {
    /// DRAM available inside `--memory-limit` after fixed weights and headroom.
    pub budget_after_fixed: u64,
    /// Surplus DRAM left strictly above `min_device_pool_bytes + kv_concurrency_context_bytes`.
    pub surplus_above_kv: u64,
    pub embedding: ResolvedEmbeddingPlan,
}

/// Execute the unified-memory DRAM waterfall inside `--memory-limit`:
/// 1. Fixed weights + headroom / `--memory-limit`.
/// 2. Mandatory `DEVICE_POOL` minima + strict KV priority up to the resolved concurrency KV target.
/// 3. Surplus DRAM above step 2 promotes `--embedding-table-storage auto` (`ram` -> `disk` with promotion or bounded row cache).
/// 4. Warm DRAM prefix cache is always `0` (disk-only) and `--kv-cache-extend` is always `off`.
pub fn plan_unified_memory(req: UnifiedMemoryRequest) -> Result<UnifiedMemoryPlan, String> {
    let budget_after_fixed = limited_budget(
        req.memory,
        0,
        ServingMemoryBudget::for_snapshot(
            req.memory_limit,
            req.memory_class,
            req.memory,
            req.shared_ceiling,
        ),
        req.default_headroom,
        true,
        req.fixed_model_bytes,
    )
    .map_err(|e| e.to_string())?;

    let kv_and_pools = req
        .min_device_pool_bytes
        .saturating_add(req.kv_concurrency_context_bytes);
    let surplus_above_kv = budget_after_fixed.saturating_sub(kv_and_pools);

    let embedding = resolve_auto_embedding_plan(
        req.embedding,
        surplus_above_kv,
        true,
        req.explicit_embedding_storage,
        req.explicit_embedding_cache_bytes,
        req.explicit_resident_scales,
        req.no_embedding_prefetch,
    );

    Ok(UnifiedMemoryPlan {
        budget_after_fixed,
        surplus_above_kv,
        embedding,
    })
}

/// Origin of a serving setting (default, host `config.toml`, or explicit CLI flag).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SettingSource {
    Default,
    Config,
    Cli,
}

/// Resolved idle-sleep and wake-on-request policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SleepWakePlan {
    pub sleep_on_idle: Option<Duration>,
    pub wake_on_request: bool,
    pub warning: Option<String>,
}

/// Resolve `--sleep-on-idle` and `--[no-]wake-on-request`:
/// - Enabling idle sleep implies `wake_on_request = true` unless explicitly disabled.
/// - Applies uniformly to autoregressive, multimodal, and diffusion-only cores.
pub fn resolve_sleep_wake(
    sleep_on_idle: Option<Duration>,
    _sleep_source: SettingSource,
    explicit_wake: Option<bool>,
    _wake_source: SettingSource,
    _is_diffusion_only: bool,
) -> Result<SleepWakePlan, String> {
    let wake_on_request = match (sleep_on_idle.is_some(), explicit_wake) {
        (true, Some(explicit)) => explicit,
        (true, None) => true,
        (false, Some(explicit)) => explicit,
        (false, None) => false,
    };

    Ok(SleepWakePlan {
        sleep_on_idle,
        wake_on_request,
        warning: None,
    })
}

/// Infer RoCE fabric shape and relay mode from core collective requirements and rendezvous
/// RDMA reachability.
///
/// `reachable[u][v]` is true when rank `u` can open a direct RoCE queue pair to rank `v`.
pub fn infer_roce_shape(
    world: usize,
    core_requires_closed_ring_proxy: bool,
    explicit_shape: Option<Shape>,
    reachable: &[Vec<bool>],
    hairpin_ring_capable: bool,
    hairpin_chain_capable: bool,
) -> Result<Shape, String> {
    if world < 2 {
        return Ok(Shape::Mesh);
    }

    // Rule 1: Cores compiled with closed-ring 1-hop collectives require `Shape::Ring`.
    if core_requires_closed_ring_proxy {
        if let Some(shape) = explicit_shape
            && shape != Shape::Ring
        {
            return Err(format!(
                "core contains closed-ring 1-hop RoCE collective kernels that cannot replay with {}; omit RoCE shape flags or use --roce-ring --roce-proxy",
                shape.name()
            ));
        }
        Shape::Ring
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        return Ok(Shape::Ring);
    }

    // Rule 2: Explicit override when provided.
    if let Some(shape) = explicit_shape {
        shape
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        return Ok(shape);
    }

    // Rule 3: Infer from rendezvous adjacency graph.
    if reachable.len() != world || reachable.iter().any(|row| row.len() != world) {
        return Err("RDMA reachability matrix does not match world size".into());
    }

    let all_pairs = (0..world).all(|u| {
        (0..world).all(|v| u == v || (reachable[u][v] && reachable[v][u]))
    });
    if all_pairs {
        return Ok(Shape::Mesh);
    }

    let closed_ring = (0..world).all(|r| {
        let next = (r + 1) % world;
        reachable[r][next] && reachable[next][r]
    });
    if closed_ring {
        let shape = if world <= 4 && hairpin_ring_capable {
            Shape::HairpinRing
        } else {
            Shape::Ring
        };
        shape
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        return Ok(shape);
    }

    let open_chain = (0..world - 1).all(|r| reachable[r][r + 1] && reachable[r + 1][r]);
    if open_chain {
        let shape = if world <= 4 && hairpin_chain_capable {
            Shape::HairpinChain
        } else {
            Shape::Chain
        };
        shape
            .validate_serving_world(world)
            .map_err(|e| e.to_string())?;
        return Ok(shape);
    }

    Err(format!(
        "RDMA fabric across {world} ranks forms neither a full mesh, a closed ring, nor an open chain"
    ))
}

/// Outcome of the load-time baked-rail probe for legacy ABI <= 15 RoCE cores.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LegacyRoceRailProbe {
    /// Probed a matched engine-owned two-slot legacy kernel and decoded its baked rail count
    /// (`1` or `2`).
    Detected(usize),
    /// No compatible engine-owned two-slot legacy kernel was captured (or the core uses ABI 16).
    NoCandidateKernel,
    /// A matched engine-owned two-slot legacy kernel failed to execute or decode its rail count.
    Failed(String),
}

impl LegacyRoceRailProbe {
    /// Return the detected legacy baked rail count when `Self::Detected`.
    pub fn detected_rails(&self) -> Option<usize> {
        match *self {
            Self::Detected(rails) => Some(rails),
            Self::NoCandidateKernel | Self::Failed(_) => None,
        }
    }
}

/// Resolved RoCE rail plan derived from the core's proxy ABI, legacy baked-rail probe outcome
/// (ABI <= 15), and the serving cluster's discovered physical topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoceRailPlan {
    /// Logical rail count passed to `RoceProxy::connect()` (`1..=ROCE_MAX_RAILS`).
    pub core_rails: usize,
    /// Physical rail count discovered on the serving fabric (`1..=ROCE_MAX_RAILS`).
    pub physical_rails: usize,
    /// True when a legacy ABI <= 15 two-rail mesh core folds onto one physical rail via
    /// single-write chained dual-flag posting on the shared queue pair.
    pub folded_shared_hca: bool,
}

/// Resolve the serving RoCE rail plan from the core's shared-memory ABI, legacy baked-rail probe
/// outcome (for ABI <= 15 cores), and discovered physical topology.
///
/// - ABI 16 (`RoceSeqAbi::V16U64`) cores are natively rail-agnostic: `core_rails` always matches
///   `physical_rails` across every topology (`Mesh`, `Ring`, `Chain`, `HairpinRing`,
///   `HairpinChain`).
/// - Legacy ABI <= 15 (`V14U32`, `V15U64`) cores bake their preparation rail count into captured
///   kernels:
///   - `LegacyRoceRailProbe::Failed(reason)`: fails closed at startup with the probe error.
///   - `LegacyRoceRailProbe::NoCandidateKernel`: defaults to `physical_rails` (for synthetic or
///     twoshot-only legacy cores lacking a compatible two-slot kernel).
///   - `LegacyRoceRailProbe::Detected(n)`:
///     - `n <= physical_rails`: serves natively over `n` rails (leaving extra physical rails unused
///       when `n < physical_rails`).
///     - `n > physical_rails` on `Shape::Mesh`: folds `n` logical rails onto the single physical
///       route (`folded_shared_hca = true`).
///     - `n > physical_rails` on non-mesh topologies: rejected at startup.
pub fn resolve_roce_rails(
    seq_abi: RoceSeqAbi,
    legacy_probe: &LegacyRoceRailProbe,
    shape: Shape,
    physical_rails: usize,
) -> Result<RoceRailPlan, String> {
    if !(1..=ROCE_MAX_RAILS).contains(&physical_rails) {
        return Err(format!(
            "invalid discovered physical RoCE rail count {physical_rails} (expected 1..={ROCE_MAX_RAILS})"
        ));
    }
    if seq_abi == RoceSeqAbi::V16U64 {
        return Ok(RoceRailPlan {
            core_rails: physical_rails,
            physical_rails,
            folded_shared_hca: false,
        });
    }
    let core_rails = match legacy_probe {
        LegacyRoceRailProbe::Detected(n) => *n,
        LegacyRoceRailProbe::NoCandidateKernel => physical_rails,
        LegacyRoceRailProbe::Failed(reason) => {
            return Err(format!(
                "legacy ABI <= 15 RoCE baked rail probe failed: {reason}"
            ));
        }
    };
    if !(1..=ROCE_MAX_RAILS).contains(&core_rails) {
        return Err(format!(
            "invalid detected legacy RoCE core rail count {core_rails} (expected 1..={ROCE_MAX_RAILS})"
        ));
    }
    if core_rails > physical_rails && shape != Shape::Mesh {
        return Err(format!(
            "legacy ABI <= 15 core requires {core_rails} RoCE rails, but serving fabric discovered {physical_rails} physical rail on {} topology; folding onto a single physical rail is supported only for mesh topology (re-export with ABI 16 for rail-agnostic ring/chain/hairpin serving)",
            shape.name()
        ));
    }
    Ok(RoceRailPlan {
        core_rails,
        physical_rails,
        folded_shared_hca: core_rails > physical_rails,
    })
}

/// Saved Orbit cluster summary for zero-flag `flare run <MULTI_HOST_CORE>` targeting.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SavedCluster {
    pub name: String,
    pub nodes: Vec<String>,
}

/// Auto-select peer rank hostnames for a multi-host core when `--hosts` is omitted.
///
/// Matches a sole saved Orbit cluster of size `world` whose rank 0 is one of `local_names`,
/// or a sole matching cluster containing a local name (re-anchored at rank 0: reversed when local
/// is the final node so both open chains and closed rings keep neighbor adjacency, or cyclically
/// rotated for interior nodes, which preserves mesh and closed-ring adjacency; open chains cannot
/// start at an interior node and must be launched from either endpoint), or when no clusters are
/// defined, the exact set of paired nodes of size `world`.
pub fn select_auto_orbit_peers(
    world: usize,
    local_names: &[String],
    clusters: &[SavedCluster],
    paired_nodes: &[String],
) -> Result<(Option<String>, Vec<String>), String> {
    if world <= 1 {
        return Ok((None, Vec::new()));
    }
    let is_local = |name: &str| local_names.iter().any(|l| l.eq_ignore_ascii_case(name));

    let matching_rank0: Vec<&SavedCluster> = clusters
        .iter()
        .filter(|c| c.nodes.len() == world && c.nodes.first().is_some_and(|n| is_local(n)))
        .collect();
    if matching_rank0.len() == 1 {
        let cluster = matching_rank0[0];
        return Ok((Some(cluster.name.clone()), cluster.nodes[1..].to_vec()));
    }
    if matching_rank0.len() > 1 {
        let names: Vec<&str> = matching_rank0.iter().map(|c| c.name.as_str()).collect();
        return Err(format!(
            "multiple saved Orbit clusters match {world} ranks ({}); select peers with --hosts or run `flare orbit run --cluster <NAME>`",
            names.join(", ")
        ));
    }

    let matching_containing: Vec<(&SavedCluster, usize)> = clusters
        .iter()
        .filter(|c| {
            c.nodes.len() == world && c.nodes.iter().filter(|n| is_local(n)).count() == 1
        })
        .filter_map(|c| c.nodes.iter().position(|n| is_local(n)).map(|pos| (c, pos)))
        .collect();
    if matching_containing.len() == 1 {
        let (cluster, pos) = matching_containing[0];
        let peers: Vec<String> = if pos + 1 == world {
            // Reversing from the terminal node preserves both open-chain and closed-ring edges.
            cluster.nodes[..pos].iter().rev().cloned().collect()
        } else {
            cluster.nodes[pos + 1..]
                .iter()
                .chain(cluster.nodes[..pos].iter())
                .cloned()
                .collect()
        };
        return Ok((Some(cluster.name.clone()), peers));
    }
    if matching_containing.len() > 1 {
        let names: Vec<&str> = matching_containing
            .iter()
            .map(|(c, _)| c.name.as_str())
            .collect();
        return Err(format!(
            "multiple saved Orbit clusters match {world} ranks ({}); select peers with --hosts or run `flare orbit run --cluster <NAME>`",
            names.join(", ")
        ));
    }

    if clusters.is_empty() && paired_nodes.len() == world && paired_nodes.iter().any(|n| is_local(n))
    {
        let peers: Vec<String> = paired_nodes
            .iter()
            .filter(|n| !is_local(n))
            .cloned()
            .collect();
        if peers.len() + 1 == world {
            return Ok((None, peers));
        }
    }

    Err(format!(
        "multi-host core requires {world} ranks; configure a matching cluster in orbit.toml, pass --hosts, or launch with `flare orbit run`"
    ))
}

/// Classification of a Hugging Face refresh failure for a locally cached verified core.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HubRefreshFailureKind {
    /// DNS lookup failure, connection refused/reset, timeout, or offline network transport error.
    NetworkUnreachable,
    /// Remote server answered with an HTTP status (for example 401, 403, 404).
    HttpStatus(u16),
    /// Publisher key was removed/revoked on the reachable repository or signature failed.
    TrustOrRevocation,
    /// Other non-network error (invalid JSON, disk I/O, etc.).
    Other,
}

/// Decision for refreshing a cached Hub-origin core when the remote check fails.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HubRefreshDisposition {
    ServeCachedWithWarning,
    FailClosed,
}

/// Serve a locally cached, previously verified Hub-origin core with a warning when Hugging Face
/// is unreachable, while failing closed on HTTP auth/missing responses or reachable revocation.
pub fn classify_hub_refresh_failure(kind: HubRefreshFailureKind) -> HubRefreshDisposition {
    match kind {
        HubRefreshFailureKind::NetworkUnreachable => HubRefreshDisposition::ServeCachedWithWarning,
        HubRefreshFailureKind::HttpStatus(_)
        | HubRefreshFailureKind::TrustOrRevocation
        | HubRefreshFailureKind::Other => HubRefreshDisposition::FailClosed,
    }
}

/// Retired CLI flags hard-removed from `flare run` under Principle 9.
pub const RETIRED_CLI_FLAGS: &[&str] = &[
    "--plan-memory",
    "--plan-free-memory",
    "--scheduler-terminal-value",
    "--scheduler-terminal-age-price",
    "--scheduler-checkpoint-extra-work-fraction",
    "--scheduler-output-token-value",
    "--scheduler-token-fairness",
    "--scheduler-delivery-fairness",
    "--scheduler-decode-age-price",
    "--scheduler-adaptation-ms",
    "--scheduler-ttft-target-ms",
    "--scheduler-ttft-max-chunk",
    "--scheduler-ttft-decode-interleave",
    "--scheduler-ttft-order",
    "--scheduler-prefill-tail-merge",
    "--scheduler-prefill-tail-balance",
    "--scheduler-prefill-merge-min-rows",
    "--mtp-verification-token-budget",
    "--mtp-max-verification-token-budget",
    "--mtp-adaptive-verification-alpha",
];

fn retired_flag_takes_value(flag: &str) -> bool {
    flag != "--plan-memory"
}

/// Strip retired CLI flags from a saved Orbit `GroupSpec` argument list, returning the cleaned
/// argument list and human-readable warning names of dropped flags.
pub fn strip_retired_cli_flags(args: &[String]) -> (Vec<String>, Vec<String>) {
    let mut cleaned = Vec::with_capacity(args.len());
    let mut dropped = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let arg = &args[i];
        let (name, has_inline_value) = match arg.split_once('=') {
            Some((lhs, _)) => (lhs, true),
            None => (arg.as_str(), false),
        };
        if RETIRED_CLI_FLAGS.contains(&name) {
            dropped.push(name.to_owned());
            i += if !has_inline_value && retired_flag_takes_value(name) && i + 1 < args.len() {
                2
            } else {
                1
            };
            continue;
        }
        cleaned.push(arg.clone());
        i += 1;
    }
    (cleaned, dropped)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU64;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;

    #[test]
    fn shared_unified_memory_ceiling_applies_only_to_unified_shared_when_automatic() {
        for memory_class in [
            DeviceMemoryClass::Discrete,
            DeviceMemoryClass::UnifiedDedicated,
            DeviceMemoryClass::UnifiedShared,
        ] {
            for arch in [[12, 1], [8, 7], [11, 0], [12, 0]] {
                for gib in [32, 48, 64, 128] {
                    let mut device = gpu(0, arch, None, gib, gib - 1);
                    device.memory_class = memory_class;
                    let total = device.total_bytes;
                    let shared = memory_class == DeviceMemoryClass::UnifiedShared;
                    let resolve = |limit| {
                        device.serving_budget(limit, Default::default(), device.free_bytes)
                    };
                    let auto = resolve(None);
                    assert_eq!(auto.shared_unified_ceiling(), shared);
                    assert_eq!(auto.occupied, shared.then_some(device.free_bytes / 2));
                    assert_eq!(
                        auto.bound(total - GIB),
                        if shared { device.free_bytes / 2 } else { total - GIB }
                    );
                    assert_eq!(auto.bound(10 * GIB), 10 * GIB);
                    let greedy = resolve(Some(MemoryLimit::Greedy));
                    assert_eq!(greedy.numeric, None);
                    assert_eq!(greedy.occupied, None);
                    assert_eq!(greedy.bound(total - GIB), total - GIB);
                    assert!(!greedy.shared_unified_ceiling());
                    for (limit, expected) in [
                        (MemoryLimit::Bytes(24 * GIB), 24 * GIB),
                        (MemoryLimit::Fraction(0.75), total * 3 / 4),
                        (MemoryLimit::Reserve(4 * GIB), total - 5 * GIB),
                    ] {
                        let policy = resolve(Some(limit));
                        assert_eq!(policy.numeric, limit.numeric());
                        assert_eq!(policy.bound(total - GIB), expected);
                        assert!(!policy.shared_unified_ceiling());
                    }
                }
            }
        }
        assert!(
            DeviceMemoryClass::Discrete.conservatism_rank()
                < DeviceMemoryClass::UnifiedDedicated.conservatism_rank()
        );
        assert!(
            DeviceMemoryClass::UnifiedDedicated.conservatism_rank()
                < DeviceMemoryClass::UnifiedShared.conservatism_rank()
        );
        assert_eq!(
            most_conservative_memory_class([
                DeviceMemoryClass::Discrete,
                DeviceMemoryClass::UnifiedShared,
                DeviceMemoryClass::UnifiedDedicated,
            ]),
            DeviceMemoryClass::UnifiedShared
        );
        assert_eq!(
            most_conservative_memory_class([
                DeviceMemoryClass::Discrete,
                DeviceMemoryClass::UnifiedDedicated,
            ]),
            DeviceMemoryClass::UnifiedDedicated
        );
        assert_eq!(most_conservative_memory_class([]), DeviceMemoryClass::Discrete);
        let (class, snap, budget) = ServingMemoryBudget::for_unified_host(
            None,
            Default::default(),
            [
                (
                    DeviceMemoryClass::Discrete,
                    MemorySnapshot {
                        free: 4 * GIB,
                        total: 8 * GIB,
                    },
                ),
                (
                    DeviceMemoryClass::UnifiedDedicated,
                    MemorySnapshot {
                        free: 15 * GIB,
                        total: 16 * GIB,
                    },
                ),
                (
                    DeviceMemoryClass::UnifiedShared,
                    MemorySnapshot {
                        free: 12 * GIB,
                        total: 14 * GIB,
                    },
                ),
            ],
        )
        .unwrap();
        assert_eq!(class, DeviceMemoryClass::UnifiedShared);
        assert_eq!(
            snap,
            MemorySnapshot {
                free: 12 * GIB,
                total: 14 * GIB,
            }
        );
        assert_eq!(budget.occupied, Some(6 * GIB));
        assert!(
            ServingMemoryBudget::for_unified_host(
                None,
                Default::default(),
                [(
                    DeviceMemoryClass::Discrete,
                    MemorySnapshot {
                        free: 8 * GIB,
                        total: 8 * GIB,
                    },
                )],
            )
            .is_none()
        );
    }

    #[test]
    fn desktop_budget_targets_half_installed_ram_within_the_free_memory_ceiling() {
        let shared = DeviceMemoryClass::UnifiedShared;
        for (installed, total, free, expected, next) in [
            (32, 16, 16, 16 * GIB * 4 / 5, None),
            (32, 17, 17, 17 * GIB * 4 / 5, None),
            (32, 22, 22, 16 * GIB, Some(75)),
            (32, 22, 21, 16 * GIB, Some(80)),
            (32, 22, 20, 16 * GIB, None),
            (32, 22, 19, 19 * GIB * 4 / 5, None),
            (32, 22, 0, 0, None),
            (128, 102, 102, 64 * GIB, Some(65)),
            (128, 102, 90, 64 * GIB, Some(75)),
            (128, 102, 80, 64 * GIB, None),
            (128, 128, 128, 64 * GIB, Some(55)),
            (128, 132, 80, 64 * GIB, None),
            (128, 32, 36, 32 * GIB * 4 / 5, None),
            (0, 16, 12, 6 * GIB, Some(55)),
        ] {
            let memory = MemorySnapshot { free: free * GIB, total: total * GIB };
            let device = DeviceCapability {
                architecture: [12, 1],
                memory_class: shared,
                memory,
                installed_ram_bytes: Some(installed * GIB),
                multi_processor_count: None,
            };
            let ceiling = SharedMemoryCeiling::default().for_devices(&[device]);
            let budget = |class, limit| {
                ServingMemoryBudget::for_snapshot(limit, class, memory, ceiling).occupied
            };
            assert_eq!(budget(shared, None), Some(expected));
            assert_eq!(ceiling.trials().next().and_then(|s| s.free_percent), next);
            assert_eq!(budget(DeviceMemoryClass::Discrete, None), None);
            assert_eq!(budget(DeviceMemoryClass::UnifiedDedicated, None), None);
            assert_eq!(budget(shared, Some(MemoryLimit::Greedy)), None);
            assert_eq!(budget(shared, Some(MemoryLimit::Fraction(0.5))), Some(memory.total / 2));
        }
    }

    #[test]
    fn resident_retry_respects_the_installed_target_and_live_free_ceiling() {
        let ceiling = SharedMemoryCeiling {
            installed_ram_bytes: Some(128 * GIB),
            initial_free_bytes: 100 * GIB,
            ..Default::default()
        };
        let mut trials = ceiling.trials();
        let step = trials.next().unwrap();
        assert_eq!(step.free_percent, Some(65));
        assert_eq!(step.occupied(100 * GIB), 65 * GIB);
        // Other applications can start between the deployment probe and context creation.
        assert_eq!(step.occupied(90 * GIB), 64 * GIB);
        assert_eq!(step.occupied(75 * GIB), 60 * GIB);
        assert_eq!(trials.map(|s| s.free_percent.unwrap()).collect::<Vec<_>>(), [70, 75, 80]);
    }

    #[test]
    fn resident_budget_uses_initial_host_free_memory_and_preserves_reserves() {
        let initial = MemorySnapshot { free: 100 * GIB, total: 128 * GIB };
        let shared = DeviceMemoryClass::UnifiedShared;
        let other = MemorySnapshot { free: 108 * GIB, ..initial };
        let trials = SharedMemoryCeiling {
            initial_free_bytes: initial.free,
            ..Default::default()
        }
        .trials();
        let mut caps = Vec::new();
        for step in trials {
            let resolve = |limit| {
                ServingMemoryBudget::for_unified_host(limit, step, [(shared, other), (shared, initial)])
                    .unwrap().2
            };
            let budget = resolve(None);
            caps.push(budget.occupied.unwrap());
            assert_eq!(budget.numeric, None);
            assert_eq!(resolve(Some(MemoryLimit::Fraction(0.5))).occupied, Some(64 * GIB));
            assert_eq!(resolve(Some(MemoryLimit::Greedy)).occupied, None);
            let live = MemorySnapshot { free: 30 * GIB, ..initial };
            let available = limited_budget(live, 70 * GIB, budget, GIB, true, GIB);
            if budget.occupied == Some(80 * GIB) {
                assert_eq!(available.unwrap(), 9 * GIB);
            }
        }
        assert_eq!(caps, [55, 60, 65, 70, 75, 80].map(|pct| pct * GIB));
    }

    #[test]
    fn automatic_concurrency_and_stage1_targets_reflect_three_device_classes() {
        // 1. Concurrency ceilings across the three classes and `--memory-limit` promotion.
        assert_eq!(
            automatic_concurrency_ceiling(DeviceMemoryClass::Discrete, None, 32),
            32
        );
        assert_eq!(
            automatic_concurrency_ceiling(DeviceMemoryClass::UnifiedDedicated, None, 32),
            8
        );
        assert_eq!(
            automatic_concurrency_ceiling(DeviceMemoryClass::UnifiedDedicated, None, 4),
            4
        );
        assert_eq!(
            automatic_concurrency_ceiling(DeviceMemoryClass::UnifiedShared, None, 32),
            4
        );
        assert_eq!(
            automatic_concurrency_ceiling(
                DeviceMemoryClass::UnifiedShared,
                Some(MemoryLimit::Greedy),
                32
            ),
            8
        );
        assert_eq!(
            automatic_concurrency_ceiling(
                DeviceMemoryClass::UnifiedShared,
                Some(MemoryLimit::Bytes(48 * GIB)),
                32
            ),
            8
        );

        // 2. Stage-1 context-before-concurrency gate stops at `PREFERRED_MIN_CONCURRENCY = 2`
        // unless explicit `KvCacheLimit::Tokens` was requested.
        assert!(enforces_context_before_concurrency(KvCacheLimit::Auto, 3));
        assert!(!enforces_context_before_concurrency(KvCacheLimit::Auto, 2));
        assert!(!enforces_context_before_concurrency(KvCacheLimit::Auto, 1));
        let tok = KvCacheLimit::Tokens(NonZeroU64::new(65_536).unwrap());
        assert!(enforces_context_before_concurrency(tok, 2));
        assert!(!enforces_context_before_concurrency(tok, 1));

        // 3. Stage-1 KV target curve: resident (`context + (active - 1) * 8 Ki + draft`) vs
        // `DEVICE_POOL` (`min(context, 128 Ki)` without explicit `--pool-vram-limit`).
        assert_eq!(
            automatic_stage1_kv_target_pages(
                KvCacheLimit::Auto,
                false,
                false,
                131_072,
                4,
                64,
                1,
                4 * 128,
                None,
                16_384,
            ),
            (131_072 + 3 * 8_192) / 64 + 4
        );
        assert_eq!(
            automatic_stage1_kv_target_pages(
                KvCacheLimit::Auto,
                true,
                false,
                262_144,
                4,
                64,
                1,
                4 * 128,
                None,
                16_384,
            ),
            131_072 / 64
        );
        assert_eq!(
            automatic_stage1_kv_target_pages(
                KvCacheLimit::Auto,
                true,
                true,
                262_144,
                4,
                64,
                1,
                4 * 128,
                None,
                16_384,
            ),
            4 * 128
        );
    }

    fn gpu(ord: i32, arch: [i32; 2], platform: Option<&'static str>, total_gib: u64, free_gib: u64) -> VisibleGpu {
        VisibleGpu {
            ordinal: ord,
            architecture: arch,
            platform,
            memory_class: DeviceMemoryClass::Discrete,
            total_bytes: total_gib * GIB,
            free_bytes: free_gib * GIB,
        }
    }

    fn spark(ord: i32, total_gib: u64, free_gib: u64) -> VisibleGpu {
        VisibleGpu {
            ordinal: ord,
            architecture: [12, 1],
            platform: Some("gb10"),
            memory_class: DeviceMemoryClass::UnifiedDedicated,
            total_bytes: total_gib * GIB,
            free_bytes: free_gib * GIB,
        }
    }

    fn cand(id: &str, tp: u32, arch: [i32; 2], resident: bool, min_gib: u64) -> DeploymentCandidate {
        DeploymentCandidate {
            id: id.into(),
            tensor_parallel: tp,
            architecture: arch,
            resident,
            shared_ceiling: Default::default(),
            min_per_gpu_bytes: min_gib * GIB,
        }
    }

    // -------------------------------------------------------------------------
    // 1. GPU, Deployment & TP Placement Matrix
    // -------------------------------------------------------------------------

    #[test]
    fn discrete_and_dedicated_unified_classes_preserve_full_device_budgets() {
        for (arch, memory_class) in [
            ([12, 1], DeviceMemoryClass::Discrete),
            ([12, 0], DeviceMemoryClass::Discrete),
            ([11, 0], DeviceMemoryClass::UnifiedDedicated),
            ([12, 1], DeviceMemoryClass::UnifiedDedicated),
        ] {
            let mut device = gpu(0, arch, None, 64, 56);
            device.memory_class = memory_class;
            let topology = GpuTopology {
                gpus: vec![device],
                ..Default::default()
            };
            let candidates = [cand("resident", 1, arch, true, 36)];
            for limit in [None, Some(MemoryLimit::Greedy)] {
                let choice = select_deployment_and_gpus(
                    &topology, &candidates, None, None, None, limit,
                ).unwrap();
                assert_eq!(choice.gpus, [0]);
            }
        }
    }

    #[test]
    fn shared_unified_placement_explains_the_ceiling_and_honors_greedy() {
        let candidates = [cand("resident", 1, [12, 1], true, 36)];
        for memory_class in [
            DeviceMemoryClass::UnifiedDedicated,
            DeviceMemoryClass::UnifiedShared,
        ] {
            let topology = GpuTopology {
                gpus: vec![VisibleGpu {
                    memory_class,
                    ..spark(0, 64, 56)
                }],
                ..Default::default()
            };
            for devices in [None, Some(&[0][..])] {
                let select = |limit| {
                    select_deployment_and_gpus(&topology, &candidates, devices, None, None, limit)
                };
                if memory_class == DeviceMemoryClass::UnifiedShared {
                    let error = select(None).unwrap_err();
                    assert!(error.to_string().contains("--memory-limit greedy"));
                } else {
                    assert_eq!(select(None).unwrap().gpus, [0]);
                }
                assert_eq!(select(Some(MemoryLimit::Greedy)).unwrap().gpus, [0]);
                let error = select(Some(MemoryLimit::Fraction(0.5))).unwrap_err();
                assert!(!error.to_string().contains("greedy"));
            }
        }
    }

    #[test]
    fn explicit_gpu_ceiling_hint_uses_free_memory_while_automatic_placement_reports_busy() {
        let topology = GpuTopology {
            gpus: vec![VisibleGpu {
                memory_class: DeviceMemoryClass::UnifiedShared,
                ..spark(0, 128, 100)
            }],
            ..Default::default()
        };
        let mut resident = cand("resident", 1, [12, 1], true, 78);
        resident.shared_ceiling = SharedMemoryCeiling { free_percent: Some(75), ..Default::default() };
        let select = |devices, limit| {
            select_deployment_and_gpus(&topology, std::slice::from_ref(&resident), devices, None, None, limit)
        };
        // 78 GiB fits 75% of total capacity but exceeds 75% of free memory.
        let error = select(Some(&[0]), None).unwrap_err();
        assert!(error.to_string().contains("--memory-limit greedy"));
        assert_eq!(select(Some(&[0]), Some(MemoryLimit::Greedy)).unwrap().gpus, [0]);
        assert!(matches!(
            select(None, None),
            Err(PlacementError::BusyCompatibleGpu { free_bytes, .. }) if free_bytes == 75 * GIB
        ));
    }

    #[test]
    fn skips_incompatible_display_gpu_at_ordinal_zero() {
        let topo = GpuTopology {
            gpus: vec![
                gpu(0, [7, 5], None, 8, 7),
                gpu(1, [12, 0], Some("gb202"), 96, 94),
            ],
            nvlink_pairs: vec![],
        };
        let cands = vec![cand("tp1-res", 1, [12, 0], true, 40)];
        let sel = select_deployment_and_gpus(&topo, &cands, None, None, None, None).unwrap();
        assert_eq!(sel.deployment_id, "tp1-res");
        assert_eq!(sel.gpus, vec![1]);
    }

    #[test]
    fn fails_closed_when_lower_ordinal_compatible_gpu_is_busy() {
        let topo = GpuTopology {
            gpus: vec![
                gpu(0, [12, 0], Some("gb202"), 96, 12), // busy!
                gpu(1, [12, 0], Some("gb202"), 96, 94),
            ],
            nvlink_pairs: vec![],
        };
        let cands = vec![cand("tp1-res", 1, [12, 0], true, 40)];
        let err = select_deployment_and_gpus(&topo, &cands, None, None, None, None).unwrap_err();
        assert!(matches!(err, PlacementError::BusyCompatibleGpu { ordinal: 0, .. }));
        assert!(err.to_string().contains("--gpus"));
    }

    #[test]
    fn explicit_gpus_can_target_idle_higher_ordinal_when_gpu_zero_is_busy() {
        let topo = GpuTopology {
            gpus: vec![
                gpu(0, [12, 0], Some("gb202"), 96, 12),
                gpu(1, [12, 0], Some("gb202"), 96, 94),
            ],
            nvlink_pairs: vec![],
        };
        let cands = vec![cand("tp1-res", 1, [12, 0], true, 40)];
        let sel = select_deployment_and_gpus(&topo, &cands, Some(&[1]), None, None, None).unwrap();
        assert_eq!(sel.gpus, vec![1]);
    }

    #[test]
    fn multi_tp_prefers_resident_before_offload_and_largest_feasible_tp() {
        let topo = GpuTopology {
            gpus: vec![
                gpu(0, [12, 0], Some("gb202"), 96, 94),
                gpu(1, [12, 0], Some("gb202"), 96, 94),
                gpu(2, [12, 0], Some("gb202"), 96, 94),
                gpu(3, [12, 0], Some("gb202"), 96, 94),
            ],
            nvlink_pairs: vec![],
        };
        let cands = vec![
            cand("tp1-offload", 1, [12, 0], false, 28),
            cand("tp1-res", 1, [12, 0], true, 60),
            cand("tp2-res", 2, [12, 0], true, 32),
            cand("tp4-offload", 4, [12, 0], false, 16),
        ];
        // Even on 4 GPUs, resident TP2 beats offloaded TP4 and beats resident TP1.
        let sel = select_deployment_and_gpus(&topo, &cands, None, None, None, None).unwrap();
        assert_eq!(sel.deployment_id, "tp2-res");
        assert_eq!(sel.tensor_parallel, 2);
        assert_eq!(sel.gpus, vec![0, 1]);
    }

    #[test]
    fn prefers_nvlink_clique_over_pcie_lower_ordinals_when_all_idle() {
        let topo = GpuTopology {
            gpus: vec![
                gpu(0, [12, 0], Some("gb202"), 96, 94),
                gpu(1, [12, 0], Some("gb202"), 96, 94),
                gpu(2, [12, 0], Some("gb202"), 96, 94),
                gpu(3, [12, 0], Some("gb202"), 96, 94),
            ],
            nvlink_pairs: vec![(2, 3)],
        };
        let cands = vec![cand("tp2-res", 2, [12, 0], true, 32)];
        let sel = select_deployment_and_gpus(&topo, &cands, None, None, None, None).unwrap();
        assert_eq!(sel.gpus, vec![2, 3]);
        assert!(sel.used_nvlink_clique);
    }

    #[test]
    fn tight_memory_limit_falls_through_from_resident_to_offloaded_deployment() {
        let topo = GpuTopology {
            gpus: vec![gpu(0, [12, 0], Some("gb202"), 96, 94)],
            nvlink_pairs: vec![],
        };
        let cands = vec![
            cand("tp1-res", 1, [12, 0], true, 64),
            cand("tp1-offload", 1, [12, 0], false, 28),
        ];
        let sel = select_deployment_and_gpus(
            &topo,
            &cands,
            None,
            None,
            None,
            Some(MemoryLimit::Bytes(40 * GIB)),
        )
        .unwrap();
        assert_eq!(sel.deployment_id, "tp1-offload");
    }

    #[test]
    fn memory_limit_allows_busy_gpu_when_free_still_covers_limit_and_model() {
        let topo = GpuTopology {
            gpus: vec![gpu(0, [12, 0], Some("gb202"), 96, 50)],
            nvlink_pairs: vec![],
        };
        let cands = vec![cand("tp1-res", 1, [12, 0], true, 35)];
        let sel = select_deployment_and_gpus(
            &topo,
            &cands,
            None,
            None,
            None,
            Some(MemoryLimit::Bytes(40 * GIB)),
        )
        .unwrap();
        assert_eq!(sel.gpus, vec![0]);
    }

    #[test]
    fn hub_hardware_skips_display_gpu_and_generates_tp_fallbacks() {
        let gpus = vec![
            gpu(0, [7, 5], None, 8, 8),
            gpu(1, [12, 0], Some("gb202"), 96, 94),
            gpu(2, [12, 0], Some("gb202"), 96, 94),
        ];
        let plan = plan_hub_hardware(&gpus, None).unwrap();
        assert_eq!(plan.platform, "gb202");
        assert_eq!(plan.compatible_gpu_count, 2);
        assert_eq!(
            hub_revision_fallbacks(plan.platform, plan.compatible_gpu_count),
            vec!["gb202-tp2", "gb202-tp1"]
        );
    }

    #[test]
    fn hub_hardware_rejects_mixed_supported_platforms_without_disambiguator() {
        let gpus = vec![
            gpu(0, [12, 0], Some("gb202"), 96, 94),
            gpu(1, [12, 1], Some("gb10"), 128, 120),
        ];
        let err = plan_hub_hardware(&gpus, None).unwrap_err();
        assert!(err.contains("multiple platforms"));
    }

    #[test]
    fn hub_tp_selection_picks_widest_fitting_tp_without_flags() {
        assert_eq!(select_hub_tp_sizes(&[1, 2, 4], 2, &[]).unwrap(), vec![2]);
        assert_eq!(select_hub_tp_sizes(&[1, 2, 4], 8, &[]).unwrap(), vec![4]);
        assert_eq!(select_hub_tp_sizes(&[2], 0, &[]).unwrap(), vec![2]); // sole TP works headless
        assert!(select_hub_tp_sizes(&[2, 4], 1, &[]).is_err());
    }

    // -------------------------------------------------------------------------
    // 2. KvCacheLimit::Auto across Discrete, UnifiedDedicated, and UnifiedShared
    // -------------------------------------------------------------------------

    #[test]
    fn kv_limit_auto_is_uncapped_on_dedicated_unified_and_bounded_on_shared_unified() {
        // Dedicated unified host (for example Linux DGX Spark): `Auto` -> `Uncapped` (`memory`).
        let dedicated = resolve_kv_cache_limit(
            KvCacheLimit::Auto,
            false,
            DeviceMemoryClass::UnifiedDedicated,
            None,
            131_072,
            8,
            64,
            1,
        )
        .unwrap();
        assert_eq!(
            dedicated,
            ResolvedKvLimit::Uncapped {
                minimum_pages: 8 * (8_192 / 64),
            }
        );
        assert_eq!(
            effective_kv_limit_label(
                KvCacheLimit::Auto,
                DeviceMemoryClass::UnifiedDedicated,
                None
            ),
            "memory"
        );

        // Shared unified workstation without `--memory-limit`: `Auto` -> `context + (C - 1) * 32 Ki + draft`.
        let shared = resolve_kv_cache_limit(
            KvCacheLimit::Auto,
            false,
            DeviceMemoryClass::UnifiedShared,
            None,
            131_072,
            4,
            64,
            1,
        )
        .unwrap();
        assert_eq!(
            shared,
            ResolvedKvLimit::Capped {
                minimum_pages: 4 * (8_192 / 64),
                maximum_pages: (131_072 + 3 * 32_768) / 64 + 4,
                from_unified_auto: true,
            }
        );
        assert_eq!(
            effective_kv_limit_label(KvCacheLimit::Auto, DeviceMemoryClass::UnifiedShared, None),
            "shared"
        );

        // `--memory-limit greedy` and numeric `--memory-limit` promote `UnifiedShared` to `UnifiedDedicated` (`Uncapped`).
        for limit in [
            Some(MemoryLimit::Greedy),
            Some(MemoryLimit::Bytes(48 * GIB)),
        ] {
            let promoted = resolve_kv_cache_limit(
                KvCacheLimit::Auto,
                false,
                DeviceMemoryClass::UnifiedShared,
                limit,
                131_072,
                8,
                64,
                1,
            )
            .unwrap();
            assert_eq!(
                promoted,
                ResolvedKvLimit::Uncapped {
                    minimum_pages: 8 * (8_192 / 64),
                }
            );
            assert_eq!(
                effective_kv_limit_label(
                    KvCacheLimit::Auto,
                    DeviceMemoryClass::UnifiedShared,
                    limit
                ),
                "memory"
            );
        }
    }

    #[test]
    fn kv_limit_auto_clamps_shared_floor_and_extra_slot_tokens_when_context_is_shorter() {
        let resolved = resolve_kv_cache_limit(
            KvCacheLimit::Auto,
            false,
            DeviceMemoryClass::UnifiedShared,
            None,
            4_096,
            4,
            64,
            0,
        )
        .unwrap();
        assert_eq!(
            resolved,
            ResolvedKvLimit::Capped {
                minimum_pages: 4 * (4_096 / 64),
                maximum_pages: 4 * (4_096 / 64),
                from_unified_auto: true,
            }
        );
    }

    #[test]
    fn kv_limit_auto_is_uncapped_memory_mode_on_discrete_gpus() {
        let resolved = resolve_kv_cache_limit(
            KvCacheLimit::Auto,
            false,
            DeviceMemoryClass::Discrete,
            None,
            131_072,
            8,
            64,
            1,
        )
        .unwrap();
        assert_eq!(
            resolved,
            ResolvedKvLimit::Uncapped {
                minimum_pages: 8 * (8_192 / 64),
            }
        );
    }

    #[test]
    fn kv_limit_auto_noops_on_zero_kv_diffusion_cores_while_explicit_rejects() {
        assert_eq!(
            resolve_kv_cache_limit(
                KvCacheLimit::Auto,
                true,
                DeviceMemoryClass::Discrete,
                None,
                0,
                1,
                0,
                0,
            )
            .unwrap(),
            ResolvedKvLimit::ZeroKvNoop
        );
        assert!(
            resolve_kv_cache_limit(
                KvCacheLimit::Context,
                true,
                DeviceMemoryClass::Discrete,
                None,
                0,
                1,
                0,
                0,
            )
            .is_err()
        );
        assert!(
            resolve_kv_cache_limit(
                KvCacheLimit::Memory,
                true,
                DeviceMemoryClass::Discrete,
                None,
                0,
                1,
                0,
                0,
            )
            .is_err()
        );
    }

    // -------------------------------------------------------------------------
    // 3. Guarded KvCacheExtend::Auto & Discrete Host-RAM Waterfall
    // -------------------------------------------------------------------------

    #[test]
    fn discrete_auto_kv_extend_is_zero_cost_when_vram_meets_floor_preserving_host_pool() {
        let floor = discrete_auto_kv_floor_pages(131_072, 64, 1, 4, None, 16_384);
        assert_eq!(floor, 131_072 / 64 + 4);
        let plan = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 128 * GIB,
            host_ram_total: 128 * GIB,
            apply_host_reserve: true,
            wddm_non_local_budget: Some(64 * GIB),
            fixed_mapped_host: 1 * GIB,
            local_ranks: 1,
            vram_kv_pages: floor + 500, // VRAM already beats floor!
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: floor,
            spillable_bytes_per_page_per_rank: 4 * MIB,
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 50 * GIB,
            embedding: EmbeddingProfile {
                has_tables: true,
                has_scale_planes: true,
                has_prefetch_mailboxes: true,
                weight_bytes: 12 * GIB,
                scale_bytes: 512 * MIB,
                smallest_table_weight_bytes: 2 * GIB,
                staging_and_queue_bytes: 64 * MIB,
            },
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        assert!(!plan.kv_extend_active);
        assert_eq!(plan.kv_extend_host_bytes, 0);
        // HOST_POOL keeps 100% of WDDM non-local budget (64 - 1 = 63 GiB), not halved.
        assert_eq!(plan.async_host_pool_budget_bytes, 63 * GIB);
        // Embeddings fit in remaining general host RAM -> promoted to Ram.
        assert_eq!(plan.embedding.storage, Storage::Ram);
    }

    #[test]
    fn discrete_auto_kv_extend_spills_only_missing_floor_ahead_of_host_pool_and_embeddings() {
        let floor = discrete_auto_kv_floor_pages(262_144, 64, 0, 4, None, 16_384); // 4096 pages
        let plan = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 64 * GIB,
            host_ram_total: 64 * GIB,
            apply_host_reserve: true,
            wddm_non_local_budget: Some(32 * GIB),
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: 1_024, // 64K tokens in VRAM; missing 3072 pages to reach 256K floor
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: floor,
            spillable_bytes_per_page_per_rank: 4 * MIB, // 3072 * 4 MiB = 12 GiB
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 24 * GIB,
            embedding: EmbeddingProfile {
                has_tables: true,
                has_scale_planes: true,
                has_prefetch_mailboxes: true,
                weight_bytes: 32 * GIB,
                scale_bytes: 512 * MIB,
                smallest_table_weight_bytes: 8 * GIB,
                staging_and_queue_bytes: 64 * MIB,
            },
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        assert!(plan.kv_extend_active);
        assert_eq!(plan.kv_extend_host_bytes, 12 * GIB);
        assert_eq!(plan.kv_extend_target_pages, floor);
        // WDDM 32 GiB - 12 GiB KV spill = 20 GiB left for HOST_POOL.
        assert_eq!(plan.async_host_pool_budget_bytes, 20 * GIB);
        // Remaining general RAM above 12 GiB KV + 20 GiB HOST_POOL fits >= 8 GiB smallest table
        // but < 32.5 GiB full RAM -> Disk with whole-table promotion budget.
        assert_eq!(plan.embedding.storage, Storage::Disk);
        assert!(plan.embedding.cache_bytes >= 8 * GIB && plan.embedding.cache_bytes < 32 * GIB);
    }

    #[test]
    fn discrete_ram_and_tokens_extend_reserve_ahead_of_host_pool_and_embeddings() {
        let base = DiscreteHostMemoryRequest {
            host_ram_free: 64 * GIB,
            host_ram_total: 64 * GIB,
            apply_host_reserve: false,
            wddm_non_local_budget: None,
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: 1_024,
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: 2_048,
            spillable_bytes_per_page_per_rank: 4 * MIB,
            kv_extend_mode: KvCacheExtend::Ram,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 40 * GIB,
            embedding: EmbeddingProfile {
                has_tables: true,
                has_scale_planes: true,
                has_prefetch_mailboxes: true,
                weight_bytes: 20 * GIB,
                scale_bytes: 512 * MIB,
                smallest_table_weight_bytes: 4 * GIB,
                staging_and_queue_bytes: 64 * MIB,
            },
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        };
        // Explicit `Ram` with HOST_POOL splits 50/50 ahead of HOST_POOL (32 GiB each).
        let ram_pooled = plan_discrete_host_memory(base);
        assert!(ram_pooled.kv_extend_active);
        assert_eq!(ram_pooled.async_host_pool_budget_bytes, 32 * GIB);
        assert_eq!(ram_pooled.kv_extend_host_bytes, 32 * GIB);
        assert_eq!(ram_pooled.embedding.storage, Storage::Disk);
        assert_eq!(ram_pooled.embedding.cache_bytes, 0);

        // Explicit `Ram` without HOST_POOL claims remaining pinned RAM up to `kv_max_pages`.
        let ram_dense = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            async_host_pool_wanted_bytes: 0,
            ..base
        });
        assert!(ram_dense.kv_extend_active);
        assert_eq!(ram_dense.kv_extend_host_bytes, (16_384 - 1_024) * 4 * MIB);
        assert_eq!(ram_dense.kv_extend_target_pages, 16_384);

        // Explicit `Tokens(262_144)` (4096 pages; 3072 host pages = 12 GiB) reserves 12 GiB ahead
        // of HOST_POOL and embeddings.
        let tokens_plan = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            kv_extend_mode: KvCacheExtend::Tokens(NonZeroU64::new(262_144).unwrap()),
            ..base
        });
        assert!(tokens_plan.kv_extend_active);
        assert_eq!(tokens_plan.kv_extend_host_bytes, 12 * GIB);
        assert_eq!(tokens_plan.kv_extend_target_pages, 4_096);
        assert_eq!(tokens_plan.async_host_pool_budget_bytes, 52 * GIB);
        // 64 GiB - 12 GiB KV - 40 GiB HOST_POOL = 12 GiB left for embeddings -> Disk with promotion budget (not Ram).
        assert_eq!(tokens_plan.embedding.storage, Storage::Disk);
        assert!(
            tokens_plan.embedding.cache_bytes >= 4 * GIB
                && tokens_plan.embedding.cache_bytes <= 12 * GIB
        );
    }

    // -------------------------------------------------------------------------
    // 4. Unified-Memory Waterfall (DGX Spark / RTX Spark N1X)
    // -------------------------------------------------------------------------

    #[test]
    fn unified_memory_gives_kv_strict_priority_before_promoting_embeddings() {
        let emb = EmbeddingProfile {
            has_tables: true,
            has_scale_planes: true,
            has_prefetch_mailboxes: true,
            weight_bytes: 12 * GIB,
            scale_bytes: 512 * MIB,
            smallest_table_weight_bytes: 3 * GIB,
            staging_and_queue_bytes: 64 * MIB,
        };
        let spark_mem = MemorySnapshot {
            free: 124 * GIB,
            total: 128 * GIB,
        };

        // Case 1: Ample surplus above concurrency*context KV -> promotes full Ram.
        let request = UnifiedMemoryRequest {
            shared_ceiling: Default::default(),
            memory_class: DeviceMemoryClass::UnifiedDedicated,
            memory: spark_mem,
            memory_limit: None,
            default_headroom: 64 * MIB,
            fixed_model_bytes: 30 * GIB,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: 24 * GIB,
            embedding: emb,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        };
        let ample = plan_unified_memory(request).unwrap();
        assert_eq!(ample.embedding.storage, Storage::Ram);
        let shared = UnifiedMemoryRequest {
            memory_class: DeviceMemoryClass::UnifiedShared,
            ..request
        };
        let capped = plan_unified_memory(shared).unwrap();
        assert_eq!(capped.budget_after_fixed, 32 * GIB);
        assert_eq!(capped.embedding.storage, Storage::Disk);
        let greedy = plan_unified_memory(UnifiedMemoryRequest {
            memory_limit: Some(MemoryLimit::Greedy),
            ..shared
        })
        .unwrap();
        assert_eq!(greedy.budget_after_fixed, ample.budget_after_fixed);
        assert_eq!(greedy.embedding.storage, Storage::Ram);

        // The automatic budget charges fixed weights before promotion.
        let tight_unlimited = plan_unified_memory(UnifiedMemoryRequest {
            shared_ceiling: Default::default(),
            memory_class: DeviceMemoryClass::UnifiedDedicated,
            memory: MemorySnapshot {
                free: 60 * GIB,
                total: 64 * GIB,
            },
            memory_limit: None,
            default_headroom: 64 * MIB,
            fixed_model_bytes: 40 * GIB,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: 12 * GIB,
            embedding: emb,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        assert_eq!(tight_unlimited.embedding.storage, Storage::Disk);

        // Case 2: Tight --memory-limit 80G leaves 8 GiB above 40 GiB weights + 32 GiB KV -> Disk with promotion budget!
        let promoted = plan_unified_memory(UnifiedMemoryRequest {
            shared_ceiling: Default::default(),
            memory_class: DeviceMemoryClass::UnifiedDedicated,
            memory: spark_mem,
            memory_limit: Some(MemoryLimit::Bytes(80 * GIB)),
            default_headroom: 64 * MIB,
            fixed_model_bytes: 40 * GIB,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: 32 * GIB,
            embedding: emb,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        assert_eq!(promoted.embedding.storage, Storage::Disk);
        assert!(promoted.embedding.cache_bytes >= 3 * GIB && promoted.embedding.cache_bytes <= 8 * GIB);
        assert!(promoted.embedding.defer_row_cache);

        // Case 3: Tight --memory-limit 74G leaves only 2 GiB (< 3 GiB table) -> Disk (capped, scales on disk)!
        let disk = plan_unified_memory(UnifiedMemoryRequest {
            shared_ceiling: Default::default(),
            memory_class: DeviceMemoryClass::UnifiedDedicated,
            memory: spark_mem,
            memory_limit: Some(MemoryLimit::Bytes(74 * GIB)),
            default_headroom: 64 * MIB,
            fixed_model_bytes: 40 * GIB,
            min_device_pool_bytes: 0,
            kv_concurrency_context_bytes: 32 * GIB,
            embedding: emb,
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        })
        .unwrap();
        assert_eq!(disk.embedding.storage, Storage::Disk);
        assert_eq!(disk.embedding.cache_bytes, 1 * GIB);
        assert!(!disk.embedding.resident_scales);
        assert!(disk.embedding.defer_row_cache);
    }

    // -------------------------------------------------------------------------
    // 5. Sleep/Wake & Diffusion Core Policy
    // -------------------------------------------------------------------------

    #[test]
    fn sleep_on_idle_implies_wake_on_request_unless_explicitly_disabled() {
        let implied = resolve_sleep_wake(
            Some(Duration::from_secs(300)),
            SettingSource::Cli,
            None,
            SettingSource::Default,
            false,
        )
        .unwrap();
        assert!(implied.wake_on_request);
        assert!(implied.warning.is_none());

        let opt_out = resolve_sleep_wake(
            Some(Duration::from_secs(300)),
            SettingSource::Cli,
            Some(false),
            SettingSource::Cli,
            false,
        )
        .unwrap();
        assert!(!opt_out.wake_on_request);
    }

    #[test]
    fn diffusion_core_resolves_sleep_and_wake_identically_to_text_cores() {
        let idle = Some(Duration::from_secs(300));
        let from_config = resolve_sleep_wake(
            idle,
            SettingSource::Config,
            None,
            SettingSource::Default,
            true,
        )
        .unwrap();
        assert_eq!(from_config.sleep_on_idle, idle);
        assert!(from_config.wake_on_request);
        assert!(from_config.warning.is_none());

        let from_cli = resolve_sleep_wake(
            idle,
            SettingSource::Cli,
            None,
            SettingSource::Default,
            true,
        )
        .unwrap();
        assert_eq!(from_cli.sleep_on_idle, idle);
        assert!(from_cli.wake_on_request);
        assert!(from_cli.warning.is_none());

        let opt_out = resolve_sleep_wake(
            idle,
            SettingSource::Cli,
            Some(false),
            SettingSource::Cli,
            true,
        )
        .unwrap();
        assert_eq!(opt_out.sleep_on_idle, idle);
        assert!(!opt_out.wake_on_request);
        assert!(opt_out.warning.is_none());

        let wake_only = resolve_sleep_wake(
            None,
            SettingSource::Default,
            Some(true),
            SettingSource::Cli,
            true,
        )
        .unwrap();
        assert_eq!(wake_only.sleep_on_idle, None);
        assert!(wake_only.wake_on_request);
        assert!(wake_only.warning.is_none());
    }

    // -------------------------------------------------------------------------
    // 6. Multi-Host RoCE Topology Inference & Auto-Orbit Targeting
    // -------------------------------------------------------------------------

    #[test]
    fn roce_inference_auto_selects_ring_proxy_for_closed_ring_collectives() {
        let full_mesh = vec![vec![true; 4]; 4];
        let shape = infer_roce_shape(4, true, None, &full_mesh, true, true).unwrap();
        assert_eq!(shape, Shape::Ring);
        // Explicit conflicting hairpin ring fails clearly.
        assert!(
            infer_roce_shape(4, true, Some(Shape::HairpinRing), &full_mesh, true, true).is_err()
        );
    }

    #[test]
    fn roce_inference_distinguishes_mesh_hairpin_ring_proxy_ring_and_chain() {
        // 4-node full mesh
        let mesh = vec![vec![true; 4]; 4];
        assert_eq!(
            infer_roce_shape(4, false, None, &mesh, true, true).unwrap(),
            Shape::Mesh
        );

        // 4-node closed ring: hairpin only when HairpinRing itself is capable (not merely HairpinChain)
        let mut ring4 = vec![vec![false; 4]; 4];
        for r in 0..4 {
            ring4[r][(r + 1) % 4] = true;
            ring4[(r + 1) % 4][r] = true;
        }
        assert_eq!(
            infer_roce_shape(4, false, None, &ring4, true, false).unwrap(),
            Shape::HairpinRing
        );
        assert_eq!(
            infer_roce_shape(4, false, None, &ring4, false, true).unwrap(),
            Shape::Ring
        );

        // 6-node closed ring: world > 4 forces CPU proxy even if NIC supports hairpin
        let mut ring6 = vec![vec![false; 6]; 6];
        for r in 0..6 {
            ring6[r][(r + 1) % 6] = true;
            ring6[(r + 1) % 6][r] = true;
        }
        assert_eq!(
            infer_roce_shape(6, false, None, &ring6, true, true).unwrap(),
            Shape::Ring
        );

        // 4-node open chain: hairpin only when HairpinChain is capable
        let mut chain4 = vec![vec![false; 4]; 4];
        for r in 0..3 {
            chain4[r][r + 1] = true;
            chain4[r + 1][r] = true;
        }
        assert_eq!(
            infer_roce_shape(4, false, None, &chain4, false, true).unwrap(),
            Shape::HairpinChain
        );
        assert_eq!(
            infer_roce_shape(4, false, None, &chain4, true, false).unwrap(),
            Shape::Chain
        );
    }

    #[test]
    fn roce_rail_policy_adapts_abi16_natively_and_folds_legacy_mesh_only() {
        let all_shapes = [
            Shape::Mesh,
            Shape::Ring,
            Shape::Chain,
            Shape::HairpinRing,
            Shape::HairpinChain,
        ];
        // ABI 16 adapts natively to 1 or 2 physical rails on every topology, ignoring any legacy probe.
        for shape in all_shapes {
            for physical in [1usize, 2usize] {
                for probe in [
                    LegacyRoceRailProbe::NoCandidateKernel,
                    LegacyRoceRailProbe::Detected(1),
                    LegacyRoceRailProbe::Detected(2),
                    LegacyRoceRailProbe::Failed("ignored on ABI 16".into()),
                ] {
                    let plan = resolve_roce_rails(RoceSeqAbi::V16U64, &probe, shape, physical)
                        .expect("ABI 16 must adapt to any valid physical rail count and shape");
                    assert_eq!(
                        plan,
                        RoceRailPlan {
                            core_rails: physical,
                            physical_rails: physical,
                            folded_shared_hca: false,
                        }
                    );
                }
            }
        }

        // Legacy ABI 14 and 15: 2-rail core on 1-rail mesh folds onto shared HCA; non-mesh fails.
        for seq_abi in [RoceSeqAbi::V14U32, RoceSeqAbi::V15U64] {
            assert_eq!(
                resolve_roce_rails(seq_abi, &LegacyRoceRailProbe::Detected(2), Shape::Mesh, 1)
                    .unwrap(),
                RoceRailPlan {
                    core_rails: 2,
                    physical_rails: 1,
                    folded_shared_hca: true,
                }
            );
            for non_mesh in [
                Shape::Ring,
                Shape::Chain,
                Shape::HairpinRing,
                Shape::HairpinChain,
            ] {
                let err =
                    resolve_roce_rails(seq_abi, &LegacyRoceRailProbe::Detected(2), non_mesh, 1)
                        .expect_err("legacy 2-rail core on 1-rail non-mesh must fail");
                assert!(err.contains("mesh topology"), "{non_mesh:?}: {err}");
            }
            // Legacy 1-rail core on 2-rail fabric uses 1 rail without folding on every shape.
            for shape in all_shapes {
                assert_eq!(
                    resolve_roce_rails(seq_abi, &LegacyRoceRailProbe::Detected(1), shape, 2)
                        .unwrap(),
                    RoceRailPlan {
                        core_rails: 1,
                        physical_rails: 2,
                        folded_shared_hca: false,
                    }
                );
                // Matching counts and NoCandidateKernel use physical rails without folding;
                // probe execution/decode failures fail closed across every topology and rail count.
                for physical in [1usize, 2usize] {
                    assert_eq!(
                        resolve_roce_rails(
                            seq_abi,
                            &LegacyRoceRailProbe::Detected(physical),
                            shape,
                            physical
                        )
                        .unwrap(),
                        RoceRailPlan {
                            core_rails: physical,
                            physical_rails: physical,
                            folded_shared_hca: false,
                        }
                    );
                    assert_eq!(
                        resolve_roce_rails(
                            seq_abi,
                            &LegacyRoceRailProbe::NoCandidateKernel,
                            shape,
                            physical
                        )
                        .unwrap(),
                        RoceRailPlan {
                            core_rails: physical,
                            physical_rails: physical,
                            folded_shared_hca: false,
                        }
                    );
                    let err = resolve_roce_rails(
                        seq_abi,
                        &LegacyRoceRailProbe::Failed("err_seq=0, err_hca=0".into()),
                        shape,
                        physical,
                    )
                    .expect_err("legacy probe failure must fail closed");
                    assert!(err.contains("err_seq=0, err_hca=0"), "{shape:?}: {err}");
                }
            }
            // Out-of-range counts are rejected.
            assert!(
                resolve_roce_rails(seq_abi, &LegacyRoceRailProbe::Detected(0), Shape::Mesh, 1)
                    .is_err()
            );
            assert!(
                resolve_roce_rails(seq_abi, &LegacyRoceRailProbe::Detected(3), Shape::Mesh, 2)
                    .is_err()
            );
            assert!(
                resolve_roce_rails(
                    seq_abi,
                    &LegacyRoceRailProbe::NoCandidateKernel,
                    Shape::Mesh,
                    0
                )
                .is_err()
            );
            assert!(
                resolve_roce_rails(
                    seq_abi,
                    &LegacyRoceRailProbe::NoCandidateKernel,
                    Shape::Mesh,
                    3
                )
                .is_err()
            );
        }
    }

    #[test]
    fn auto_orbit_selects_sole_matching_cluster_reanchors_non_rank0_and_rejects_ambiguous() {
        let local = vec!["spark1".into()];
        let c1 = SavedCluster {
            name: "sparks4".into(),
            nodes: vec![
                "spark1".into(),
                "spark2".into(),
                "spark3".into(),
                "spark4".into(),
            ],
        };
        let c2 = SavedCluster {
            name: "sparks4-alt".into(),
            nodes: vec![
                "spark1".into(),
                "spark4".into(),
                "spark3".into(),
                "spark2".into(),
            ],
        };
        let (cluster, peers) = select_auto_orbit_peers(4, &local, &[c1.clone()], &[]).unwrap();
        assert_eq!(cluster.as_deref(), Some("sparks4"));
        assert_eq!(peers, vec!["spark2", "spark3", "spark4"]);

        let err = select_auto_orbit_peers(4, &local, &[c1.clone(), c2.clone()], &[]).unwrap_err();
        assert!(err.contains("multiple saved Orbit clusters"));

        // Non-rank-0 launch from terminal node reverses order (preserving chain and ring edges).
        let (cluster_end, peers_end) =
            select_auto_orbit_peers(4, &["spark4".into()], &[c1.clone()], &[]).unwrap();
        assert_eq!(cluster_end.as_deref(), Some("sparks4"));
        assert_eq!(peers_end, vec!["spark3", "spark2", "spark1"]);

        // Non-rank-0 launch from interior node cyclically rotates.
        let (cluster_mid, peers_mid) =
            select_auto_orbit_peers(4, &["spark2".into()], &[c1.clone()], &[]).unwrap();
        assert_eq!(cluster_mid.as_deref(), Some("sparks4"));
        assert_eq!(peers_mid, vec!["spark3", "spark4", "spark1"]);

        // Ambiguous non-rank-0 match across two clusters is rejected.
        let err_non_zero =
            select_auto_orbit_peers(4, &["spark3".into()], &[c1, c2], &[]).unwrap_err();
        assert!(err_non_zero.contains("multiple saved Orbit clusters"));
    }

    // -------------------------------------------------------------------------
    // 7. Offline Hub Fallback & Retired Orbit Flag Stripping
    // -------------------------------------------------------------------------

    #[test]
    fn hub_refresh_serves_cached_only_on_network_unreachable() {
        assert_eq!(
            classify_hub_refresh_failure(HubRefreshFailureKind::NetworkUnreachable),
            HubRefreshDisposition::ServeCachedWithWarning
        );
        assert_eq!(
            classify_hub_refresh_failure(HubRefreshFailureKind::HttpStatus(403)),
            HubRefreshDisposition::FailClosed
        );
        assert_eq!(
            classify_hub_refresh_failure(HubRefreshFailureKind::HttpStatus(404)),
            HubRefreshDisposition::FailClosed
        );
        assert_eq!(
            classify_hub_refresh_failure(HubRefreshFailureKind::TrustOrRevocation),
            HubRefreshDisposition::FailClosed
        );
    }

    #[test]
    fn strip_retired_cli_flags_removes_both_value_and_equals_forms() {
        let saved: Vec<String> = [
            "--scheduler-policy",
            "interactive",
            "--scheduler-terminal-value",
            "512",
            "--scheduler-prefill-tail-merge=true",
            "--mtp-adaptive-verification-alpha",
            "8:0.8,16:0.55",
            "--plan-memory",
            "--memory-limit=40G",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        let (cleaned, dropped) = strip_retired_cli_flags(&saved);
        assert_eq!(
            cleaned,
            vec!["--scheduler-policy", "interactive", "--memory-limit=40G"]
        );
        assert_eq!(
            dropped,
            vec![
                "--scheduler-terminal-value",
                "--scheduler-prefill-tail-merge",
                "--mtp-adaptive-verification-alpha",
                "--plan-memory",
            ]
        );
    }

    #[test]
    fn tokens_explicit_kv_limit_is_preserved_verbatim() {
        let resolved = resolve_kv_cache_limit(
            KvCacheLimit::Tokens(NonZeroU64::new(65_536).unwrap()),
            false,
            DeviceMemoryClass::UnifiedShared,
            None,
            131_072,
            4,
            64,
            1,
        )
        .unwrap();
        assert_eq!(
            resolved,
            ResolvedKvLimit::Capped {
                minimum_pages: 4 * 2,
                maximum_pages: 65_536 / 64,
                from_unified_auto: false,
            }
        );
    }

    #[test]
    fn spark_64gib_shared_unified_caps_concurrency_and_kv_safely() {
        let _ = spark(0, 64, 60);
        let capped_active =
            automatic_concurrency_ceiling(DeviceMemoryClass::UnifiedShared, None, 16);
        assert_eq!(capped_active, 4);
        let resolved = resolve_kv_cache_limit(
            KvCacheLimit::Auto,
            false,
            DeviceMemoryClass::UnifiedShared,
            None,
            131_072,
            capped_active,
            64,
            0,
        )
        .unwrap();
        assert_eq!(
            resolved,
            ResolvedKvLimit::Capped {
                minimum_pages: 4 * 128,
                maximum_pages: (131_072 + 3 * 32_768) / 64,
                from_unified_auto: true,
            }
        );
    }

    #[test]
    fn discrete_auto_kv_extend_respects_tight_memory_limit_and_off_opt_out() {
        // Explicit tight `--memory-limit` leaves VRAM below the 128K floor (1024 pages = 64K).
        // Under `Auto`, host-VMM KV spills just enough to hit the 128K floor (2048 pages).
        let base = DiscreteHostMemoryRequest {
            host_ram_free: 64 << 30,
            host_ram_total: 128 << 30,
            apply_host_reserve: true,
            wddm_non_local_budget: None,
            fixed_mapped_host: 2 << 30,
            local_ranks: 1,
            vram_kv_pages: 1_024,
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: discrete_auto_kv_floor_pages(131_072, 64, 0, 1, None, 16_384),
            spillable_bytes_per_page_per_rank: 1 << 20, // 1 MiB/page
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 8 << 30,
            embedding: EmbeddingProfile::default(),
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        };
        let auto_plan = plan_discrete_host_memory(base);
        assert!(auto_plan.kv_extend_active);
        assert_eq!(auto_plan.kv_extend_target_pages, 2_048);
        assert_eq!(auto_plan.kv_extend_host_bytes, 1 << 30);
        assert!(auto_plan.async_host_pool_budget_bytes >= 8 << 30);

        // `--kv-cache-extend off` disables host KV spill completely and leaves 1 GiB more host RAM for `HOST_POOL`.
        let off_plan = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            kv_extend_mode: KvCacheExtend::Off,
            ..base
        });
        assert!(!off_plan.kv_extend_active);
        assert_eq!(off_plan.kv_extend_host_bytes, 0);
        assert_eq!(
            off_plan.async_host_pool_budget_bytes,
            auto_plan.async_host_pool_budget_bytes + (1 << 30)
        );
    }

    #[test]
    fn auto_embedding_waterfall_covers_ram_promoted_disk_row_cache_and_zero_budget() {
        let profile = EmbeddingProfile {
            has_tables: true,
            has_scale_planes: true,
            has_prefetch_mailboxes: true,
            weight_bytes: 16 << 30,
            scale_bytes: 64 << 20,
            smallest_table_weight_bytes: 4 << 30,
            staging_and_queue_bytes: 64 << 20,
        };

        // 1. Ample free RAM -> full `Ram`.
        let full = resolve_auto_embedding_plan(profile, 32 << 30, false, None, None, None, false);
        assert_eq!(full.storage, Storage::Ram);
        assert_eq!(full.cache_bytes, 0);

        // 2. Partial RAM (10 GiB) -> `Disk` with promotion budget bounded within the budget.
        let promoted = resolve_auto_embedding_plan(profile, 10 << 30, false, None, None, None, false);
        assert_eq!(promoted.storage, Storage::Disk);
        assert!(promoted.cache_bytes >= 4 << 30 && promoted.cache_bytes <= 10 << 30);
        assert!(promoted.prefetch_enabled);

        // 3. Modest RAM (2 GiB, smaller than smallest 4 GiB table) -> `Disk` with bounded row cache.
        let disk = resolve_auto_embedding_plan(profile, 2 << 30, false, None, None, None, false);
        assert_eq!(disk.storage, Storage::Disk);
        assert!(disk.cache_bytes > 0 && disk.cache_bytes <= 2 << 30);

        // 4. Zero surplus RAM on unified memory -> `Disk` with zero row cache (no OOM).
        let zero = resolve_auto_embedding_plan(profile, 0, true, None, None, None, false);
        assert_eq!(zero.storage, Storage::Disk);
        assert_eq!(zero.cache_bytes, 0);
        assert!(!zero.resident_scales);
        assert!(!zero.prefetch_enabled);
    }

    #[test]
    fn mixed_display_plus_quad_gpus_picks_nvlink_clique_for_tp2_and_all_four_for_tp4() {
        // Ordinal 0 is an older SM8.6 display card; ordinals 1..=4 are SM12.0 GPUs with NVLink on (3,4).
        let topo = GpuTopology {
            gpus: vec![
                gpu(0, [8, 6], None, 12, 10),
                gpu(1, [12, 0], Some("gb202"), 32, 31),
                gpu(2, [12, 0], Some("gb202"), 32, 31),
                gpu(3, [12, 0], Some("gb202"), 32, 31),
                gpu(4, [12, 0], Some("gb202"), 32, 31),
            ],
            nvlink_pairs: vec![(3, 4)],
        };

        // TP2-only core selects the NVLink clique [3, 4], skipping display GPU 0 and PCIe (1,2).
        let tp2_only = vec![cand("sm120-tp2", 2, [12, 0], true, 20)];
        let sel_tp2 = select_deployment_and_gpus(&topo, &tp2_only, None, None, None, None).unwrap();
        assert_eq!(sel_tp2.gpus, vec![3, 4]);
        assert!(sel_tp2.used_nvlink_clique);

        // Multi-TP core [TP2, TP4] prefers largest feasible resident TP4 across all four SM12.0 GPUs.
        let multi = vec![
            cand("sm120-tp2", 2, [12, 0], true, 20),
            cand("sm120-tp4", 4, [12, 0], true, 12),
        ];
        let sel_tp4 = select_deployment_and_gpus(&topo, &multi, None, None, None, None).unwrap();
        assert_eq!(sel_tp4.deployment_id, "sm120-tp4");
        assert_eq!(sel_tp4.gpus, vec![1, 2, 3, 4]);
    }

    #[test]
    fn auto_orbit_falls_back_to_exact_paired_nodes_when_no_clusters_defined() {
        let local = vec!["spark-a".to_owned()];
        let paired = vec!["spark-a".to_owned(), "spark-b".to_owned()];
        let (cluster, peers) = select_auto_orbit_peers(2, &local, &[], &paired).unwrap();
        assert_eq!(cluster, None);
        assert_eq!(peers, vec!["spark-b".to_owned()]);

        // Extra paired node without a cluster definition is ambiguous -> errors.
        let three_paired = vec![
            "spark-a".to_owned(),
            "spark-b".to_owned(),
            "spark-c".to_owned(),
        ];
        assert!(select_auto_orbit_peers(2, &local, &[], &three_paired).is_err());
    }

    #[test]
    fn kv_limit_modes_cover_context_concurrency_memory_and_draft_pages() {
        // Explicit `Context`: ceiling = 1 * max_sequence_tokens / page_tokens + active * draft_pages.
        let ctx = resolve_kv_cache_limit(
            KvCacheLimit::Context,
            false,
            DeviceMemoryClass::Discrete,
            None,
            131_072,
            8,
            64,
            3,
        )
        .unwrap();
        assert_eq!(
            ctx,
            ResolvedKvLimit::Capped {
                minimum_pages: 8 * (1 + 3),
                maximum_pages: 131_072 / 64 + 8 * 3,
                from_unified_auto: false,
            }
        );

        // Explicit `Concurrency`: ceiling = active * max_sequence_tokens / page_tokens + active * draft_pages.
        let conc = resolve_kv_cache_limit(
            KvCacheLimit::Concurrency,
            false,
            DeviceMemoryClass::Discrete,
            None,
            131_072,
            4,
            128,
            2,
        )
        .unwrap();
        assert_eq!(
            conc,
            ResolvedKvLimit::Capped {
                minimum_pages: 4 * (1 + 2),
                maximum_pages: 4 * (131_072 / 128) + 4 * 2,
                from_unified_auto: false,
            }
        );

        // Explicit `Memory` on shared unified memory overrides `UnifiedShared` `Auto` cap.
        let mem = resolve_kv_cache_limit(
            KvCacheLimit::Memory,
            false,
            DeviceMemoryClass::UnifiedShared,
            None,
            131_072,
            4,
            64,
            1,
        )
        .unwrap();
        assert_eq!(
            mem,
            ResolvedKvLimit::Uncapped {
                minimum_pages: 4 * (8_192 / 64),
            }
        );
    }

    #[test]
    fn discrete_auto_kv_extend_preserves_half_host_pool_on_tight_pooled_hosts() {
        // Tight WDDM/pinned budget (6 GiB), missing KV floor requires 8 GiB, HOST_POOL wants 24 GiB.
        // Auto must protect 50% (3 GiB) for HOST_POOL rather than starving it to 0.
        let tight = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 16 * GIB,
            host_ram_total: 16 * GIB,
            apply_host_reserve: false,
            wddm_non_local_budget: Some(6 * GIB),
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: 1_024,
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: 3_072, // missing 2,048 pages * 4 MiB = 8 GiB > 6 GiB pinned
            spillable_bytes_per_page_per_rank: 4 * MIB,
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 24 * GIB,
            embedding: EmbeddingProfile::default(),
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        assert!(tight.kv_extend_active);
        assert_eq!(tight.async_host_pool_budget_bytes, 3 * GIB);
        assert_eq!(tight.kv_extend_host_bytes, 3 * GIB);
        assert_eq!(tight.kv_extend_target_pages, 1_024 + (3 * GIB) / (4 * MIB));

        // When HOST_POOL wants less than 50% (1 GiB), KV spill uses the remaining 5 GiB toward floor.
        let small_pool = plan_discrete_host_memory(DiscreteHostMemoryRequest {
            host_ram_free: 16 * GIB,
            host_ram_total: 16 * GIB,
            apply_host_reserve: false,
            wddm_non_local_budget: Some(6 * GIB),
            fixed_mapped_host: 0,
            local_ranks: 1,
            vram_kv_pages: 1_024,
            kv_max_pages: 16_384,
            page_width: 64,
            kv_floor_pages: 3_072,
            spillable_bytes_per_page_per_rank: 4 * MIB,
            kv_extend_mode: KvCacheExtend::Auto,
            host_vmm_supported: true,
            has_spillable_kv: true,
            async_host_pool_wanted_bytes: 1 * GIB,
            embedding: EmbeddingProfile::default(),
            explicit_embedding_storage: None,
            explicit_embedding_cache_bytes: None,
            explicit_resident_scales: None,
            no_embedding_prefetch: false,
        });
        assert!(small_pool.kv_extend_active);
        assert_eq!(small_pool.async_host_pool_budget_bytes, 3 * GIB);
        assert_eq!(small_pool.kv_extend_host_bytes, 5 * GIB);
    }

    #[test]
    fn auto_embedding_promotion_respects_explicit_resident_scales_in_scale_budget() {
        let profile = EmbeddingProfile {
            has_tables: true,
            has_scale_planes: true,
            has_prefetch_mailboxes: true,
            weight_bytes: 20 * GIB,
            scale_bytes: 2 * GIB,
            smallest_table_weight_bytes: 4 * GIB,
            staging_and_queue_bytes: 0,
        };

        // Unified memory + explicit resident_scales = Some(true) with 5 GiB budget:
        // deducting 2 GiB scale_bytes leaves 3 GiB < 4 GiB smallest table -> Disk capped at 1 GiB row cache.
        let unified_with_scales =
            resolve_auto_embedding_plan(profile, 5 * GIB, true, None, None, Some(true), false);
        assert_eq!(unified_with_scales.storage, Storage::Disk);
        assert!(unified_with_scales.resident_scales);
        assert_eq!(unified_with_scales.cache_bytes, 1 * GIB);

        // Unified memory + explicit resident_scales = Some(true) with 7 GiB budget:
        // deducting 2 GiB scale_bytes leaves 5 GiB >= 4 GiB -> Disk with 5 GiB promotion budget.
        let unified_promoted =
            resolve_auto_embedding_plan(profile, 7 * GIB, true, None, None, Some(true), false);
        assert_eq!(unified_promoted.storage, Storage::Disk);
        assert!(unified_promoted.resident_scales);
        assert_eq!(unified_promoted.cache_bytes, 5 * GIB);

        // Discrete memory + explicit resident_scales = Some(false) with 5 GiB budget:
        // scale_budget is 0, so full 5 GiB >= 4 GiB -> Disk with 5 GiB promotion budget and no resident scales.
        let discrete_no_scales =
            resolve_auto_embedding_plan(profile, 5 * GIB, false, None, None, Some(false), false);
        assert_eq!(discrete_no_scales.storage, Storage::Disk);
        assert!(!discrete_no_scales.resident_scales);
        assert_eq!(discrete_no_scales.cache_bytes, 5 * GIB);
    }
}
