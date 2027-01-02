/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Select serving graph variants without changing captured storage layouts.

use std::collections::{BTreeSet, HashMap, HashSet};

use serde_json::Value;

use super::format::{Core, invalid};
use crate::{Result, execution::REQUEST_LANES};

/// Verification policy selected from the captured MTP graph catalog.
#[derive(Debug, serde::Serialize)]
pub struct SpeculationPlan {
    pub enabled: bool,
    pub maximum_draft_tokens: usize,
    pub draft_tokens: usize,
    pub fixed_width: Option<usize>,
    pub widths: Vec<usize>,
    pub eligible_widths: BTreeSet<usize>,
    pub token_capacity: u64,
    pub selected_token_capacity: u64,
}

#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    pub kv_cache_limit: super::KvCacheLimit,
    /// Online KV cache extension beyond device VRAM via host-backed CUDA VMM.
    pub kv_cache_extend: super::KvCacheExtend,
    pub memory_limit: Option<super::MemoryLimit>,
    /// Callers should leave this at `Default::default()`. The runtime selects the
    /// shared-memory budget and the loader reads it from the authorized core.
    pub shared_ceiling: super::policy::SharedMemoryCeiling,
    /// Optional per-device budget for runtime-sized `Capacity::DEVICE_POOL` allocations.
    pub pool_vram_limit: Option<super::PoolMemoryLimit>,
    /// Optional per-host budget for `AsyncTransfer` pinned host RAM pools (`0` disables host pool).
    pub pool_ram_limit: Option<super::PoolMemoryLimit>,
    /// Auxiliary embedding-table storage; defaults to disk when absent.
    pub embedding_table_storage: Option<crate::engram::Storage>,
    /// Private Linux directory for sharing resident planes with replicas of the same core.
    pub embedding_table_share_directory: Option<std::path::PathBuf>,
    /// The share directory arrived from `[paths] embedding_table_share` in `config.toml`
    /// (host-wide, advisory): loads that cannot share — no embedding catalog, non-RAM storage,
    /// integrated GPUs, non-Linux hosts, an unopenable directory — fall back to private tables
    /// with a startup note instead of failing, so a provisioned host key never breaks unrelated
    /// models or per-invocation overrides. An explicit `--embedding-table-share-directory`
    /// keeps the fail-closed contract.
    pub embedding_table_share_from_config: bool,
    /// Per-host RAM budget for disk-backed embedding tables: complete tables promote to host RAM
    /// in ascending layer order while they fit, and remaining budget backs the disk row cache;
    /// zero disables, absent selects by memory topology.
    pub embedding_table_cache_bytes: Option<u64>,
    /// Keep original scale-plane bytes in host RAM while embedding weights remain on disk.
    /// When absent, enabled for disk tables on discrete GPUs.
    pub embedding_table_resident_scales: Option<bool>,
    /// Disable advisory host row-cache warming from graph-published lookahead mailboxes.
    pub no_embedding_table_prefetch: bool,
    /// Disk workers per table: four on Windows, one elsewhere. Share 128 slots and 8 MiB staging.
    pub embedding_table_workers: Option<usize>,
    pub max_concurrency: Option<usize>,
    pub mtp_draft_tokens: Option<usize>,
    /// Select one exact packed verification capacity per batch before proposal sampling.
    pub mtp_verification_token_budget: Option<usize>,
    /// Retain every captured packed verification capacity at or below this total-row ceiling.
    pub mtp_max_verification_token_budget: Option<usize>,
    pub adaptive_verification: Option<bool>,
    /// User-visible ordinals when the launcher renumbers CUDA devices.
    pub device_labels: Option<Vec<i32>>,
    pub prefix_cache: crate::offload::PrefixCacheOffload,
    /// Optional gated background D2H Copy Engine batch quantum in bytes (`1M..=16M`).
    /// When absent, defaults to `GATED_BACKGROUND_BATCH_BYTES` (4 MiB).
    pub prefix_cache_background_batch_bytes: Option<usize>,
    /// Drop vision encoder graphs and any allocations exclusively reachable from them.
    pub no_vision: bool,
    /// Drop prefill and mixed graphs whose prompt capacity exceeds this token ceiling.
    pub max_prefill_chunk: Option<usize>,
    /// For a core whose ranks run on separate hosts: the one rank this host loads.
    pub cluster_rank: Option<usize>,
    /// Execution priority hint for `model`, `copy`, `engram`, and `grammar_delivery` CUDA streams.
    pub stream_priority: crate::cuda::StreamPriority,
}

impl LoadOptions {
    /// Resolve the disk-reader default without treating it as an explicit storage override.
    pub fn embedding_workers(&self) -> usize {
        self.embedding_table_workers
            .unwrap_or(if cfg!(windows) { 4 } else { 1 })
    }

    pub(super) fn validate_embedding_resident_scales(
        &self,
        has_tables: bool,
        has_scale_planes: bool,
    ) -> Result<()> {
        if self.embedding_table_resident_scales == Some(true) {
            if !has_tables {
                return Err(invalid(
                    "resident embedding scales require an embedding table catalog",
                ));
            }
            if !has_scale_planes {
                return Err(invalid(
                    "resident embedding scales require an embedding table with a scale plane",
                ));
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn embedding_resident_scales(&self, has_scale_planes: bool, integrated: bool) -> bool {
        has_scale_planes
            && self.embedding_table_storage.unwrap_or_default() == crate::engram::Storage::Disk
            && self.embedding_table_resident_scales.unwrap_or(!integrated)
    }

    #[cfg(test)]
    pub(super) fn embedding_prefetch(&self, cache_bytes: u64) -> bool {
        cache_bytes != 0
            && self.embedding_table_storage.unwrap_or_default() == crate::engram::Storage::Disk
            && !self.no_embedding_table_prefetch
    }

    pub(super) fn embedding_cache_bytes(&self, has_tables: bool, integrated: bool) -> u64 {
        self.embedding_table_cache_bytes.unwrap_or_else(|| {
            if has_tables
                && self.embedding_table_storage.unwrap_or_default() == crate::engram::Storage::Disk
            {
                if integrated { 1 << 30 } else { 4 << 30 }
            } else {
                0
            }
        })
    }

    /// Configuration is advisory. An explicit shared directory must work on every rank.
    pub(super) fn embedding_share_requirement(&self, integrated: bool) -> Option<&'static str> {
        self.embedding_table_share_directory.as_ref()?;
        if !cfg!(target_os = "linux") {
            Some("shared resident embedding tables require Linux")
        } else if self.embedding_table_storage != Some(crate::engram::Storage::Ram) {
            Some("shared embedding tables require RAM table storage")
        } else if integrated {
            Some("shared resident embedding tables require discrete GPUs")
        } else {
            None
        }
    }

    pub(super) fn validate_prefill_chunk(&self, prefill_chunk_size: Option<u64>) -> Result<()> {
        if let super::KvCacheLimit::Tokens(tokens) = self.kv_cache_limit
            && let Some(chunk) = prefill_chunk_size
            && tokens.get() < chunk
        {
            return Err(invalid(format!(
                "KV limit of {tokens} tokens cannot hold one prepared prefill chunk of {chunk} tokens"
            )));
        }
        Ok(())
    }

    pub(super) fn validate_limits(&self) -> Result<()> {
        self.prefix_cache
            .validate_compression()
            .and_then(|()| self.prefix_cache.validate_topology(self.cluster_rank.is_some()))
            .map_err(|error| invalid(error.to_string()))?;
        if self.mtp_verification_token_budget.is_some()
            && self.mtp_max_verification_token_budget.is_some()
        {
            return Err(invalid(
                "exact and maximum verification token budgets are mutually exclusive",
            ));
        }
        if let Some(limit) = self.memory_limit {
            limit.validate()?;
        }
        if let Some(limit) = self.pool_vram_limit {
            limit.validate()?;
        }
        if let Some(limit) = self.pool_ram_limit {
            limit.validate()?;
        }
        if let Some(workers) = self.embedding_table_workers {
            if !matches!(workers, 1 | 2 | 4 | 8) {
                return Err(invalid("embedding table workers must be 1, 2, 4, or 8"));
            }
            if self.embedding_table_storage == Some(crate::engram::Storage::Ram) {
                return Err(invalid("embedding table workers require disk storage"));
            }
        }
        if self
            .embedding_table_cache_bytes
            .is_some_and(|bytes| bytes != 0)
            && self.embedding_table_storage == Some(crate::engram::Storage::Ram)
        {
            return Err(invalid("embedding row cache requires disk table storage"));
        }
        if self.embedding_table_resident_scales == Some(true)
            && self.embedding_table_storage == Some(crate::engram::Storage::Ram)
        {
            return Err(invalid(
                "resident embedding scales require disk table storage; RAM storage already retains all planes",
            ));
        }
        Ok(())
    }

    pub(super) fn active_slots(&self, prepared: usize) -> Result<usize> {
        let active = self.max_concurrency.unwrap_or(prepared);
        if !(1..=64).contains(&prepared) || active == 0 || active > prepared {
            return Err(invalid(format!(
                "runtime concurrency must be 1 through the captured maximum {prepared}"
            )));
        }
        Ok(active)
    }

    pub(super) fn speculation(
        &self,
        execution: &super::protobuf::wire::Execution,
        active: usize,
        config: &Value,
    ) -> Result<SpeculationPlan> {
        if self.mtp_verification_token_budget.is_some()
            && self.mtp_max_verification_token_budget.is_some()
        {
            return Err(invalid(
                "exact and maximum verification token budgets are mutually exclusive",
            ));
        }
        let raw_widths = config
            .get("speculative_widths")
            .map(|value| {
                value
                    .as_array()
                    .ok_or_else(|| invalid("speculative_widths must be an array"))?
                    .iter()
                    .map(|value| {
                        value
                            .as_u64()
                            .and_then(|n| usize::try_from(n).ok())
                            .ok_or_else(|| invalid("invalid speculative width"))
                    })
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?
            .unwrap_or_default();
        crate::scheduler::speculation::validate_widths(&raw_widths)?;
        let token_capacity = config
            .get("speculative_token_capacity")
            .and_then(Value::as_u64)
            .unwrap_or(0);
        if !raw_widths.is_empty() && token_capacity == 0 {
            return Err(invalid("speculative token capacity must be positive"));
        }
        let captured_fixed = config.get("speculative_fixed_width")
            .filter(|value| !value.is_null())
            .map(|value| value.as_u64().and_then(|width| usize::try_from(width).ok())
                .ok_or_else(|| invalid("speculative_fixed_width must be an integer or null")))
            .transpose()?;
        if captured_fixed.is_some_and(|width| !raw_widths.contains(&width)) {
            return Err(invalid("fixed verification width is outside the captured widths"));
        }
        if let Some(source) = config.get("speculative_proposal_source").and_then(Value::as_str)
            && !matches!(source, "" | "mtp" | "copy")
        {
            return Err(invalid("unknown speculative proposal source"));
        }
        let has_copy_graphs = execution.graphs.iter().any(|g| g.draft_source == 2);
        let widths = if has_copy_graphs {
            let mtp_widths: Vec<_> = raw_widths
                .iter()
                .copied()
                .filter(|width| {
                    execution.graphs.iter().any(|graph| {
                        graph.kind == "speculative"
                            && graph.draft_source == 1
                            && graph.token_capacity == *width as u64
                    })
                })
                .collect();
            if !mtp_widths.is_empty() {
                crate::scheduler::speculation::validate_widths(&mtp_widths)?;
            }
            mtp_widths
        } else {
            raw_widths
        };
        let captured_fixed = captured_fixed.filter(|width| widths.contains(width));
        let maximum = execution.graphs.iter()
            .filter(|g| g.kind == "speculative" && g.draft_source == 1)
            .filter_map(|g| g.draft_tokens).max().unwrap_or(0) as usize;
        let drafts = self.mtp_draft_tokens.unwrap_or(maximum);
        if drafts > maximum {
            return Err(invalid(format!("runtime MTP draft tokens must be 0 through the captured maximum {maximum}")));
        }
        if widths.is_empty() && self.adaptive_verification.is_some() {
            return Err(invalid("verification policy requires a core captured with speculation"));
        }
        let adaptive = self.adaptive_verification.unwrap_or(captured_fixed.is_none());
        let speculative_max_batch = execution
            .graphs
            .iter()
            .filter(|g| g.kind == "speculative" && g.draft_source == 1 && g.batch_capacity >= active as u64)
            .map(|g| g.batch_capacity)
            .min()
            .unwrap_or(active as u64);
        let eligible_widths: BTreeSet<_> = execution.graphs.iter().filter(|graph|
            graph.kind == "speculative" && graph.batch_capacity <= speculative_max_batch
                && graph.draft_source == 1 && graph.draft_tokens.is_some_and(|depth| depth <= drafts as u32)
                && widths.contains(&(graph.token_capacity as usize))
                && (graph.token_capacity == 1 || graph.packed_token_capacity <= token_capacity))
            .map(|graph| graph.token_capacity as usize).collect();
        let fixed = if adaptive || drafts == 0 || widths.is_empty() { None }
            else if let Some(width) = captured_fixed { Some(width) }
            else { Some(eligible_widths.iter().copied().filter(|width| *width > 1).max()
                .ok_or_else(|| invalid("no captured speculative width fits the requested draft depth"))?) };
        let enabled = drafts > 0 && fixed != Some(1) && !widths.is_empty();
        let fixed = enabled.then_some(fixed).flatten();
        if enabled && (eligible_widths.iter().all(|width| *width == 1)
            || fixed.is_some_and(|width| !eligible_widths.contains(&width))) {
            return Err(invalid("no captured speculative width fits the requested draft depth and fixed width"));
        }
        let verification_token_limit = self.mtp_verification_token_budget.or(self.mtp_max_verification_token_budget);
        if verification_token_limit.is_some_and(|budget| budget == 0 || !enabled || !adaptive) {
            return Err(invalid("verification token budget requires enabled adaptive speculation and a positive capacity"));
        }
        let selected_token_capacity = verification_token_limit.map_or(token_capacity, |budget| token_capacity.min(budget as u64));
        let widths: Vec<_> = widths.into_iter().filter(|_| enabled).collect();
        Ok(SpeculationPlan {
            enabled,
            maximum_draft_tokens: maximum,
            draft_tokens: drafts,
            fixed_width: fixed,
            widths,
            eligible_widths,
            token_capacity,
            selected_token_capacity,
        })
    }

    #[cfg(test)]
    pub(super) fn select(&self, cores: &mut [Core], config: &mut Value) -> Result<usize> {
        self.select_with_topology(cores, config, &[], None, self.cluster_rank.is_some())
    }

    pub(super) fn select_with_topology(
        &self,
        cores: &mut [Core],
        config: &mut Value,
        roce_pinned_addrs: &[Vec<u64>],
        peer_memory: Option<&mut Vec<super::protobuf::wire::PeerMemory>>,
        single_rank_cluster: bool,
    ) -> Result<usize> {
        self.validate_limits()?;
        let zero_kv = config.get("page_tokens").and_then(Value::as_u64) == Some(0);
        if zero_kv
            && (self.prefix_cache.enabled()
                || self.prefix_cache.compression != crate::offload::KvCompression::Off)
        {
            return Err(invalid(
                "prefix cache offload is not supported for models without a KV cache",
            ));
        }
        if zero_kv && self.kv_cache_limit != super::KvCacheLimit::Auto {
            return Err(invalid(
                "KV cache limits are not supported for models without a KV cache",
            ));
        }
        if cores.first().is_none_or(|core| core.execution.is_none()) {
            return Err(invalid("model core has no serving contract"));
        }
        let mut ranks = cores
            .iter_mut()
            .map(|core| {
                Ok(RankCatalog {
                    execution: core
                        .execution
                        .as_mut()
                        .ok_or_else(|| invalid("rank lacks serving contract"))?,
                    captured: core.graphs.iter().map(|graph| graph.name.as_str()).collect(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let GraphSelection {
            active,
            widths,
            fixed,
            selected_token_capacity,
            has_vision,
            prefill_chunk,
            storage_options_dropped_graph,
        } = self.select_execution_graphs(&mut ranks, config)?;
        let keep_codec_module = (self.prefix_cache.compression
            == crate::offload::KvCompression::Gpu)
            .then(|| codec_gpu_module(config))
            .flatten();
        for core in cores.iter_mut() {
            let Some(execution) = core.execution.as_ref() else {
                return Err(invalid("rank lacks serving contract"));
            };
            let selected: HashSet<_> = execution.graphs.iter().map(|g| g.name.as_str())
                .chain(execution.tuning_graphs.iter().map(|g| g.name.as_str()))
                .chain(execution.persistent_workers.iter().map(|w| w.graph.as_str()))
                .collect();
            core.graphs.retain(|g| selected.contains(g.name.as_str()));
            prune_kernels(core, keep_codec_module)?;
        }
        // Allocation pruning is opt-in: only a graph dropped by an option that exists to shed
        // storage enables it, so concurrency and speculation narrowing keep every allocation.
        if storage_options_dropped_graph {
            prune_allocations(
                cores,
                single_rank_cluster,
                roce_pinned_addrs,
                peer_memory,
            );
        }
        let selected_names: HashSet<String> = cores
            .first()
            .and_then(|c| c.execution.as_ref())
            .map(|exec| exec.graphs.iter().map(|g| g.name.clone()).collect())
            .unwrap_or_default();
        let object = config
            .as_object_mut()
            .ok_or_else(|| invalid("server configuration must be an object"))?;
        object.insert("max_active".into(), active.into());
        if let Some(chunk) = prefill_chunk {
            object.insert("prefill_chunk_size".into(), chunk.into());
        }
        if self.no_vision && has_vision {
            disable_vision_in_config(object)?;
        }
        if storage_options_dropped_graph && !selected_names.is_empty() {
            filter_model_contract_graphs(object, &selected_names)?;
        }
        object.insert("speculative_widths".into(), serde_json::json!(widths));
        object.insert("speculative_fixed_width".into(), serde_json::json!(fixed));
        if self.mtp_verification_token_budget.is_some() || self.mtp_max_verification_token_budget.is_some() {
            object.insert(
                "speculative_token_capacity".into(),
                selected_token_capacity.into(),
            );
        }
        object.remove("history_drafts");
        object.remove("speculative_proposal_source");
        Ok(active)
    }

    /// Narrow every rank's execution catalog in place to the graphs these options serve and
    /// validate the selected catalog. Loading and pre-load deployment sizing both call this, so a
    /// deployment judged compatible before loading selects the same graphs, prefill chunk, and
    /// speculation geometry as the loader. `config` is the serving contract and is only read.
    pub(super) fn select_execution_graphs(
        &self,
        ranks: &mut [RankCatalog<'_>],
        config: &Value,
    ) -> Result<GraphSelection> {
        if self.max_prefill_chunk == Some(0) {
            return Err(invalid("maximum prefill chunk must be positive"));
        }
        let execution = ranks
            .first()
            .map(|rank| &*rank.execution)
            .ok_or_else(|| invalid("model core has no serving contract"))?;
        let has_diffusion = execution.graphs.iter().any(|g| is_diffusion_kind(&g.kind));
        let has_encode = execution.graphs.iter().any(|g| g.kind == "encode");
        let has_text = execution.graphs.iter().any(|g| {
            crate::execution::GraphKind::try_from(g.kind.as_str())
                .is_ok_and(crate::execution::GraphKind::is_text_forward)
        });
        let has_vision = execution.graphs.iter().any(|g| g.kind == "vision");
        let completion_token_capacity = crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity);
        let prepared = usize::try_from(execution.max_active)
            .map_err(|_| invalid("prepared concurrency exceeds usize"))?;
        let active = self.active_slots(prepared)?;
        let SpeculationPlan {
            enabled, draft_tokens: drafts, fixed_width: fixed, widths, token_capacity,
            selected_token_capacity, ..
        } = self.speculation(execution, active, config)?;
        // An atomic image span must fit in one selected prefill chunk on every rank.
        let image_span_max_tokens = match self.max_prefill_chunk {
            Some(_) if has_vision && !self.no_vision => declared_image_span_max_tokens(config)?,
            _ => None,
        };
        let multi_rank = ranks.len() > 1 || self.cluster_rank.is_some();
        let mut rank_catalog = None;
        let mut rank_tuning_catalog = None;
        let mut prefill_chunk = None;
        let mut storage_options_dropped_graph = false;
        for (rank, input) in ranks.iter_mut().enumerate() {
            let execution = &mut *input.execution;
            if crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity) != completion_token_capacity {
                return Err(invalid("rank completion token capacities differ"));
            }
            if execution.max_active != prepared as u64 {
                return Err(invalid("rank concurrency capacities differ"));
            }
            let all_serving_names: HashSet<_> = execution.graphs.iter().map(|graph| graph.name.clone()).collect();
            let mut names = HashSet::new();
            let mut variants = HashSet::new();
            let mut saw_diffusion = false;
            let mut saw_encode = false;
            let mut saw_text = false;
            let mut saw_vision = false;
            let mut saw_text_lifecycle = false;
            for graph in &execution.graphs {
                use crate::execution::GraphKind;
                let kind = GraphKind::try_from(graph.kind.as_str())?;
                if kind.is_diffusion() {
                    saw_diffusion = true;
                } else if kind == GraphKind::Encode {
                    saw_encode = true;
                } else if kind.is_patch() {
                    // Patch graphs live on adapter cores, never on serving cores.
                    return Err(invalid(
                        "adapter patch graphs cannot be loaded as a serving core",
                    ));
                } else if kind == GraphKind::Vision {
                    saw_vision = true;
                } else if kind.is_text_forward() {
                    saw_text = true;
                } else {
                    saw_text_lifecycle = true;
                }
                crate::execution::SamplingMode::try_from(graph.sampling_mode.as_str())?;
                let speculative = kind == GraphKind::Speculative || (kind == GraphKind::Mixed && graph.speculation_enabled == Some(true));
                let valid = match kind {
                    GraphKind::Mixed => (2..=REQUEST_LANES as u64).contains(&graph.batch_capacity)
                        && graph.prefill_capacity >= 64 && graph.prefill_capacity.is_multiple_of(64)
                        && graph.prefill_capacity <= config["prefill_chunk_size"].as_u64().unwrap_or(0)
                        && graph.speculation_enabled.is_some()
                        && if speculative { (1..=crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity) as u64).contains(&graph.token_capacity) } else { graph.token_capacity == 1 },
                    GraphKind::Prefill | GraphKind::TerminalPrefill => {
                        let max_chunk = config["prefill_chunk_size"].as_u64().unwrap_or(0);
                        if graph.batch_capacity == 1 {
                            graph.token_capacity > 0 && graph.packed_token_capacity == 0
                        } else {
                            usize::try_from(graph.batch_capacity)
                                .ok()
                                .zip(usize::try_from(graph.token_capacity).ok())
                                .zip(usize::try_from(graph.packed_token_capacity).ok())
                                .zip(usize::try_from(max_chunk).ok())
                                .is_some_and(|(((b, w), p), chunk)| {
                                    crate::execution::valid_packed_prefill_geometry(
                                        b,
                                        w,
                                        p,
                                        REQUEST_LANES,
                                        Some(chunk),
                                    )
                                })
                        }
                    }
                    GraphKind::ScoredPrefill | GraphKind::Vision => {
                        graph.batch_capacity == 1 && graph.token_capacity > 0
                    }
                    GraphKind::AudioEncode => {
                        graph.batch_capacity == 1 && graph.token_capacity == 1
                    }
                    GraphKind::Speculative => (1..=REQUEST_LANES as u64).contains(&graph.batch_capacity) && (1..=crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity) as u64).contains(&graph.token_capacity),
                    GraphKind::DiffusionEncode
                    | GraphKind::DiffusionDenoise
                    | GraphKind::DiffusionDecode => {
                        (1..=REQUEST_LANES as u64).contains(&graph.batch_capacity)
                            && graph.token_capacity > 0
                            && graph.speculation_enabled != Some(true)
                    }
                    GraphKind::Encode => {
                        graph.speculation_enabled != Some(true)
                            && usize::try_from(graph.batch_capacity)
                                .ok()
                                .zip(usize::try_from(graph.token_capacity).ok())
                                .zip(usize::try_from(graph.packed_token_capacity).ok())
                                .is_some_and(|((b, t), p)| {
                                    crate::execution::valid_encode_geometry(
                                        b,
                                        t,
                                        p,
                                        REQUEST_LANES,
                                    )
                                })
                    }
                    _ => (1..=REQUEST_LANES as u64).contains(&graph.batch_capacity) && graph.token_capacity == 1,
                };
                let mut output_names = HashSet::new();
                let valid_outputs = graph.output_bindings.iter().all(|binding| {
                    !binding.buffer_name.is_empty()
                        && output_names.insert(binding.buffer_name.as_str())
                }) && (!matches!(kind, GraphKind::DiffusionDecode | GraphKind::Encode)
                    || !graph.output_bindings.is_empty());
                let output_key: Vec<(String, bool)> = graph
                    .output_bindings
                    .iter()
                    .map(|binding| (binding.buffer_name.clone(), binding.rank_zero_only))
                    .collect();
                if !valid
                    || !valid_outputs
                    || graph.batch_capacity > prepared.next_power_of_two() as u64
                    || (kind != GraphKind::Mixed && graph.prefill_capacity != 0)
                    || (kind == GraphKind::Speculative && (graph.packed_token_capacity < graph.batch_capacity
                        || graph.packed_token_capacity > graph.batch_capacity.saturating_mul(graph.token_capacity)))
                    || (!matches!(kind, GraphKind::Speculative | GraphKind::Prefill | GraphKind::TerminalPrefill | GraphKind::Encode)
                        && graph.packed_token_capacity != 0)
                    || (graph.confidence_width > 0 && (kind != GraphKind::Speculative
                        || graph.draft_tokens != Some(graph.confidence_width)))
                    || (kind == GraphKind::Speculative && graph.speculation_enabled == Some(false))
                    || (kind == GraphKind::Decode && graph.speculation_enabled == Some(true))
                    || if speculative {
                        graph.verify_tokens != Some(graph.token_capacity as u32)
                            || graph.draft_tokens.is_none_or(|n| n as usize >= crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity))
                            || (kind == GraphKind::Speculative && graph.token_capacity == 1 && graph.draft_tokens != Some(0))
                            || ![1, 2].contains(&graph.draft_source)
                    } else {
                        graph.draft_tokens.is_some() || graph.verify_tokens.is_some() || graph.draft_source != 0
                    }
                    || (kind == GraphKind::Speculative && graph.token_capacity > 1 && graph.packed_token_capacity > token_capacity)
                    || !names.insert(graph.name.clone())
                    || !variants.insert((graph.kind.clone(), graph.sampling_mode.clone(), graph.batch_capacity,
                        graph.token_capacity, graph.prefill_capacity, graph.packed_token_capacity, graph.draft_tokens, graph.draft_source, graph.speculation_enabled,
                        output_key)) {
                    return Err(invalid("invalid or duplicate serving graph variant"));
                }
            }
            if saw_diffusion != has_diffusion
                || saw_encode != has_encode
                || saw_text != has_text
                || saw_vision != has_vision
            {
                return Err(invalid("selected graph families differ between ranks"));
            }
            if saw_encode && (saw_text || saw_diffusion || saw_vision || saw_text_lifecycle) {
                return Err(invalid(
                    "stateless encode graphs cannot be mixed with other graph families",
                ));
            }
            if !saw_text && saw_text_lifecycle {
                return Err(invalid(
                    "text lifecycle graphs require text serving graphs",
                ));
            }
            for graph in &execution.tuning_graphs {
                if graph.name.is_empty() || !names.insert(graph.name.clone()) {
                    return Err(invalid("duplicate or unnamed startup tuning graph"));
                }
            }
            if execution.persistent_workers.len() > 1 {
                return Err(invalid("at most one persistent worker is supported per rank"));
            }
            if !execution.persistent_workers.is_empty() && multi_rank {
                return Err(invalid(
                    "persistent workers are only supported on single-rank cores",
                ));
            }
            for worker in &execution.persistent_workers {
                if worker.graph.is_empty() || !names.insert(worker.graph.clone()) {
                    return Err(invalid("duplicate or unnamed persistent worker graph"));
                }
            }
            let resources: HashSet<_> = input.captured.iter().map(|name| (*name).to_owned()).collect();
            if names != resources || resources.len() != input.captured.len() {
                return Err(invalid("execution catalog must describe every captured graph exactly once"));
            }
            let limits = batch_limits(&execution.graphs, enabled, active);
            storage_options_dropped_graph |=
                self.no_vision && execution.graphs.iter().any(|graph| graph.kind == "vision");
            execution.graphs.retain(|graph| {
                !(self.no_vision && graph.kind == "vision")
                    && within_batch_limit(graph, active, &limits)
                    && (is_diffusion_kind(&graph.kind)
                        || graph.kind == "encode"
                        || graph.speculation_enabled.is_none_or(|value| value == enabled))
                    && (graph.kind != "decode" || !enabled)
                    && (!(graph.kind == "speculative" || graph.kind == "mixed" && enabled)
                        || enabled && graph.draft_source == 1
                            && graph.draft_tokens.is_some_and(|depth| depth <= drafts as u32)
                            && widths.contains(&(graph.token_capacity as usize))
                            && (graph.token_capacity == 1 || fixed.is_none_or(|width| graph.token_capacity == width as u64)))
                    && (graph.kind != "speculative" || graph.token_capacity == 1
                        || graph.packed_token_capacity <= selected_token_capacity
                            && self.mtp_verification_token_budget.is_none_or(|budget|
                                graph.packed_token_capacity == (budget as u64).min(graph.batch_capacity * graph.token_capacity)))
            });
            let saw_prefill_eligible = execution.graphs.iter().any(|g| g.kind == "prefill");
            let saw_terminal_prefill_eligible =
                execution.graphs.iter().any(|g| g.kind == "terminal_prefill");
            if let Some(limit) = self.max_prefill_chunk {
                let limit_u64 = limit as u64;
                let anchored_chunk = anchored_prefill_chunk(&execution.graphs, limit_u64);
                if saw_prefill_eligible && anchored_chunk.is_none() {
                    let scored = execution.graphs.iter().any(|g| g.kind == "scored_prefill");
                    return Err(invalid(if scored {
                        format!("rank {rank} lacks a prefill graph matching a scored_prefill capacity within max_prefill_chunk {limit}")
                    } else {
                        format!("rank {rank} lacks prefill graph within max_prefill_chunk {limit}")
                    }));
                }
                if rank == 0 {
                    prefill_chunk = anchored_chunk;
                }
                if let (Some(chunk), Some(span_max_tokens)) = (anchored_chunk, image_span_max_tokens)
                    && chunk < span_max_tokens
                {
                    return Err(invalid(format!(
                        "rank {rank} prefill chunk of {chunk} tokens selected by max_prefill_chunk {limit} cannot hold the declared image span of {span_max_tokens} tokens"
                    )));
                }
                let effective_limit = anchored_chunk.unwrap_or(limit_u64);
                let before_chunk_limit = execution.graphs.len();
                execution
                    .graphs
                    .retain(|graph| !exceeds_prefill_chunk_limit(graph, effective_limit));
                storage_options_dropped_graph |= execution.graphs.len() < before_chunk_limit;
            }
            let mut depths = std::collections::HashMap::new();
            for graph in &execution.graphs {
                if let Some(depth) = graph.draft_tokens {
                    let key = (graph.kind.clone(), graph.batch_capacity, graph.token_capacity,
                        graph.packed_token_capacity, graph.prefill_capacity, graph.sampling_mode.clone());
                    let selected = depths.entry(key).or_insert(depth);
                    *selected = (*selected).max(depth);
                }
            }
            execution.graphs.retain(|graph| graph.draft_tokens.is_none_or(|depth|
                depths[&(graph.kind.clone(), graph.batch_capacity, graph.token_capacity,
                    graph.packed_token_capacity, graph.prefill_capacity, graph.sampling_mode.clone())] == depth));
            if !saw_diffusion && !saw_encode && !saw_text {
                return Err(invalid(format!(
                    "rank {rank} lacks serving graphs within selected geometry"
                )));
            }
            if saw_encode && !execution.graphs.iter().any(|g| g.kind == "encode") {
                return Err(invalid(format!(
                    "rank {rank} lacks encode graph within selected geometry"
                )));
            }
            if saw_diffusion {
                for kind in ["diffusion_encode", "diffusion_denoise", "diffusion_decode"] {
                    if !execution.graphs.iter().any(|g| g.kind == kind) {
                        return Err(invalid(format!(
                            "rank {rank} lacks {kind} graph within selected diffusion geometry"
                        )));
                    }
                }
            }
            if saw_vision
                && !self.no_vision
                && !execution.graphs.iter().any(|g| g.kind == "vision")
            {
                return Err(invalid(format!(
                    "rank {rank} lacks vision graph within selected geometry"
                )));
            }
            if let Some(limit) = self.max_prefill_chunk {
                if saw_prefill_eligible && !execution.graphs.iter().any(|g| g.kind == "prefill") {
                    return Err(invalid(format!(
                        "rank {rank} lacks prefill graph within max_prefill_chunk {limit}"
                    )));
                }
                if saw_terminal_prefill_eligible
                    && !execution
                        .graphs
                        .iter()
                        .any(|g| g.kind == "terminal_prefill")
                {
                    return Err(invalid(format!(
                        "rank {rank} lacks terminal_prefill graph within max_prefill_chunk {limit}"
                    )));
                }
            }
            if saw_text {
                for kind in ["init", "restore", "snapshot", "resume", if enabled { "speculative" } else { "decode" }] {
                    if !execution.graphs.iter().any(|g| g.kind == kind && (kind != "speculative" || g.token_capacity == 1)) {
                        return Err(invalid(format!("rank {rank} lacks {kind} graph within selected generation geometry")));
                    }
                }
                let lifecycle_batches: BTreeSet<u64> = execution
                    .graphs
                    .iter()
                    .filter(|g| matches!(g.kind.as_str(), "init" | "restore" | "snapshot" | "resume"))
                    .map(|g| g.batch_capacity)
                    .collect();
                for batch in &lifecycle_batches {
                    for kind in ["init", "restore", "snapshot", "resume", if enabled { "speculative" } else { "decode" }] {
                        if !execution.graphs.iter().any(|g| g.kind == kind && g.batch_capacity == *batch
                            && (kind != "speculative" || g.token_capacity == 1)) {
                            return Err(invalid(format!("rank {rank} lacks {kind} graph for batch {batch} within selected generation geometry")));
                        }
                    }
                }
                if enabled {
                    let speculative_batches: BTreeSet<u64> = lifecycle_batches
                        .iter()
                        .copied()
                        .chain(
                            execution
                                .graphs
                                .iter()
                                .filter(|g| g.kind == "speculative" && g.token_capacity == 1)
                                .map(|g| g.batch_capacity),
                        )
                        .collect();
                    for batch in speculative_batches {
                        if batch * 2 <= selected_token_capacity
                            && !execution.graphs.iter().any(|g| g.kind == "speculative" && g.batch_capacity == batch && g.token_capacity > 1)
                        {
                            return Err(invalid(format!("rank {rank} lacks speculative graph for batch {batch} within selected generation geometry")));
                        }
                    }
                }
            }
            let mut tuning_names = HashSet::new();
            let mut outputs = HashSet::new();
            for tuner in &execution.tuning_graphs {
                if tuner.name.is_empty() || all_serving_names.contains(&tuner.name)
                    || !tuning_names.insert(tuner.name.as_str()) || tuner.outputs.is_empty()
                    || tuner.status_buffer.is_empty()
                    || !input.captured.contains(&tuner.name.as_str()) {
                    return Err(invalid("invalid startup tuning graph catalog"));
                }
                for output in tuner.outputs.iter().chain(std::iter::once(&tuner.status_buffer)) {
                    if !outputs.insert(output.as_str())
                        || !execution.buffers.iter().any(|buffer| buffer.name == *output) {
                        return Err(invalid("startup tuning storage requires one registered producer"));
                    }
                }
            }
            let mut referenced = HashSet::new();
            for graph in &execution.graphs {
                for binding in &graph.tuned_bindings {
                    if !execution.tuning_graphs.iter().any(|tuner|
                        tuner.name == binding.tuning_graph && tuner.outputs.contains(&binding.buffer)) {
                        return Err(invalid("tuned binding has no declared startup producer"));
                    }
                    referenced.insert(binding.tuning_graph.clone());
                }
            }
            execution.tuning_graphs.retain(|graph| referenced.contains(&graph.name));
            let tuning_catalog: Vec<_> = execution.tuning_graphs.iter().map(|graph| {
                let storage: Vec<_> = graph.outputs.iter().chain(std::iter::once(&graph.status_buffer))
                    .map(|name| {
                        let buffer = execution.buffers.iter().find(|buffer| buffer.name == *name).unwrap();
                        (name.clone(), buffer.dtype.clone(), buffer.nbytes, buffer.shape.clone(), buffer.strides.clone())
                    }).collect();
                (graph.name.clone(), graph.outputs.clone(), graph.status_buffer.clone(), storage)
            }).collect();
            if rank_tuning_catalog.as_ref().is_some_and(|expected| *expected != tuning_catalog) {
                return Err(invalid("selected startup tuning catalogs differ between ranks"));
            }
            rank_tuning_catalog = Some(tuning_catalog);
            let catalog: BTreeSet<_> = execution.graphs.iter().map(|g|
                (
                    g.name.clone(),
                    g.kind.clone(),
                    g.sampling_mode.clone(),
                    (g.batch_capacity, g.token_capacity, g.prefill_capacity, g.packed_token_capacity),
                    (g.draft_tokens, g.verify_tokens, g.draft_source, g.confidence_width),
                    g.output_bindings
                        .iter()
                        .map(|binding| (binding.buffer_name.clone(), binding.rank_zero_only))
                        .collect::<Vec<_>>(),
                    g.tuned_bindings
                        .iter()
                        .map(|binding| (binding.buffer.clone(), binding.tuning_graph.clone()))
                        .collect::<Vec<_>>(),
                )).collect();
            if rank_catalog.as_ref().is_some_and(|expected| *expected != catalog) {
                return Err(invalid("selected graph catalogs differ between ranks"));
            }
            rank_catalog = Some(catalog);
        }
        self.validate_prefill_chunk(prefill_chunk.or_else(|| config["prefill_chunk_size"].as_u64()))?;
        Ok(GraphSelection {
            active,
            widths,
            fixed,
            selected_token_capacity,
            has_vision,
            prefill_chunk,
            storage_options_dropped_graph,
        })
    }
}

/// One rank's input to [`LoadOptions::select_execution_graphs`]: its execution catalog, narrowed in
/// place, and the names of every captured graph resource the rank carries.
pub(super) struct RankCatalog<'a> {
    pub execution: &'a mut super::protobuf::wire::Execution,
    pub captured: Vec<&'a str>,
}

/// Serving geometry chosen by [`LoadOptions::select_execution_graphs`].
pub(super) struct GraphSelection {
    pub active: usize,
    /// Selected verification widths; empty when speculation is disabled.
    pub widths: Vec<usize>,
    pub fixed: Option<usize>,
    pub selected_token_capacity: u64,
    pub has_vision: bool,
    /// Prefill chunk anchored by `max_prefill_chunk`; `None` keeps the prepared chunk size.
    pub prefill_chunk: Option<u64>,
    /// Whether, on some rank, `no_vision` dropped a captured vision graph or `max_prefill_chunk`
    /// dropped a graph that the concurrency and speculation rules keep. Only then is allocation
    /// pruning enabled, so concurrency and speculation narrowing alone keep every allocation.
    pub storage_options_dropped_graph: bool,
}

impl GraphSelection {
    /// Whether the selected catalog serves speculative graphs.
    pub fn speculation_enabled(&self) -> bool {
        !self.widths.is_empty()
    }
}

/// Maximum prompt tokens in one declared atomic image span.
/// Without a declared span, bootstrap allows the image to cross prefill chunks.
fn declared_image_span_max_tokens(config: &Value) -> Result<Option<u64>> {
    let Some(span) = config
        .pointer("/model_contract/frontend/image_tokens/span")
        .filter(|value| !value.is_null())
    else {
        return Ok(None);
    };
    let max_tokens = span
        .get("max_tokens")
        .and_then(Value::as_u64)
        .filter(|&tokens| tokens > 0)
        .ok_or_else(|| invalid("declared image span requires positive max_tokens"))?;
    Ok(Some(max_tokens))
}

pub(super) fn codec_gpu_module(config: &Value) -> Option<&str> {
    config
        .pointer("/model_contract/cache/codec_layout/gpu_module")
        .and_then(|v| v.as_str())
}

fn is_diffusion_kind(kind: &str) -> bool {
    crate::execution::GraphKind::try_from(kind)
        .is_ok_and(crate::execution::GraphKind::is_diffusion)
}

#[derive(Clone)]
pub(super) struct BatchLimits {
    text_max_batch: u64,
    diffusion_max_batch: u64,
    encode_max_batch_by_tokens: std::collections::HashMap<u64, u64>,
}

pub(super) fn batch_limits(
    graphs: &[super::protobuf::wire::ExecutionGraph],
    speculative: bool,
    active: usize,
) -> BatchLimits {
    let text_kind = if speculative { "speculative" } else { "decode" };
    let text_max_batch = graphs
        .iter()
        .filter(|g| {
            g.kind == text_kind
                && (!speculative || g.draft_source == 1)
                && g.batch_capacity >= active as u64
        })
        .map(|g| g.batch_capacity)
        .min()
        .unwrap_or(active as u64);
    let diffusion_max_batch = graphs
        .iter()
        .filter(|g| g.kind == "diffusion_denoise" && g.batch_capacity >= active as u64)
        .map(|g| g.batch_capacity)
        .min()
        .unwrap_or(active as u64);
    let mut encode_max_batch_by_tokens = std::collections::HashMap::<u64, u64>::new();
    for graph in graphs
        .iter()
        .filter(|g| g.kind == "encode" && g.batch_capacity >= active as u64)
    {
        encode_max_batch_by_tokens
            .entry(graph.token_capacity)
            .and_modify(|limit| *limit = (*limit).min(graph.batch_capacity))
            .or_insert(graph.batch_capacity);
    }
    BatchLimits {
        text_max_batch,
        diffusion_max_batch,
        encode_max_batch_by_tokens,
    }
}

pub(super) fn within_batch_limit(
    graph: &super::protobuf::wire::ExecutionGraph,
    active: usize,
    limits: &BatchLimits,
) -> bool {
    if is_diffusion_kind(&graph.kind) {
        return graph.batch_capacity <= limits.diffusion_max_batch;
    }
    if graph.kind == "encode" {
        let encode_max_batch = limits
            .encode_max_batch_by_tokens
            .get(&graph.token_capacity)
            .copied()
            .unwrap_or(active as u64);
        return graph.batch_capacity <= encode_max_batch;
    }
    if graph.kind == "vision" {
        return graph.batch_capacity == 1;
    }
    let needs_multiple = graph.kind == "mixed"
        || graph.batch_capacity >= 2
            && matches!(graph.kind.as_str(), "prefill" | "terminal_prefill");
    graph.batch_capacity <= limits.text_max_batch && (active >= 2 || !needs_multiple)
}

/// Keep the authenticated graph metadata while selecting a batch. Fixed allocations,
/// payload spans, and relocations stay on the rank throughout startup.
pub(super) struct BatchCatalog {
    modules: Vec<super::format::Module>,
    functions: Vec<super::format::Function>,
    graphs: Vec<super::format::Graph>,
    execution: super::protobuf::wire::Execution,
}

impl BatchCatalog {
    pub(super) fn take(core: &mut Core) -> Self {
        Self {
            modules: std::mem::take(&mut core.modules),
            functions: std::mem::take(&mut core.functions),
            graphs: std::mem::take(&mut core.graphs),
            execution: core.execution.take().unwrap(),
        }
    }

    pub(super) fn view(&self) -> super::CatalogView<'_> {
        super::CatalogView {
            modules: &self.modules,
            functions: &self.functions,
            graphs: &self.graphs,
            execution: Some(&self.execution),
        }
    }

    pub(super) fn select(
        &self,
        core: &mut Core,
        slots: usize,
        codec_module: Option<&str>,
    ) -> Result<()> {
        core.modules.clone_from(&self.modules);
        core.functions.clone_from(&self.functions);
        core.graphs.clone_from(&self.graphs);
        core.execution = Some(self.execution.clone());
        reduce_batch_catalog(core, slots, codec_module)?;
        Ok(())
    }
}

/// Serialized cubins and graph records provide a relative size across nested catalogs.
/// CUDA's resident charge for these resources is measured on the serving device.
pub(super) fn batch_resource_bytes(core: &Core, skip_module: Option<&str>) -> Option<u64> {
    core.modules
        .iter()
        .filter(|m| skip_module != Some(m.name.as_str()))
        .map(|m| &m.file)
        .chain(core.graphs.iter().map(|g| &g.resource))
        .try_fold(0u64, |sum, key| {
            sum.checked_add(core.resources.get(key)?.nbytes)
        })
        .filter(|&bytes| bytes > 0)
}

/// Increasing the batch must keep auxiliary host staging constant: even on a discrete GPU,
/// a larger image window can shrink the pinned expert pool and its device page-table charge.
pub(super) fn fixed_batch_staging(
    execution: &super::protobuf::wire::Execution,
    contract: &crate::model::PreparedContract,
    embedding_tokens: Option<usize>,
) -> bool {
    if !execution.persistent_workers.is_empty() {
        return false;
    }
    let graphs = &execution.graphs;
    let speculative = graphs.iter().any(|g| g.kind == "speculative");
    let limits = batch_limits(graphs, speculative, 1);
    let base = |g: &super::protobuf::wire::ExecutionGraph| within_batch_limit(g, 1, &limits);
    let same_embedding = embedding_tokens.is_none_or(|tokens| {
        graphs
            .iter()
            .filter(|g| {
                base(g)
                    && crate::execution::GraphKind::try_from(g.kind.as_str())
                        .is_ok_and(crate::engram::consumes)
            })
            .map(|g| g.packed_tokens())
            .max()
            == Some(tokens as u64)
    });
    same_embedding
        && (execution.async_transfers.is_empty()
            || graphs.iter().filter(|g| !base(g)).all(|g| {
                contract.graph(&g.name).is_ok_and(|graph| {
                    graph.inputs.iter().all(|input| {
                        input.source != crate::model::contract::ValueSource::ImageTensor
                    })
                })
            }))
}

/// Consecutive request counts that select the same nested set of prepared graphs.
pub(super) fn batch_catalog_ranges(core: &Core, maximum: usize) -> Vec<(usize, usize)> {
    let graphs = &core.execution.as_ref().unwrap().graphs;
    let speculative = graphs.iter().any(|g| g.kind == "speculative");
    let mut ranges = Vec::new();
    let mut previous_count = 0;
    for slots in 1..=maximum {
        let limits = batch_limits(graphs, speculative, slots);
        let count = graphs
            .iter()
            .filter(|g| within_batch_limit(g, slots, &limits))
            .count();
        if count != previous_count || slots == 1 {
            ranges.push((slots, slots));
            previous_count = count;
        } else {
            ranges.last_mut().unwrap().1 = slots;
        }
    }
    ranges
}

/// Narrow a validated catalog during startup. Preserve all selected speculation widths,
/// tuning producers and persistent workers still reachable at the smaller batch capacity.
pub(super) fn reduce_batch_catalog(
    core: &mut Core,
    active: usize,
    keep_module: Option<&str>,
) -> Result<bool> {
    let execution = core
        .execution
        .as_mut()
        .ok_or_else(|| invalid("rank lacks serving contract"))?;
    let speculative = execution.graphs.iter().any(|g| g.kind == "speculative");
    let limits = batch_limits(&execution.graphs, speculative, active);
    let before = execution.graphs.len();
    execution
        .graphs
        .retain(|g| within_batch_limit(g, active, &limits));
    if execution.graphs.len() == before {
        return Ok(false);
    }
    let producers: HashSet<_> = execution
        .graphs
        .iter()
        .flat_map(|g| &g.tuned_bindings)
        .map(|b| b.tuning_graph.as_str())
        .collect();
    execution
        .tuning_graphs
        .retain(|g| producers.contains(g.name.as_str()));
    let names: HashSet<_> = execution
        .graphs
        .iter()
        .map(|g| g.name.as_str())
        .chain(execution.tuning_graphs.iter().map(|g| g.name.as_str()))
        .chain(
            execution
                .persistent_workers
                .iter()
                .map(|w| w.graph.as_str()),
        )
        .collect();
    core.graphs.retain(|g| names.contains(g.name.as_str()));
    prune_kernels(core, keep_module)?;
    Ok(true)
}

fn prune_kernels(core: &mut Core, keep_module: Option<&str>) -> Result<()> {
    let used: HashSet<_> = core
        .graphs
        .iter()
        .flat_map(|g| g.functions.iter().copied())
        .collect();
    core.functions.retain(|f| used.contains(&f.id));
    let modules: HashSet<_> = core
        .functions
        .iter()
        .map(|f| f.module.as_str())
        .collect();
    // Module globals can own persistent data referenced through opaque kernel arguments;
    // keep_module preserves a standalone GPU codec cubin when GPU compression is active.
    core.modules.retain(|module| {
        modules.contains(module.name.as_str())
            || !module.globals.is_empty()
            || crate::queued_copy::is_module_name(&module.name)
            || keep_module == Some(module.name.as_str())
    });
    Ok(())
}

fn graph_prefill_chunk_tokens(graph: &super::protobuf::wire::ExecutionGraph) -> Option<u64> {
    match graph.kind.as_str() {
        "prefill" | "terminal_prefill" => Some(if graph.batch_capacity > 1 {
            graph.packed_token_capacity
        } else {
            graph.token_capacity
        }),
        "scored_prefill" => Some(graph.token_capacity),
        "mixed" => Some(graph.prefill_capacity),
        _ => None,
    }
}

/// Largest prompt chunk at or below `limit` covered by a batch-1 general prefill graph and, when
/// the catalog captures scored prefill, by a batch-1 scored prefill graph as well. The scheduler
/// requires both catalogs to end exactly at the prefill chunk size, so the anchored chunk keeps
/// every graph that serves it while graphs above it are dropped.
fn anchored_prefill_chunk(
    graphs: &[super::protobuf::wire::ExecutionGraph],
    limit: u64,
) -> Option<u64> {
    let scored: BTreeSet<u64> = graphs
        .iter()
        .filter(|graph| graph.kind == "scored_prefill" && graph.batch_capacity == 1)
        .map(|graph| graph.token_capacity)
        .collect();
    graphs
        .iter()
        .filter(|graph| {
            graph.kind == "prefill"
                && graph.batch_capacity == 1
                && graph.packed_token_capacity == 0
                && graph.sampling_mode == "general"
                && graph.token_capacity <= limit
                && (scored.is_empty() || scored.contains(&graph.token_capacity))
        })
        .map(|graph| graph.token_capacity)
        .max()
}

fn exceeds_prefill_chunk_limit(
    graph: &super::protobuf::wire::ExecutionGraph,
    limit: u64,
) -> bool {
    graph_prefill_chunk_tokens(graph).is_some_and(|tokens| tokens > limit)
}

fn disable_vision_in_config(object: &mut serde_json::Map<String, Value>) -> Result<()> {
    if let Some(contract) = object
        .get_mut("model_contract")
        .and_then(Value::as_object_mut)
    {
        let disabled = serde_json::to_value(crate::model::VisionCapabilities::disabled())
            .map_err(|error| invalid(error.to_string()))?;
        contract.insert("vision".into(), disabled);
        if let Some(frontend) = contract.get_mut("frontend").and_then(Value::as_object_mut) {
            frontend.remove("image_preparation");
            frontend.remove("image_layout");
            frontend.remove("image_tokens");
        }
    }
    if let Some(frontend) = object.get_mut("frontend").and_then(Value::as_object_mut) {
        frontend.remove("image");
        frontend.remove("video");
        frontend.remove("image_placeholder_token_id");
    }
    Ok(())
}

fn filter_model_contract_graphs(
    object: &mut serde_json::Map<String, Value>,
    selected_names: &HashSet<String>,
) -> Result<()> {
    if let Some(graphs) = object
        .get_mut("model_contract")
        .and_then(Value::as_object_mut)
        .and_then(|contract| contract.get_mut("graphs"))
        .and_then(Value::as_array_mut)
    {
        for entry in graphs.iter() {
            if entry.get("graph").and_then(Value::as_str).is_none() {
                return Err(invalid("model contract graph entry lacks a string graph name"));
            }
        }
        graphs.retain(|entry| {
            entry
                .get("graph")
                .and_then(Value::as_str)
                .is_some_and(|name| selected_names.contains(name))
        });
    }
    Ok(())
}

/// Prune allocations that no retained graph reaches when every retained graph carries
/// export-recorded reachability (`Graph.allocations`). Cores exported without reachability keep
/// every allocation and every `peer_memory` entry unchanged.
fn prune_allocations(
    cores: &mut [Core],
    single_rank_cluster: bool,
    roce_pinned_addrs: &[Vec<u64>],
    peer_memory: Option<&mut Vec<super::protobuf::wire::PeerMemory>>,
) {
    let track_initialized = cores.len() > 1 || single_rank_cluster;
    let Some(ranks) = cores
        .iter()
        .enumerate()
        .map(|(rank_index, core)| {
            PruneRank::from_metadata(PruneRankMetadata {
                reachability: core.graphs.iter().map(|graph| graph.allocations.as_slice()),
                roce_addresses: roce_pinned_addrs.get(rank_index).map_or(&[], Vec::as_slice),
                execution: core.execution.as_ref(),
                module_global_targets: core.modules.iter().flat_map(|module| {
                    module.globals.iter().flat_map(|global| {
                        global
                            .relocations
                            .iter()
                            .map(|relocation| relocation.target.allocation.as_str())
                    })
                }),
                contiguous_initialized: core
                    .allocations
                    .iter()
                    .filter(|allocation| !allocation.data_spans.is_empty())
                    .map(|allocation| allocation.name.as_str()),
                strided_targets: core.strided_initializers.iter().flat_map(|strided| {
                    strided.fields.iter().map(|field| field.allocation.as_str())
                }),
                allocations: &core.allocations,
                track_initialized,
            })
        })
        .collect::<Option<Vec<_>>>()
    else {
        return;
    };
    let exported_peer_addresses: HashSet<u64> = peer_memory
        .as_deref()
        .into_iter()
        .flatten()
        .map(|peer| peer.address)
        .collect();
    let masks = allocation_keep_masks(&ranks, single_rank_cluster, &exported_peer_addresses);
    drop(ranks);

    // Exact (owner rank, address) pairs of pruned device allocations, so `peer_memory` drops only
    // entries whose owner allocation this pruning removed.
    let mut pruned_device_addresses: HashSet<(u32, u64)> = HashSet::new();
    for (rank_index, (core, keep)) in cores.iter_mut().zip(&masks).enumerate() {
        let mut position = 0;
        core.allocations.retain(|allocation| {
            let retain = keep[position];
            position += 1;
            if !retain
                && matches!(allocation.memory, super::format::Memory::Device)
                && let Some(address) = allocation.address
            {
                pruned_device_addresses.insert((rank_index as u32, address));
            }
            retain
        });
    }
    if !single_rank_cluster
        && let Some(peers) = peer_memory
        && !pruned_device_addresses.is_empty()
    {
        peers.retain(|peer| !pruned_device_addresses.contains(&(peer.owner, peer.address)));
    }
}

/// One allocation as allocation pruning sees it.
pub(super) struct PruneAllocation<'a> {
    pub name: &'a str,
    /// `None` for a wire memory kind this engine does not know, which no keep rule matches.
    pub memory: Option<super::format::Memory>,
    pub address: Option<u64>,
    /// Bytes the allocation spans from `address`.
    pub extent: u64,
    /// Sized at load from a runtime capacity (`Allocation.sizing`).
    pub runtime_sized: bool,
    /// Carries bytes from a contiguous or strided initializer.
    pub initialized: bool,
}

/// Allocation metadata supplied by either the decoded loader or authenticated wire format.
pub(super) trait PruneAllocationSource<'a> {
    fn prune_allocation(&'a self, initialized: &HashSet<&str>) -> PruneAllocation<'a>;
    fn relocation_targets(&'a self) -> impl Iterator<Item = &'a str>;
}

impl<'a> PruneAllocationSource<'a> for super::format::Allocation {
    fn prune_allocation(&'a self, initialized: &HashSet<&str>) -> PruneAllocation<'a> {
        PruneAllocation {
            name: &self.name,
            memory: Some(self.memory),
            address: self.address,
            extent: self.extent() as u64,
            runtime_sized: self.sizing.is_some(),
            initialized: initialized.contains(self.name.as_str()),
        }
    }

    fn relocation_targets(&'a self) -> impl Iterator<Item = &'a str> {
        self.relocations
            .iter()
            .map(|relocation| relocation.target.allocation.as_str())
    }
}

impl<'a> PruneAllocationSource<'a> for crate::core::schema::wire::Allocation {
    fn prune_allocation(&'a self, initialized: &HashSet<&str>) -> PruneAllocation<'a> {
        use super::protobuf::wire::Memory;

        PruneAllocation {
            name: &self.name,
            memory: match Memory::try_from(self.memory) {
                Ok(Memory::Device) => Some(super::format::Memory::Device),
                Ok(Memory::MappedHost) => Some(super::format::Memory::MappedHost),
                Ok(Memory::Peer) => Some(super::format::Memory::Peer),
                Err(_) => None,
            },
            address: self.address,
            extent: self.nbytes,
            runtime_sized: self.sizing.is_some(),
            initialized: initialized.contains(self.name.as_str()),
        }
    }

    fn relocation_targets(&'a self) -> impl Iterator<Item = &'a str> {
        self.relocations
            .iter()
            .filter_map(|relocation| relocation.target.as_ref())
            .map(|target| target.allocation.as_str())
    }
}

/// Allocation pruning input for one rank. Loading builds it from `format::Core` and pre-load
/// deployment sizing from `RankBody` metadata, so both apply one keep rule
/// ([`allocation_keep_masks`]).
pub(super) struct PruneRank<'a> {
    roots: HashSet<&'a str>,
    allocations: Vec<PruneAllocation<'a>>,
    /// Relocation targets of every allocation, concatenated in allocation order.
    relocation_targets: Vec<&'a str>,
    /// End of each allocation's run in `relocation_targets`, parallel to `allocations`.
    relocation_ends: Vec<usize>,
    /// Addresses inside the RoCE region and counters, whose backing allocations stay resident.
    roce_addresses: &'a [u64],
}

/// Borrowed pruning inputs from a decoded core or an authenticated rank body.
pub(super) struct PruneRankMetadata<'a, A, R, M, C, S> {
    pub reachability: R,
    pub roce_addresses: &'a [u64],
    pub execution: Option<&'a super::protobuf::wire::Execution>,
    pub module_global_targets: M,
    pub contiguous_initialized: C,
    pub strided_targets: S,
    pub allocations: &'a [A],
    pub track_initialized: bool,
}

impl<'a> PruneRank<'a> {
    pub(super) fn from_metadata<A, R, M, C, S>(
        metadata: PruneRankMetadata<'a, A, R, M, C, S>,
    ) -> Option<Self>
    where
        A: PruneAllocationSource<'a>,
        R: IntoIterator<Item = &'a [String]>,
        M: IntoIterator<Item = &'a str>,
        C: IntoIterator<Item = &'a str>,
        S: IntoIterator<Item = &'a str>,
    {
        let mut rank =
            Self::from_graph_reachability(metadata.reachability, metadata.roce_addresses)?;
        rank.keep_execution_storage(metadata.execution?);
        rank.roots.extend(metadata.module_global_targets);
        // Both initializer kinds can store peer pointers. Only strided destinations are roots.
        let mut initialized = HashSet::new();
        if metadata.track_initialized {
            initialized.extend(metadata.contiguous_initialized);
        }
        for target in metadata.strided_targets {
            rank.keep(target);
            if metadata.track_initialized {
                initialized.insert(target);
            }
        }
        for allocation in metadata.allocations {
            rank.add_allocation(
                allocation.prune_allocation(&initialized),
                allocation.relocation_targets(),
            );
        }
        Some(rank)
    }

    /// Start a rank from the reachability lists of its retained graphs. Returns `None`, which
    /// keeps every allocation, when the rank retains no graph or a retained graph carries no
    /// reachability.
    fn from_graph_reachability(
        reachability: impl IntoIterator<Item = &'a [String]>,
        roce_addresses: &'a [u64],
    ) -> Option<Self> {
        let mut roots = HashSet::new();
        for allocations in reachability {
            if allocations.is_empty() {
                return None;
            }
            roots.extend(allocations.iter().map(String::as_str));
        }
        (!roots.is_empty()).then(|| Self {
            roots,
            allocations: Vec::new(),
            relocation_targets: Vec::new(),
            relocation_ends: Vec::new(),
            roce_addresses,
        })
    }

    /// Keep storage the runtime binds outside graphs: execution buffers, persistent worker stop
    /// flags and metrics, and async transfer device pools, controls, and completions.
    pub(super) fn keep_execution_storage(&mut self, execution: &'a super::protobuf::wire::Execution) {
        for buffer in &execution.buffers {
            if let Some(reference) = &buffer.reference {
                self.keep(&reference.allocation);
            }
        }
        for worker in &execution.persistent_workers {
            for reference in [&worker.stop_flag, &worker.metrics].into_iter().flatten() {
                self.keep(&reference.allocation);
            }
        }
        for channel in &execution.async_transfers {
            self.keep(&channel.device_pool);
            for reference in [&channel.control, &channel.device_completions].into_iter().flatten() {
                self.keep(&reference.allocation);
            }
        }
    }

    /// Keep the named allocation and, transitively, its relocation targets.
    pub(super) fn keep(&mut self, name: &'a str) {
        self.roots.insert(name);
    }

    pub(super) fn add_allocation(
        &mut self,
        allocation: PruneAllocation<'a>,
        relocation_targets: impl IntoIterator<Item = &'a str>,
    ) {
        self.relocation_targets.extend(relocation_targets);
        self.relocation_ends.push(self.relocation_targets.len());
        self.allocations.push(allocation);
    }

    fn relocation_targets(&self, index: usize) -> &[&'a str] {
        let start = index.checked_sub(1).map_or(0, |previous| self.relocation_ends[previous]);
        &self.relocation_targets[start..self.relocation_ends[index]]
    }
}

/// Decide, per rank and parallel to the allocations added to it, which allocations pruning keeps.
/// An unresolved root keeps the entire rank, including peer imports needed for owner resolution.
///
/// Kept: allocations named by the rank's roots; runtime-sized, mapped-host, and RoCE-backing
/// allocations; on a single-rank cluster member, every peer import and every device allocation
/// exported to peers (`exported_peer_addresses`); and relocation targets of kept allocations,
/// transitively. Across ranks, a kept peer import at an address keeps the device allocation at
/// that address on every owning rank. An initialized owner can hold raw pointers used only by
/// peers, even when a local buffer also pins the owner. Keep its entire rank in that case.
pub(super) fn allocation_keep_masks(
    ranks: &[PruneRank<'_>],
    single_rank_cluster: bool,
    exported_peer_addresses: &HashSet<u64>,
) -> Vec<Vec<bool>> {
    use super::format::Memory;

    fn mark(keep: &mut [bool], pending: &mut Vec<usize>, index: usize) {
        if !keep[index] {
            keep[index] = true;
            pending.push(index);
        }
    }
    fn close_relocations(
        rank: &PruneRank<'_>,
        index: &HashMap<&str, usize>,
        keep: &mut [bool],
        pending: &mut Vec<usize>,
    ) {
        while let Some(allocation) = pending.pop() {
            for target in rank.relocation_targets(allocation) {
                if let Some(&target) = index.get(target) {
                    mark(keep, pending, target);
                }
            }
        }
    }

    let indices: Vec<HashMap<&str, usize>> = ranks
        .iter()
        .map(|rank| {
            rank.allocations
                .iter()
                .enumerate()
                .map(|(position, allocation)| (allocation.name, position))
                .collect()
        })
        .collect();
    let mut pending = Vec::new();
    let mut masks: Vec<Vec<bool>> = ranks
        .iter()
        .zip(&indices)
        .map(|(rank, index)| {
            let mut keep = vec![false; rank.allocations.len()];
            for root in &rank.roots {
                let Some(&position) = index.get(root) else {
                    pending.clear();
                    keep.fill(true);
                    return keep;
                };
                mark(&mut keep, &mut pending, position);
            }
            for (position, allocation) in rank.allocations.iter().enumerate() {
                let backs_roce = allocation.address.is_some_and(|start| {
                    let end = start.saturating_add(allocation.extent);
                    rank.roce_addresses.iter().any(|&address| start <= address && address < end)
                });
                let pinned_cluster_peer = single_rank_cluster
                    && (allocation.memory == Some(Memory::Peer)
                        || (allocation.memory == Some(Memory::Device)
                            && allocation
                                .address
                                .is_some_and(|address| exported_peer_addresses.contains(&address))));
                if pinned_cluster_peer && allocation.initialized {
                    pending.clear();
                    keep.fill(true);
                    return keep;
                }
                if allocation.runtime_sized
                    || allocation.memory == Some(Memory::MappedHost)
                    || backs_roce
                    || pinned_cluster_peer
                {
                    mark(&mut keep, &mut pending, position);
                }
            }
            close_relocations(rank, index, &mut keep, &mut pending);
            keep
        })
        .collect();

    if ranks.len() > 1 {
        loop {
            let needed_peer_addresses: HashSet<u64> = ranks
                .iter()
                .zip(&masks)
                .flat_map(|(rank, keep)| rank.allocations.iter().zip(keep))
                .filter(|(allocation, kept)| **kept && allocation.memory == Some(Memory::Peer))
                .filter_map(|(allocation, _)| allocation.address)
                .collect();
            let mut changed = false;
            for ((rank, index), keep) in ranks.iter().zip(&indices).zip(&mut masks) {
                if keep.iter().all(|&kept| kept) {
                    continue;
                }
                for (position, allocation) in rank.allocations.iter().enumerate() {
                    if allocation.memory == Some(Memory::Device)
                        && allocation.address.is_some_and(|a| needed_peer_addresses.contains(&a))
                    {
                        if allocation.initialized {
                            keep.fill(true);
                            pending.clear();
                            changed = true;
                            break;
                        }
                        mark(keep, &mut pending, position);
                    }
                }
                changed |= !pending.is_empty();
                close_relocations(rank, index, keep, &mut pending);
            }
            if !changed {
                break;
            }
        }
    }
    masks
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use super::*;
    use crate::runtime_core::{format::*, protobuf::wire};
    use prost::Message;

    fn core() -> Core {
        let mut execution = wire::Execution {
            abi_version: crate::execution::ABI_VERSION,
            max_active: 4,
            input_frame_bytes: 8192,
            ..Default::default()
        };
        for batch in [1, 2, 4] {
            for enabled in [false, true] {
                for kind in ["init", "restore", "snapshot", "resume", "decode"] {
                    if enabled && kind == "decode" {
                        continue;
                    }
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("{kind}{batch}-{}", if enabled { "mtp" } else { "no-mtp" }),
                        kind: kind.try_into().unwrap(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: batch,
                        token_capacity: 1,
                        speculation_enabled: Some(enabled),
                        ..Default::default()
                    });
                }
            }
            for width in 1..=6 {
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("speculative{batch}x{width}"),
                    kind: "speculative".into(),
                    sampling_mode: "general".into(),
                    estimated_duration_ns: 1000,
                    batch_capacity: batch,
                    token_capacity: width,
                    packed_token_capacity: batch * width,
                    draft_tokens: Some(width as u32 - 1),
                    verify_tokens: Some(width as u32),
                    draft_source: wire::DraftSource::Mtp as i32,
                    ..Default::default()
                });
            }
        }
        let graphs = execution
            .graphs
            .iter()
            .enumerate()
            .map(|(function, g)| Graph {
                name: g.name.clone(),
                flags: 0,
                resource: g.name.clone(),
                node_count: 1,
                edge_count: 0,
                functions: vec![function],
                min_compute_sms: 0,
                max_cluster_size: 0,
                allocations: vec![],
            })
            .collect();
        let functions = execution
            .graphs
            .iter()
            .enumerate()
            .map(|(id, g)| Function {
                id,
                module: g.name.clone(),
                symbol: "kernel".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            })
            .collect();
        let modules = execution
            .graphs
            .iter()
            .map(|g| Module {
                name: g.name.clone(),
                file: format!("{}.cubin", g.name),
                globals: vec![],
            })
            .collect();
        Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            graphs,
            functions,
            modules,
            execution: Some(execution),
            context: Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            reservations: vec![],
            allocations: ["weights", "mtp-weights", "scratch"]
                .map(|name| Allocation {
                    name: name.into(),
                    nbytes: 8192,
                    alignment: 256,
                    file: None,
                    data_spans: vec![],
                    sources: vec![],
                    relocations: vec![],
                    address: None,
                    memory: Memory::Device,
                    sizing: None,
                })
                .into(),
        }
    }

    fn tuning_core() -> Core {
        let mut core = core();
        let function = core.graphs.last().unwrap().functions[0];
        for name in ["tune", "unused_tune"] {
            core.graphs.push(Graph {
                name: name.into(), flags: 0, resource: name.into(), node_count: 1, edge_count: 0,
                functions: vec![function], min_compute_sms: 0, max_cluster_size: 0, allocations: vec![],
            });
        }
        let execution = core.execution.as_mut().unwrap();
        for name in ["winner", "status", "unused_winner", "unused_status"] {
            execution.buffers.push(wire::Buffer {
                name: name.into(), nbytes: 4, dtype: "int32".into(), shape: vec![1], strides: vec![1],
                ..Default::default()
            });
        }
        execution.tuning_graphs = vec![
            wire::TuningGraph { name: "tune".into(), outputs: vec!["winner".into()], status_buffer: "status".into() },
            wire::TuningGraph { name: "unused_tune".into(), outputs: vec!["unused_winner".into()], status_buffer: "unused_status".into() },
        ];
        for graph in &mut execution.graphs {
            if graph.name == "decode1-no-mtp" {
                graph.tuned_bindings.push(wire::TunedBinding { buffer: "winner".into(), tuning_graph: "tune".into() });
            }
        }
        core
    }

    #[test]
    fn selected_graphs_retain_startup_producers_and_their_kernels() {
        let core = tuning_core();
        let function = core.graphs.iter().find(|graph| graph.name == "tune").unwrap().functions[0];
        let mut cores = [core];
        LoadOptions { max_concurrency: Some(1), mtp_draft_tokens: Some(0), ..Default::default() }
            .select(&mut cores, &mut config()).unwrap();
        let core = &cores[0];
        assert!(core.graphs.iter().any(|graph| graph.name == "tune"));
        assert!(!core.graphs.iter().any(|graph| graph.name == "unused_tune"));
        assert!(core.functions.iter().any(|item| item.id == function));
        assert_eq!(core.execution.as_ref().unwrap().tuning_graphs.len(), 1);
    }

    #[test]
    fn startup_producer_selection_rejects_dangling_and_rank_mismatched_schemas() {
        for invalid in 0..4 {
            let mut cores = [tuning_core(), tuning_core()];
            let execution = cores[1].execution.as_mut().unwrap();
            match invalid {
                0 => execution.tuning_graphs[0].outputs[0] = "missing".into(),
                1 => execution.buffers.iter_mut().find(|buffer| buffer.name == "winner").unwrap().dtype = "float32".into(),
                2 => execution.tuning_graphs[0].name = "decode1-no-mtp".into(),
                _ => execution.tuning_graphs[1].outputs[0] = "winner".into(),
            }
            assert!(LoadOptions { max_concurrency: Some(1), mtp_draft_tokens: Some(0), ..Default::default() }
                .select(&mut cores, &mut config()).is_err());
        }
    }

    #[test]
    fn selected_graphs_retain_persistent_worker_and_reject_multi_rank_or_multiple_workers() {
        let worker_core = || {
            let mut core = core();
            let function = core.graphs.last().unwrap().functions[0];
            core.graphs.push(Graph {
                name: "worker_loop".into(),
                flags: 0,
                resource: "worker_loop".into(),
                node_count: 1,
                edge_count: 0,
                functions: vec![function],
                min_compute_sms: 0,
                max_cluster_size: 0,
                allocations: vec![],
            });
            core.execution.as_mut().unwrap().persistent_workers = vec![wire::PersistentWorker {
                worker_sm_count: 8,
                graph: "worker_loop".into(),
                stop_flag: Some(wire::Reference {
                    allocation: "worker_ctrl".into(),
                    offset: 0,
                }),
                metrics: None,
                metrics_count: 0,
            }];
            core
        };
        let mut single = [worker_core()];
        LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut single, &mut config())
        .unwrap();
        assert!(single[0].graphs.iter().any(|g| g.name == "worker_loop"));
        assert_eq!(
            single[0]
                .execution
                .as_ref()
                .unwrap()
                .persistent_workers
                .len(),
            1
        );
        assert_eq!(
            single[0].execution.as_ref().unwrap().persistent_workers[0].worker_sm_count,
            8
        );

        // Multi-rank persistent-worker cores must fail selection explicitly.
        let mut multi = [worker_core(), worker_core()];
        let multi_err = LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut multi, &mut config())
        .unwrap_err()
        .to_string();
        assert!(multi_err.contains("single-rank"), "{multi_err}");

        // Multiple persistent workers on one rank must fail selection explicitly.
        let mut two_workers = [worker_core()];
        let function = two_workers[0].graphs.last().unwrap().functions[0];
        two_workers[0].graphs.push(Graph {
            name: "worker_loop_2".into(),
            flags: 0,
            resource: "worker_loop_2".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![function],
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: vec![],
        });
        two_workers[0]
            .execution
            .as_mut()
            .unwrap()
            .persistent_workers
            .push(wire::PersistentWorker {
                worker_sm_count: 8,
                graph: "worker_loop_2".into(),
                stop_flag: Some(wire::Reference {
                    allocation: "worker_ctrl".into(),
                    offset: 4,
                }),
                metrics: None,
                metrics_count: 0,
            });
        let multi_worker_err = LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut two_workers, &mut config())
        .unwrap_err()
        .to_string();
        assert!(
            multi_worker_err.contains("at most one persistent worker"),
            "{multi_worker_err}"
        );
    }

    fn config() -> Value {
        serde_json::json!({"speculative_token_capacity": 24, "speculative_widths": [1,2,3,4,5,6], "speculative_fixed_width": null})
    }

    #[test]
    fn disabling_speculation_with_a_no_op_chunk_limit_keeps_draft_storage() {
        let mut rank = core();
        rank.execution.as_mut().unwrap().graphs.push(wire::ExecutionGraph {
            name: "prefill".into(),
            kind: "prefill".into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 2048,
            ..Default::default()
        });
        refresh_graph_resources(&mut rank);
        for graph in &mut rank.graphs {
            graph.allocations.push("weights".into());
            if graph.name.starts_with("speculative") {
                graph.allocations.push("mtp-weights".into());
            }
        }
        let mut cfg = config();
        cfg["prefill_chunk_size"] = 2048.into();
        LoadOptions {
            mtp_draft_tokens: Some(0),
            max_prefill_chunk: Some(2048),
            ..Default::default()
        }
        .select(std::slice::from_mut(&mut rank), &mut cfg)
        .unwrap();
        assert!(!rank.graphs.iter().any(|g| g.name.starts_with("speculative")));
        assert!(rank.allocations.iter().any(|a| a.name == "mtp-weights"));
    }

    #[test]
    fn numeric_kv_limit_must_hold_one_prepared_prefill_chunk() {
        let opts = LoadOptions { kv_cache_limit: "4096".parse().unwrap(), ..Default::default() };
        let mut cfg = config();
        cfg["prefill_chunk_size"] = 8192.into();
        let message = opts.select(&mut [core()], &mut cfg).unwrap_err().to_string();
        assert!(message.contains("4096 tokens cannot hold one prepared prefill chunk of 8192"));
    }

    #[test]
    fn narrowing_automatic_slots_matches_explicit_batch_catalogs() {
        for drafts in [None, Some(0)] {
            let options = LoadOptions {
                mtp_draft_tokens: drafts,
                ..Default::default()
            };
            let mut automatic = core();
            options
                .select(std::slice::from_mut(&mut automatic), &mut config())
                .unwrap();
            for slots in (1..=4).rev() {
                let mut explicit = core();
                LoadOptions {
                    max_concurrency: Some(slots),
                    ..options.clone()
                }
                .select(std::slice::from_mut(&mut explicit), &mut config())
                .unwrap();
                let reinitialize = reduce_batch_catalog(&mut automatic, slots, None).unwrap();
                assert_eq!(reinitialize, matches!(slots, 1 | 2));
                assert_eq!(automatic.execution, explicit.execution);
                assert!(
                    automatic
                        .graphs
                        .iter()
                        .map(|g| &g.name)
                        .eq(explicit.graphs.iter().map(|g| &g.name))
                );
                assert!(
                    automatic
                        .functions
                        .iter()
                        .map(|f| f.id)
                        .eq(explicit.functions.iter().map(|f| f.id))
                );
                assert!(
                    automatic
                        .modules
                        .iter()
                        .map(|m| &m.name)
                        .eq(explicit.modules.iter().map(|m| &m.name))
                );
            }
        }
    }

    #[test]
    fn mtp_only_catalog_loads_with_drafts_and_rejects_ordinary_execution() {
        for ranks in [1, 2, 16] {
            let catalog = || (0..ranks).map(|_| {
                let mut core = core();
                let execution = core.execution.as_mut().unwrap();
                execution.graphs.retain(|graph| graph.speculation_enabled != Some(false));
                for graph in &mut execution.graphs {
                    graph.speculation_enabled = Some(true);
                }
                let names: HashSet<_> = execution.graphs.iter().map(|graph| graph.name.clone()).collect();
                core.graphs.retain(|graph| names.contains(&graph.name));
                core
            }).collect::<Vec<_>>();
            let mut cores = catalog();
            LoadOptions::default().select(&mut cores, &mut config()).unwrap();
            for core in &cores {
                let execution = core.execution.as_ref().unwrap();
                assert!(execution.graphs.iter().all(|graph| graph.speculation_enabled == Some(true)));
                for batch in [1, 2, 4] {
                    assert!(execution.graphs.iter().any(|graph|
                        graph.kind == "speculative" && graph.batch_capacity == batch && graph.token_capacity == 1));
                }
            }
            let error = LoadOptions { mtp_draft_tokens: Some(0), ..Default::default() }
                .select(&mut catalog(), &mut config()).unwrap_err();
            assert!(error.to_string().contains("rank 0 lacks init graph"), "{error}");
        }
    }

    #[test]
    #[allow(deprecated)]
    fn rebuild_speculation_preserves_mtp_only_and_defaults_its_absence_to_false() {
        for mtp_only in [false, true] {
            let metadata = wire::RebuildSpeculation { mtp_only, ..Default::default() };
            let decoded = wire::RebuildSpeculation::decode(metadata.encode_to_vec().as_slice()).unwrap();
            assert_eq!(decoded.mtp_only, mtp_only);
        }
        let mut metadata = serde_json::to_value(wire::RebuildSpeculation::default()).unwrap();
        metadata.as_object_mut().unwrap().remove("mtp_only");
        assert!(!serde_json::from_value::<wire::RebuildSpeculation>(metadata).unwrap().mtp_only);
    }

    #[test]
    fn legacy_history_drafts_setting_is_ignored_without_changing_selected_graphs() {
        let mut baseline = [core()];
        LoadOptions::default()
            .select(&mut baseline, &mut config())
            .unwrap();
        for stored in [None, Some(false), Some(true)] {
            let mut configuration = config();
            if let Some(stored) = stored {
                let bytes = [0x68, u8::from(stored)];
                let mut contract = wire::ServingContract::decode(bytes.as_slice()).unwrap();
                contract.model_contract = Some(wire::ModelContract { version: 3, ..Default::default() });
                let decoded = super::super::protobuf::serving_contract(contract, 4).unwrap();
                configuration["history_drafts"] = decoded["history_drafts"].clone();
            }
            let mut cores = [core()];
            LoadOptions::default()
                .select(&mut cores, &mut configuration)
                .unwrap();
            assert!(configuration.get("history_drafts").is_none());
            assert!(configuration.get("speculative_proposal_source").is_none());
            assert_eq!(
                cores[0].execution.as_ref().unwrap().encode_to_vec(),
                baseline[0].execution.as_ref().unwrap().encode_to_vec()
            );
        }
    }

    #[test]
    fn legacy_copy_draft_graphs_are_ignored_on_hybrid_and_copy_only_cores() {
        // Hybrid core with MTP graphs at widths 1..=4 and legacy COPY_DRAFT graphs at widths 1..=6.
        let mut hybrid = core();
        {
            let execution = hybrid.execution.as_mut().unwrap();
            execution.graphs.retain(|g| g.kind != "speculative" || g.token_capacity <= 4);
            for batch in [1, 2, 4] {
                for width in 1..=6 {
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("copy-spec{batch}x{width}"),
                        kind: "speculative".into(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: batch,
                        token_capacity: width,
                        packed_token_capacity: batch * width,
                        draft_tokens: Some(width as u32 - 1),
                        verify_tokens: Some(width as u32),
                        draft_source: wire::DraftSource::CopyDraft as i32,
                        ..Default::default()
                    });
                }
            }
            execution.graphs.push(wire::ExecutionGraph {
                name: "copy-mixed4x6".into(),
                kind: "mixed".into(),
                sampling_mode: "general".into(),
                estimated_duration_ns: 1000,
                batch_capacity: 4,
                token_capacity: 6,
                prefill_capacity: 64,
                speculation_enabled: Some(true),
                draft_tokens: Some(5),
                verify_tokens: Some(6),
                draft_source: wire::DraftSource::CopyDraft as i32,
                ..Default::default()
            });
            refresh_graph_resources(&mut hybrid);
        }
        let mut hybrid_config = config();
        hybrid_config["prefill_chunk_size"] = 512.into();
        hybrid_config["history_drafts"] = true.into();
        hybrid_config["speculative_proposal_source"] = "mtp".into();
        LoadOptions::default()
            .select(std::slice::from_mut(&mut hybrid), &mut hybrid_config)
            .unwrap();
        assert_eq!(hybrid_config["speculative_widths"], serde_json::json!([1, 2, 3, 4]));
        assert!(hybrid_config.get("history_drafts").is_none());
        assert!(hybrid_config.get("speculative_proposal_source").is_none());
        assert!(
            hybrid
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .all(|g| g.draft_source != wire::DraftSource::CopyDraft as i32)
        );
        assert!(
            hybrid
                .graphs
                .iter()
                .all(|g| !g.name.starts_with("copy-"))
        );

        // Legacy copy-only core falls back cleanly to ordinary decode.
        let mut copy_only = core();
        for graph in &mut copy_only.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" {
                graph.draft_source = wire::DraftSource::CopyDraft as i32;
            }
        }
        let mut copy_config = config();
        copy_config["speculative_proposal_source"] = "copy".into();
        copy_config["speculative_fixed_width"] = 6.into();
        copy_config["history_drafts"] = true.into();
        LoadOptions::default()
            .select(std::slice::from_mut(&mut copy_only), &mut copy_config)
            .unwrap();
        assert_eq!(copy_config["speculative_widths"], serde_json::json!([]));
        assert!(copy_config["speculative_fixed_width"].is_null());
        assert!(copy_config.get("history_drafts").is_none());
        assert!(copy_config.get("speculative_proposal_source").is_none());
        let selected_graphs = &copy_only.execution.as_ref().unwrap().graphs;
        assert!(selected_graphs.iter().all(|g| g.kind != "speculative"));
        assert!(selected_graphs.iter().all(|g| g.draft_source == 0));
        assert_eq!(
            selected_graphs.iter().filter(|g| g.kind == "decode").count(),
            3
        );
    }

    #[test]
    fn embedding_worker_options_reject_invalid_counts_and_resident_storage() {
        assert_eq!(
            LoadOptions::default().embedding_workers(),
            if cfg!(windows) { 4 } else { 1 }
        );
        let resident = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            ..Default::default()
        };
        resident.select(&mut [core()], &mut config()).unwrap();
        let single = LoadOptions {
            embedding_table_workers: Some(1),
            ..Default::default()
        };
        assert_eq!(single.embedding_workers(), 1);
        single.select(&mut [core()], &mut config()).unwrap();
        for workers in [2, 4, 8] {
            let options = LoadOptions {
                embedding_table_workers: Some(workers),
                ..Default::default()
            };
            options.select(&mut [core()], &mut config()).unwrap();
            assert_eq!(options.embedding_workers(), workers);
        }
        for workers in [0, 3, 5] {
            let options = LoadOptions {
                embedding_table_workers: Some(workers),
                ..Default::default()
            };
            assert!(
                options
                    .select(&mut [core()], &mut config())
                    .unwrap_err()
                    .to_string()
                    .contains("workers must be")
            );
        }
        let options = LoadOptions {
            embedding_table_workers: Some(2),
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            ..Default::default()
        };
        assert!(
            options
                .select(&mut [core()], &mut config())
                .unwrap_err()
                .to_string()
                .contains("require disk storage")
        );
    }

    #[test]
    fn indeterminate_graph_durations_are_loadable() {
        let mut core = core();
        core.execution.as_mut().unwrap().graphs[0].estimated_duration_ns = 0;
        LoadOptions::default()
            .select(&mut [core], &mut config())
            .unwrap();
    }

    #[test]
    fn embedding_cache_defaults_follow_storage_and_memory_topology() {
        use crate::engram::Storage;
        for storage in [None, Some(Storage::Disk)] {
            let mut options = LoadOptions {
                embedding_table_storage: storage,
                ..Default::default()
            };
            options.select(&mut [core()], &mut config()).unwrap();
            assert_eq!(options.embedding_cache_bytes(true, false), 4 << 30);
            assert_eq!(options.embedding_cache_bytes(true, true), 1 << 30);
            assert_eq!(options.embedding_cache_bytes(false, false), 0);
            assert_eq!(options.embedding_cache_bytes(false, true), 0);
            for bytes in [0, 2 << 30, 8 << 30] {
                options.embedding_table_cache_bytes = Some(bytes);
                options.select(&mut [core()], &mut config()).unwrap();
                assert_eq!(options.embedding_cache_bytes(true, false), bytes);
                assert_eq!(options.embedding_cache_bytes(true, true), bytes);
            }
        }
        for bytes in [None, Some(0)] {
            let options = LoadOptions {
                embedding_table_storage: Some(Storage::Ram),
                embedding_table_cache_bytes: bytes,
                ..Default::default()
            };
            options.select(&mut [core()], &mut config()).unwrap();
            assert_eq!(options.embedding_cache_bytes(true, false), 0);
            assert_eq!(options.embedding_cache_bytes(true, true), 0);
        }
    }

    #[test]
    fn resident_scale_defaults_follow_storage_and_memory_topology() {
        use crate::engram::Storage;
        for storage in [None, Some(Storage::Disk), Some(Storage::Ram)] {
            for override_value in [None, Some(false), Some(true)] {
                let options = LoadOptions {
                    embedding_table_storage: storage,
                    embedding_table_resident_scales: override_value,
                    ..Default::default()
                };
                for integrated in [false, true] {
                    assert!(!options.embedding_resident_scales(false, integrated));
                    assert_eq!(
                        options.embedding_resident_scales(true, integrated),
                        storage != Some(Storage::Ram) && override_value.unwrap_or(!integrated)
                    );
                }
                assert_eq!(
                    options.validate_embedding_resident_scales(false, false).is_ok(),
                    override_value != Some(true)
                );
                assert_eq!(
                    options.validate_embedding_resident_scales(true, false).is_ok(),
                    override_value != Some(true)
                );
                assert!(options.validate_embedding_resident_scales(true, true).is_ok());
            }
        }
    }

    #[test]
    fn cached_disk_rows_reject_resident_table_storage_before_cuda() {
        let options = LoadOptions {
            embedding_table_storage: Some(crate::engram::Storage::Ram),
            embedding_table_cache_bytes: Some(1 << 30),
            ..Default::default()
        };
        assert!(
            options
                .select(&mut [core()], &mut config())
                .unwrap_err()
                .to_string()
                .contains("embedding row cache requires disk table storage")
        );
    }

    #[test]
    fn resident_scales_allow_cached_disk_rows_and_reject_whole_table_ram() {
        let mut options = LoadOptions {
            embedding_table_resident_scales: Some(true),
            embedding_table_cache_bytes: Some(1 << 30),
            ..Default::default()
        };
        options.select(&mut [core()], &mut config()).unwrap();
        options.embedding_table_cache_bytes = Some(0);
        options.embedding_table_storage = Some(crate::engram::Storage::Ram);
        assert!(
            options
                .select(&mut [core()], &mut config())
                .unwrap_err()
                .to_string()
                .contains("resident embedding scales require disk table storage")
        );
    }

    #[test]
    fn offload_identity_separates_selected_state_without_fragmenting_compatible_limits() {
        let mut identities = HashMap::new();
        for concurrency in 1..=4 {
            for drafts in 0..=5 {
                for adaptive in [false, true] {
                    let mut core = core();
                    let mut config = config();
                    config["identity"] = "01".repeat(32).into();
                    LoadOptions {
                        max_concurrency: Some(concurrency),
                        mtp_draft_tokens: Some(drafts),
                        adaptive_verification: Some(adaptive),
                        ..Default::default()
                    }
                    .select(std::slice::from_mut(&mut core), &mut config)
                    .unwrap();
                    let identity = super::super::model::offload_identity(&config).unwrap();
                    assert_ne!(identity, [1; 32]);
                    let state = if drafts == 0 { "ordinary" } else { "mtp" };
                    assert_eq!(*identities.entry(state).or_insert(identity), identity);
                }
            }
        }
        assert_eq!(identities.values().collect::<HashSet<_>>().len(), 2);

        // Legacy copy-only cores ignore copy graphs and map to the ordinary identity.
        let mut copy_core = core();
        for graph in &mut copy_core.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" {
                graph.draft_source = wire::DraftSource::CopyDraft as i32;
            }
        }
        let mut copy_config = config();
        copy_config["identity"] = "01".repeat(32).into();
        copy_config["speculative_proposal_source"] = "copy".into();
        LoadOptions::default()
            .select(std::slice::from_mut(&mut copy_core), &mut copy_config)
            .unwrap();
        assert_eq!(
            super::super::model::offload_identity(&copy_config).unwrap(),
            identities["ordinary"]
        );

        let mut config = config();
        config["identity"] = "01".repeat(32).into();
        config["speculative_fixed_width"] = 1.into();
        LoadOptions::default()
            .select(&mut [core()], &mut config)
            .unwrap();
        assert_eq!(
            super::super::model::offload_identity(&config).unwrap(),
            identities["ordinary"]
        );
        config["identity"] = "02".repeat(32).into();
        assert_ne!(
            super::super::model::offload_identity(&config).unwrap(),
            identities["ordinary"]
        );
    }

    #[test]
    fn offload_identity_respects_default_proposals_and_overridden_fixed_policy() {
        let mut adaptive_config = config();
        adaptive_config["identity"] = "ab".repeat(32).into();
        LoadOptions::default()
            .select(&mut [core()], &mut adaptive_config)
            .unwrap();
        let speculative = super::super::model::offload_identity(&adaptive_config).unwrap();
        adaptive_config["speculative_proposal_source"] = "mtp".into();
        adaptive_config["identity"] = "AB".repeat(32).into();
        assert_eq!(
            super::super::model::offload_identity(&adaptive_config).unwrap(),
            speculative
        );
        for adaptive in [None, Some(false), Some(true)] {
            let mut config = config();
            config["identity"] = "ab".repeat(32).into();
            config["speculative_fixed_width"] = 1.into();
            LoadOptions {
                adaptive_verification: adaptive,
                ..Default::default()
            }
            .select(&mut [core()], &mut config)
            .unwrap();
            assert_eq!(
                super::super::model::offload_identity(&config).unwrap() == speculative,
                adaptive == Some(true)
            );
        }
    }

    #[test]
    fn draft_count_and_verification_width_are_independent_selection_axes() {
        for limit in [3, 5] {
            let mut p = core();
            for drafts in [3, 5] {
                let name = format!("speculative2-mtp{drafts}-verify2");
                p.execution
                    .as_mut()
                    .unwrap()
                    .graphs
                    .push(wire::ExecutionGraph {
                        name: name.clone(),
                        kind: "speculative".into(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: 2,
                        token_capacity: 2,
                        packed_token_capacity: 4,
                        draft_tokens: Some(drafts),
                        verify_tokens: Some(2),
                        draft_source: 1,
                        ..Default::default()
                    });
                p.graphs.push(Graph {
                    name,
                    resource: "graph".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![],
                });
            }
            LoadOptions {
                max_concurrency: Some(2),
                mtp_draft_tokens: Some(limit),
                adaptive_verification: Some(true),
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut config())
            .unwrap();
            let variants: Vec<_> = p
                .execution
                .unwrap()
                .graphs
                .into_iter()
                .filter(|g| {
                    g.kind == "speculative" && g.batch_capacity == 2 && g.verify_tokens == Some(2)
                })
                .collect();
            assert_eq!(variants.len(), 1);
            assert_eq!(variants[0].draft_tokens, Some(limit as u32));
        }
    }

    #[test]
    fn draft_limit_comes_from_draft_declarations_not_verification_capacity() {
        let mut p = core();
        p.execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| g.token_capacity <= 2);
        for graph in &mut p.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" && graph.token_capacity == 2 {
                graph.draft_tokens = Some(5);
            }
        }
        let names: HashSet<_> = p
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|g| g.name.clone())
            .collect();
        p.graphs.retain(|g| names.contains(&g.name));
        let mut config =
            serde_json::json!({"speculative_token_capacity": 24, "speculative_widths": [1,2]});
        LoadOptions {
            mtp_draft_tokens: Some(5),
            adaptive_verification: Some(false),
            ..Default::default()
        }
        .select(std::slice::from_mut(&mut p), &mut config)
        .unwrap();
        assert_eq!(config["speculative_fixed_width"], 2);
        assert!(
            p.execution
                .unwrap()
                .graphs
                .iter()
                .filter(|g| g.kind == "speculative")
                .all(
                    |g| (g.draft_tokens == Some(0) && g.verify_tokens == Some(1))
                        || (g.draft_tokens == Some(5) && g.verify_tokens == Some(2))
                )
        );
    }

    #[test]
    fn every_concurrency_and_width_reduction_selects_only_required_graphs() {
        for concurrency in 1usize..=4 {
            for drafts in 0..=5 {
                for adaptive in [false, true] {
                    let mut cores = vec![core(), core()];
                    let mut config = config();
                    let options = LoadOptions {
                        max_concurrency: Some(concurrency),
                        mtp_draft_tokens: Some(drafts),
                        adaptive_verification: Some(adaptive),
                        ..Default::default()
                    };
                    options.select(&mut cores, &mut config).unwrap();
                    let batches = concurrency.next_power_of_two().ilog2() as usize + 1;
                    let expected = batches
                        * (4 + if adaptive {
                            drafts + 1
                        } else if drafts == 0 {
                            1
                        } else {
                            2
                        });
                    for core in &cores {
                        let execution = core.execution.as_ref().unwrap();
                        assert_eq!(execution.max_active, 4);
                        assert_eq!(execution.input_frame_bytes, 8192);
                        assert_eq!(core.graphs.len(), expected);
                        assert_eq!(core.functions.len(), expected);
                        assert_eq!(core.modules.len(), expected);
                        assert_eq!(core.allocations.len(), 3);
                        assert_eq!(core.allocations[1].name, "mtp-weights");
                        for graph in &core.graphs {
                            assert_eq!(
                                core
                                    .functions
                                    .iter()
                                    .find(|f| f.id == graph.functions[0])
                                    .unwrap()
                                    .module,
                                graph.name
                            );
                        }
                    }
                    assert_eq!(config["max_active"], concurrency);
                    assert_eq!(
                        config["speculative_widths"].as_array().unwrap().len(),
                        if drafts == 0 { 0 } else { 6 }
                    );
                }
            }
        }
    }

    #[test]
    fn invalid_limits_and_missing_graphs_fail_before_resource_loading() {
        for options in [
            LoadOptions {
                max_concurrency: Some(0),
                ..Default::default()
            },
            LoadOptions {
                max_concurrency: Some(5),
                ..Default::default()
            },
            LoadOptions {
                mtp_draft_tokens: Some(6),
                ..Default::default()
            },
        ] {
            assert!(options.select(&mut [core()], &mut config()).is_err());
        }
        let mut p = core();
        p.graphs.retain(|g| g.name != "speculative2x3");
        p.execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| g.name != "speculative2x3");
        let options = LoadOptions {
            mtp_draft_tokens: Some(2),
            adaptive_verification: Some(false),
            ..Default::default()
        };
        assert!(
            options
                .select(&mut [p], &mut config())
                .unwrap_err()
                .to_string()
                .contains("batch 2")
        );
    }

    #[test]
    fn tensor_parallel_catalogs_must_match() {
        let mut cores = vec![core(), core()];
        cores[1].graphs.retain(|g| g.name != "speculative2x3");
        cores[1]
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| g.name != "speculative2x3");
        assert!(
            LoadOptions::default()
                .select(&mut cores, &mut config())
                .unwrap_err()
                .to_string()
                .contains("catalogs differ")
        );
    }

    #[test]
    fn policy_defaults_and_overrides_select_the_recorded_catalog() {
        let mut fixed_config = config();
        fixed_config["speculative_fixed_width"] = 6.into();
        let mut cores = [core()];
        LoadOptions::default()
            .select(&mut cores, &mut fixed_config)
            .unwrap();
        assert_eq!(cores[0].graphs.len(), 18);
        let mut cores = [core()];
        LoadOptions {
            mtp_draft_tokens: Some(2),
            adaptive_verification: Some(true),
            ..Default::default()
        }
        .select(&mut cores, &mut fixed_config)
        .unwrap();
        assert!(fixed_config["speculative_fixed_width"].is_null());
        assert_eq!(cores[0].graphs.len(), 21);
    }

    #[test]
    fn queued_upload_module_survives_batch_selection() {
        for module_name in [
            crate::queued_copy::MODULE_NAME,
            crate::queued_copy::LEGACY_SM89_MODULE_NAME,
        ] {
            let mut core = core();
            core.modules.push(Module {
                name: module_name.into(),
                file: "uploads.cubin".into(),
                globals: vec![],
            });
            let mut cores = [core];
            LoadOptions { max_concurrency: Some(1), ..Default::default() }
                .select(&mut cores, &mut config()).unwrap();
            assert!(cores[0].modules.iter().any(|m| m.name == module_name));
        }
    }

    #[test]
    fn globals_remain_even_when_their_module_has_no_selected_kernel() {
        let mut core = core();
        core.modules.push(Module {
            name: "data".into(),
            file: "data.cubin".into(),
            globals: vec![Global {
                symbol: "weights".into(),
                file: "weights.bin".into(),
                nbytes: 8,
                relocations: vec![],
            }],
        });
        let mut cores = [core];
        LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores, &mut config())
        .unwrap();
        assert_eq!(cores[0].graphs.len(), 5);
        assert_eq!(cores[0].modules.len(), 6);
        assert_eq!(cores[0].modules.last().unwrap().name, "data");
    }

    #[test]
    fn pinned_zero_selects_ordinary_operations_and_disables_draft_scheduling() {
        for adaptive in [None, Some(false), Some(true)] {
            let mut p = core();
            let mut config = config();
            config["history_drafts"] = true.into();
            LoadOptions {
                mtp_draft_tokens: Some(0),
                adaptive_verification: adaptive,
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut config)
            .unwrap();
            assert_eq!(config["speculative_widths"], serde_json::json!([]));
            assert!(config["speculative_fixed_width"].is_null());
            assert!(config.get("history_drafts").is_none());
            assert!(
                p.execution
                    .as_ref()
                    .unwrap()
                    .graphs
                    .iter()
                    .all(|g| g.speculation_enabled == Some(false))
            );
            assert_eq!(
                p.execution
                    .as_ref()
                    .unwrap()
                    .graphs
                    .iter()
                    .filter(|g| g.kind == "decode")
                    .count(),
                3
            );
        }
        let mut config = config();
        config["speculative_fixed_width"] = 1.into();
        LoadOptions::default()
            .select(&mut [core()], &mut config)
            .unwrap();
        assert_eq!(config["speculative_widths"], serde_json::json!([]));
    }

    #[test]
    fn pinned_zero_requires_ordinary_decode_instead_of_using_speculative_width_one() {
        let mut p = core();
        let names: HashSet<_> = p
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .filter(|g| g.kind == "decode")
            .map(|g| g.name.clone())
            .collect();
        p.execution
            .as_mut()
            .unwrap()
            .graphs
            .retain(|g| !names.contains(&g.name));
        p.graphs.retain(|g| !names.contains(&g.name));
        let error = LoadOptions {
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut [p], &mut config())
        .unwrap_err();
        assert!(error.to_string().contains("lacks decode graph"));
    }

    #[test]
    fn prefill_selection_matches_the_decode_mode() {
        for drafts in [0, 5] {
            let mut p = core();
            for enabled in [false, true] {
                let name = format!("prefill64-{enabled}");
                p.execution
                    .as_mut()
                    .unwrap()
                    .graphs
                    .push(wire::ExecutionGraph {
                        name: name.clone(),
                        kind: "prefill".into(),
                        sampling_mode: "general".into(),
                        estimated_duration_ns: 1000,
                        batch_capacity: 1,
                        token_capacity: 64,
                        speculation_enabled: Some(enabled),
                        ..Default::default()
                    });
                p.graphs.push(Graph {
                    name,
                    resource: "prefill".into(),
                    node_count: 1,
                    edge_count: 0,
                    flags: 0,
                    functions: vec![0],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![],
                });
            }
            LoadOptions {
                mtp_draft_tokens: Some(drafts),
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut config())
            .unwrap();
            let selected: Vec<_> = p
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .filter(|g| g.kind == "prefill")
                .collect();
            assert_eq!(selected.len(), 1);
            assert_eq!(selected[0].speculation_enabled, Some(drafts > 0));
        }
    }
    fn mixed_core() -> Core {
        let mut p = core();
        for enabled in [false, true] {
            for prefill in [64, 512] {
                for width in if enabled { vec![1, 3, 6] } else { vec![1] } {
                    let name = format!("mixed-4-{prefill}-{width}-{enabled}");
                    p.execution
                        .as_mut()
                        .unwrap()
                        .graphs
                        .push(wire::ExecutionGraph {
                            name: name.clone(),
                            kind: "mixed".into(),
                            sampling_mode: "general".into(),
                            batch_capacity: 4,
                            token_capacity: width,
                            prefill_capacity: prefill,
                            speculation_enabled: Some(enabled),
                            draft_tokens: enabled.then_some(width as u32 - 1),
                            verify_tokens: enabled.then_some(width as u32),
                            draft_source: if enabled { 1 } else { 0 },
                            ..Default::default()
                        });
                    p.graphs.push(Graph {
                        name,
                        resource: "mixed".into(),
                        node_count: 1,
                        edge_count: 0,
                        flags: 0,
                        functions: vec![0],
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                        allocations: vec![],
                    });
                }
            }
        }
        p
    }

    #[test]
    fn mixed_selection_preserves_prompt_variants_and_applies_decode_limits() {
        for (drafts, adaptive, widths) in [
            (0, true, vec![1]),
            (2, true, vec![1, 3]),
            (2, false, vec![1, 3]),
        ] {
            let mut p = mixed_core();
            let mut c = config();
            c["prefill_chunk_size"] = 512.into();
            LoadOptions {
                mtp_draft_tokens: Some(drafts),
                adaptive_verification: Some(adaptive),
                ..Default::default()
            }
            .select(std::slice::from_mut(&mut p), &mut c)
            .unwrap();
            let mixed: Vec<_> = p
                .execution
                .as_ref()
                .unwrap()
                .graphs
                .iter()
                .filter(|g| g.kind == "mixed")
                .collect();
            assert_eq!(mixed.len(), 2 * widths.len());
            for prefill in [64, 512] {
                for &width in &widths {
                    let graph = mixed
                        .iter()
                        .find(|g| g.prefill_capacity == prefill && g.token_capacity == width)
                        .unwrap();
                    assert_eq!(graph.speculation_enabled, Some(drafts > 0));
                    assert_eq!(graph.packed_tokens(), prefill + 3 * width);
                }
            }
        }
    }

    #[test]
    fn mixed_selection_rejects_rank_shape_mismatch_and_invalid_mode() {
        let mut ranks = [mixed_core(), mixed_core()];
        let mut c = config();
        c["prefill_chunk_size"] = 512.into();
        ranks[1]
            .execution
            .as_mut()
            .unwrap()
            .graphs
            .iter_mut()
            .find(|g| g.kind == "mixed" && g.speculation_enabled == Some(true))
            .unwrap()
            .prefill_capacity = 128;
        assert!(
            LoadOptions::default()
                .select(&mut ranks, &mut c)
                .unwrap_err()
                .to_string()
                .contains("catalogs differ")
        );
        for mutation in 0..4 {
            let mut p = mixed_core();
            let g = p
                .execution
                .as_mut()
                .unwrap()
                .graphs
                .iter_mut()
                .find(|g| g.kind == "mixed")
                .unwrap();
            match mutation {
                0 => g.speculation_enabled = None,
                1 => g.token_capacity = 3,
                2 => g.prefill_capacity = 65,
                _ => g.prefill_capacity = 1024,
            }
            let mut c = config();
            c["prefill_chunk_size"] = 512.into();
            assert!(LoadOptions::default().select(&mut [p], &mut c).is_err());
        }
    }

    fn refresh_graph_resources(core: &mut Core) {
        core.graphs = core.execution.as_ref().unwrap().graphs.iter().map(|graph| Graph {
            name: graph.name.clone(), flags: 0, resource: graph.name.clone(),
            node_count: 1, edge_count: 0, functions: vec![0],
            min_compute_sms: 0, max_cluster_size: 0,
            allocations: vec![],
        }).collect();
    }

    fn round_core(active: usize, budget: usize, confidence: bool) -> Core {
        let mut core = core();
        let execution = core.execution.as_mut().unwrap();
        execution.max_active = active as u64;
        execution.graphs.retain(|graph| graph.kind != "speculative" && graph.batch_capacity <= active.next_power_of_two() as u64);
        let state_templates: Vec<_> = execution.graphs.iter().filter(|graph| graph.batch_capacity == 4).cloned().collect();
        for batch in [8u64, 16, 32, 64].into_iter().filter(|batch| *batch <= active.next_power_of_two() as u64) {
            for template in &state_templates {
                let mut graph = template.clone();
                graph.name = format!("{}-b{batch}-{:?}", graph.kind, graph.speculation_enabled);
                graph.batch_capacity = batch;
                execution.graphs.push(graph);
            }
        }
        for batch in [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 64].into_iter().filter(|batch| *batch <= active.next_power_of_two()) {
            execution.graphs.push(wire::ExecutionGraph {
                name: format!("round-b{batch}-d0-w1-p{batch}"), kind: "speculative".into(),
                sampling_mode: "general".into(), batch_capacity: batch as u64,
                token_capacity: 1, packed_token_capacity: batch as u64,
                draft_tokens: Some(0), verify_tokens: Some(1), draft_source: 1,
                ..Default::default()
            });
            for depth in [1u32, 3, 5] {
                for rows in batch..=(batch * 6).min(budget) {
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("round-b{batch}-d{depth}-w6-p{rows}"), kind: "speculative".into(),
                        sampling_mode: "general".into(), batch_capacity: batch as u64,
                        token_capacity: 6, packed_token_capacity: rows as u64,
                        draft_tokens: Some(depth), verify_tokens: Some(6), draft_source: 1,
                        confidence_width: if confidence { depth } else { 0 },
                        ..Default::default()
                    });
                }
            }
        }
        refresh_graph_resources(&mut core);
        core
    }

    fn round_config(budget: usize) -> Value {
        serde_json::json!({"speculative_token_capacity": budget, "speculative_widths": [1,6]})
    }

    #[test]
    fn every_count_in_a_batch_range_selects_the_same_resources_up_to_32_slots() {
        let maximum = 32;
        let mut core = round_core(maximum, 48, false);
        LoadOptions::default()
            .select(std::slice::from_mut(&mut core), &mut round_config(48))
            .unwrap();
        let ranges = batch_catalog_ranges(&core, maximum);
        assert_eq!(ranges.first().unwrap().0, 1);
        assert_eq!(ranges.last().unwrap().1, maximum);
        assert!(ranges.len() < maximum);
        let catalog = BatchCatalog::take(&mut core);
        let mut previous = HashSet::new();
        let mut expected = 1;
        for (first, last) in ranges {
            assert_eq!(first, expected);
            let mut at_first = None;
            for slots in first..=last {
                catalog.select(&mut core, slots, None).unwrap();
                let names: HashSet<_> = core.graphs.iter().map(|g| g.name.clone()).collect();
                if let Some(ref names_at_first) = at_first {
                    assert_eq!(&names, names_at_first);
                } else {
                    assert!(previous.is_subset(&names) && previous != names);
                    at_first = Some(names);
                }
                expected += 1;
            }
            previous = at_first.unwrap();
        }
        assert_eq!(expected, maximum + 1);
    }

    #[test]
    fn complete_round_selection_uses_true_captured_depth_and_retains_wide_targets() {
        for requested in [1usize, 2, 3, 4, 5] {
            let mut ranks = [round_core(8, 48, true), round_core(8, 48, true)];
            LoadOptions { mtp_draft_tokens: Some(requested), ..Default::default() }
                .select(&mut ranks, &mut round_config(48)).unwrap();
            let expected = [1, 3, 5].into_iter().filter(|depth| *depth <= requested).max().unwrap() as u32;
            for core in ranks {
                let graphs = &core.execution.unwrap().graphs;
                for batch in [1u64, 2, 4, 8] {
                    let rounds: Vec<_> = graphs.iter().filter(|graph| graph.kind == "speculative" && graph.batch_capacity == batch).collect();
                    assert!(rounds.iter().any(|graph| graph.token_capacity == 1 && graph.draft_tokens == Some(0) && graph.packed_token_capacity == batch));
                    assert!(rounds.iter().filter(|graph| graph.token_capacity > 1).all(|graph| graph.token_capacity == 6 && graph.draft_tokens == Some(expected) && graph.confidence_width == expected));
                    assert!(rounds.iter().any(|graph| graph.token_capacity == 6));
                }
            }
        }
    }

    #[test]
    fn exact_and_maximum_round_budgets_preserve_partial_and_pending_only_geometry() {
        for active in [1usize, 3, 8, 32] {
            for budget in [1usize, 3, 7, 8, 9, 24, 32, 128] {
                for exact in [false, true] {
                    let mut ranks = [round_core(active, 128, false), round_core(active, 128, false)];
                    let options = LoadOptions {
                        mtp_verification_token_budget: exact.then_some(budget),
                        mtp_max_verification_token_budget: (!exact).then_some(budget),
                        ..Default::default()
                    };
                    let mut config = round_config(128);
                    options.select(&mut ranks, &mut config).unwrap();
                    assert_eq!(config["speculative_token_capacity"], budget);
                    for core in ranks {
                        let graphs = &core.execution.unwrap().graphs;
                        for batch in [1usize, 2, 4, 6, 8, 12, 16, 24, 32, 64].into_iter().filter(|batch| *batch <= active.next_power_of_two()) {
                            assert!(graphs.iter().any(|graph| graph.kind == "speculative" && graph.batch_capacity == batch as u64 && graph.token_capacity == 1 && graph.draft_tokens == Some(0)));
                            let rows: BTreeSet<_> = graphs.iter().filter(|graph| graph.kind == "speculative" && graph.batch_capacity == batch as u64 && graph.token_capacity == 6).map(|graph| graph.packed_token_capacity as usize).collect();
                            let upper = budget.min(batch * 6);
                            let expected: BTreeSet<_> = if upper < batch { BTreeSet::new() }
                                else if exact { [upper].into_iter().collect() }
                                else { (batch..=upper).collect() };
                            assert_eq!(rows, expected, "active={active} budget={budget} batch={batch} exact={exact}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn budget_selection_preserves_captured_limits_and_concurrency_reductions() {
        for concurrency in 1usize..=8 {
            for exact in [false, true] {
                let mut core = round_core(8, 9, true);
                LoadOptions {
                    max_concurrency: Some(concurrency),
                    mtp_verification_token_budget: exact.then_some(9),
                    mtp_max_verification_token_budget: (!exact).then_some(24),
                    ..Default::default()
                }.select(std::slice::from_mut(&mut core), &mut round_config(9)).unwrap();
                assert!(core.execution.unwrap().graphs.iter().all(|graph|
                    graph.batch_capacity <= concurrency.next_power_of_two() as u64
                    && (graph.kind != "speculative" || graph.token_capacity == 1 || graph.packed_token_capacity <= 9)));
            }
        }
    }

    #[test]
    fn round_budgets_reject_missing_required_shapes_on_either_rank() {
        for exact in [false, true] {
            for rank in [0usize, 1] {
                for width in [1, 6] {
                    let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
                    ranks[rank].execution.as_mut().unwrap().graphs.retain(|graph|
                        !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.token_capacity == width));
                    refresh_graph_resources(&mut ranks[rank]);
                    let error = LoadOptions {
                        mtp_verification_token_budget: exact.then_some(24),
                        mtp_max_verification_token_budget: (!exact).then_some(24),
                        ..Default::default()
                    }.select(&mut ranks, &mut round_config(48)).unwrap_err().to_string();
                    assert!(error.contains(&format!("rank {rank}")) && error.contains("batch 4"), "{error}");
                }
            }
        }
        let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
        ranks[1].execution.as_mut().unwrap().graphs.retain(|graph|
            !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.packed_token_capacity == 7));
        refresh_graph_resources(&mut ranks[1]);
        assert!(LoadOptions { mtp_max_verification_token_budget: Some(24), ..Default::default() }
            .select(&mut ranks, &mut round_config(48)).unwrap_err().to_string().contains("catalogs differ"));
    }

    #[test]
    fn exact_budget_requires_its_capacity_while_maximum_budget_keeps_other_captures() {
        for rank in [0usize, 1] {
            let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
            ranks[rank].execution.as_mut().unwrap().graphs.retain(|graph|
                !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.packed_token_capacity == 24));
            refresh_graph_resources(&mut ranks[rank]);
            let error = LoadOptions { mtp_verification_token_budget: Some(24), ..Default::default() }
                .select(&mut ranks, &mut round_config(48)).unwrap_err().to_string();
            assert!(error.contains(&format!("rank {rank}")) && error.contains("batch 4"), "{error}");
        }
        let mut core = round_core(8, 48, false);
        core.execution.as_mut().unwrap().graphs.retain(|graph|
            !(graph.kind == "speculative" && graph.batch_capacity == 4 && graph.packed_token_capacity == 24));
        refresh_graph_resources(&mut core);
        LoadOptions { mtp_max_verification_token_budget: Some(24), ..Default::default() }
            .select(std::slice::from_mut(&mut core), &mut round_config(48)).unwrap();
        let rows: BTreeSet<_> = core.execution.unwrap().graphs.into_iter().filter(|graph|
            graph.kind == "speculative" && graph.batch_capacity == 4 && graph.token_capacity == 6)
            .map(|graph| graph.packed_token_capacity).collect();
        assert_eq!(rows, (4..24).collect());
    }

    #[test]
    fn no_head_and_confidence_rounds_preserve_their_readback_contracts() {
        for confidence in [false, true] {
            let mut core = round_core(8, 48, confidence);
            LoadOptions::default().select(std::slice::from_mut(&mut core), &mut round_config(48)).unwrap();
            assert!(core.execution.unwrap().graphs.iter().filter(|graph| graph.kind == "speculative")
                .all(|graph| graph.confidence_width == if confidence { graph.draft_tokens.unwrap() } else { 0 }));
        }
        let mut ranks = [round_core(8, 48, false), round_core(8, 48, true)];
        assert!(LoadOptions::default().select(&mut ranks, &mut round_config(48)).unwrap_err().to_string().contains("catalogs differ"));
    }

    #[test]
    fn execution_abi_labels_do_not_reject_core_selection() {
        for rank in [0usize, 1] {
            for abi in [0, 1, 2, 3, 4, 5, 6, 7, u32::MAX] {
                let mut ranks = [round_core(8, 48, false), round_core(8, 48, false)];
                ranks[rank].execution.as_mut().unwrap().abi_version = abi;
                LoadOptions::default().select(&mut ranks, &mut round_config(48)).unwrap();
            }
        }
    }

    #[test]
    fn malformed_rounds_reject_before_loading() {
        assert!(LoadOptions { mtp_verification_token_budget: Some(24), ..Default::default() }
            .select(&mut [round_core(8, 9, false)], &mut round_config(9)).is_err());
        for mutation in 0..10 {
            let mut core = round_core(8, 48, true);
            let graph = core.execution.as_mut().unwrap().graphs.iter_mut()
                .find(|graph| graph.kind == "speculative" && graph.batch_capacity == 4 && graph.token_capacity == 6).unwrap();
            match mutation {
                0 => graph.packed_token_capacity = 0,
                1 => graph.packed_token_capacity = graph.batch_capacity - 1,
                2 => graph.packed_token_capacity = graph.batch_capacity * graph.token_capacity + 1,
                3 => graph.draft_tokens = None,
                4 => graph.draft_tokens = Some(16),
                5 => graph.verify_tokens = Some(5),
                6 => graph.confidence_width = 7,
                7 => graph.draft_source = 0,
                8 => graph.kind = "proposal".into(),
                _ => graph.kind = "verification".into(),
            }
            assert!(LoadOptions::default().select(&mut [core], &mut round_config(48)).is_err());
        }
    }

    #[test]
    fn round_budget_options_require_positive_adaptive_speculation() {
        for options in [
            LoadOptions { mtp_verification_token_budget: Some(0), ..Default::default() },
            LoadOptions { mtp_max_verification_token_budget: Some(0), ..Default::default() },
            LoadOptions { mtp_verification_token_budget: Some(8), mtp_draft_tokens: Some(0), ..Default::default() },
            LoadOptions { mtp_max_verification_token_budget: Some(8), adaptive_verification: Some(false), ..Default::default() },
            LoadOptions { mtp_verification_token_budget: Some(8), mtp_max_verification_token_budget: Some(8), ..Default::default() },
        ] {
            assert!(options.select(&mut [round_core(8, 48, false)], &mut round_config(48)).is_err());
        }
    }
    #[test]
    fn captured_row_budget_below_verification_width_selects_without_relabeling() {
        for budget in [1usize, 3] {
            let mut core = round_core(8, budget, false);
            let mut config = round_config(budget);
            LoadOptions::default().select(std::slice::from_mut(&mut core), &mut config).unwrap();
            let rounds: Vec<_> = core.execution.unwrap().graphs.into_iter()
                .filter(|graph| graph.kind == "speculative" && graph.token_capacity > 1).collect();
            assert!(!rounds.is_empty());
            assert!(rounds.iter().all(|graph| graph.draft_tokens == Some(5)
                && graph.token_capacity == 6 && graph.packed_token_capacity <= budget as u64));
            assert_eq!(config["speculative_token_capacity"], budget);
            assert_eq!(config["speculative_widths"], serde_json::json!([1, 6]));
        }
    }

    #[test]
    fn width_one_rounds_require_zero_actual_proposal_work() {
        for depth in [1, 7] {
            let mut core = core();
            core.execution.as_mut().unwrap().graphs.iter_mut()
                .find(|graph| graph.kind == "speculative" && graph.token_capacity == 1).unwrap().draft_tokens = Some(depth);
            assert!(LoadOptions::default().select(&mut [core], &mut config()).is_err());
        }
    }

    #[test]
    fn malformed_explicit_fixed_width_rejects_even_with_an_adaptive_override() {
        for value in [serde_json::json!("6"), serde_json::json!(-1), serde_json::json!(2.5),
            serde_json::json!(true), serde_json::json!([]), serde_json::json!({})] {
            for adaptive in [None, Some(false), Some(true)] {
                let mut configuration = config();
                configuration["speculative_fixed_width"] = value.clone();
                let error = LoadOptions { adaptive_verification: adaptive, ..Default::default() }
                    .select(&mut [core()], &mut configuration).unwrap_err().to_string();
                assert!(error.contains("speculative_fixed_width must be an integer or null"), "{error}");
            }
        }
    }

    fn host_wide_round_core() -> Core {
        let mut core = round_core(4, 24, false);
        core.execution.as_mut().unwrap().graphs.retain(|graph|
            graph.kind != "speculative" || graph.token_capacity == 1 || graph.draft_tokens == Some(5));
        for graph in &mut core.execution.as_mut().unwrap().graphs {
            if graph.kind == "speculative" && graph.token_capacity > 1 {
                graph.token_capacity = 8;
                graph.verify_tokens = Some(8);
                graph.name = graph.name.replace("-w6-", "-w8-");
            }
        }
        refresh_graph_resources(&mut core);
        core
    }

    #[test]
    fn fixed_host_rounds_keep_actual_width_independently_of_draft_depth() {
        for fixed in [None, Some(8)] {
            let mut configuration = serde_json::json!({"speculative_widths": [1,8], "speculative_token_capacity": 24,
                "speculative_fixed_width": fixed});
            let mut ranks = [host_wide_round_core(), host_wide_round_core()];
            LoadOptions { mtp_draft_tokens: Some(5), adaptive_verification: Some(false), ..Default::default() }
                .select(&mut ranks, &mut configuration).unwrap();
            assert_eq!(configuration["speculative_fixed_width"], 8);
            for core in ranks {
                let rounds: Vec<_> = core.execution.unwrap().graphs.into_iter()
                    .filter(|graph| graph.kind == "speculative" && graph.token_capacity > 1).collect();
                assert!(!rounds.is_empty());
                assert!(rounds.iter().all(|graph| graph.token_capacity == 8 && graph.verify_tokens == Some(8)
                    && graph.draft_tokens == Some(5) && graph.confidence_width == 0));
            }
        }
    }

    #[test]
    fn explicit_fixed_width_is_not_replaced_by_a_smaller_captured_width() {
        let mut configuration = config();
        configuration["speculative_fixed_width"] = 6.into();
        let error = LoadOptions { mtp_draft_tokens: Some(1), adaptive_verification: Some(false), ..Default::default() }
            .select(&mut [core()], &mut configuration).unwrap_err().to_string();
        assert!(error.contains("no captured speculative width fits"), "{error}");
        assert_eq!(configuration["speculative_fixed_width"], 6);
    }

    #[test]
    fn unsupported_positive_draft_limit_rejects_without_selecting_ordinary_decode() {
        for adaptive in [false, true] {
            for budget in [1, 24] {
                let make_core = || {
                    let mut core = host_wide_round_core();
                    core.execution.as_mut().unwrap().graphs.retain(|graph|
                        graph.kind != "speculative" || graph.token_capacity == 1 || graph.packed_token_capacity <= budget);
                    refresh_graph_resources(&mut core);
                    core
                };
                let mut configuration = serde_json::json!({"speculative_widths": [1,8], "speculative_token_capacity": budget});
                let error = LoadOptions { mtp_draft_tokens: Some(1), adaptive_verification: Some(adaptive), ..Default::default() }
                    .select(&mut [make_core()], &mut configuration).unwrap_err().to_string();
                assert!(error.contains("no captured speculative width fits"), "{error}");
                LoadOptions { mtp_draft_tokens: Some(0), adaptive_verification: Some(adaptive), ..Default::default() }
                    .select(&mut [make_core()], &mut configuration).unwrap();
                assert_eq!(configuration["speculative_widths"], serde_json::json!([]));
            }
        }
    }

    #[test]
    fn eligible_widths_follow_covering_max_batch_instead_of_next_power_of_two() {
        // Core declares intermediate bucket 6 alongside 8; selecting max_concurrency=5 retains
        // batches <= 6 and drops batch 8, so a width present only on batch 8 must not be eligible.
        let mut core = host_wide_round_core();
        core.execution.as_mut().unwrap().max_active = 8;
        let graphs = &mut core.execution.as_mut().unwrap().graphs;
        let template_spec_w1 = graphs.iter().find(|g| g.kind == "speculative" && g.batch_capacity == 1 && g.token_capacity == 1).unwrap().clone();
        let template_spec_w8 = graphs.iter().find(|g| g.kind == "speculative" && g.batch_capacity == 1 && g.token_capacity == 8).unwrap().clone();
        for batch in [6u64, 8] {
            for kind in ["init", "restore", "snapshot", "resume"] {
                let mut g = graphs.iter().find(|g| g.kind == kind && g.batch_capacity == 1).unwrap().clone();
                g.name = format!("{kind}-b{batch}");
                g.batch_capacity = batch;
                graphs.push(g);
            }
            let mut spec_w1 = template_spec_w1.clone();
            spec_w1.name = format!("spec-b{batch}-w1");
            spec_w1.batch_capacity = batch;
            spec_w1.packed_token_capacity = batch;
            graphs.push(spec_w1);
        }
        // Place wider speculative width 8 ONLY on batch 8 (above max_batch=6 for active=5).
        graphs.retain(|g| g.kind != "speculative" || g.token_capacity == 1);
        let mut spec_b8_w8 = template_spec_w8;
        spec_b8_w8.name = "spec-b8-w8".into();
        spec_b8_w8.batch_capacity = 8;
        spec_b8_w8.packed_token_capacity = 64;
        graphs.push(spec_b8_w8);
        refresh_graph_resources(&mut core);
        let mut configuration = serde_json::json!({
            "speculative_widths": [1, 8],
            "speculative_token_capacity": 64
        });
        let error = LoadOptions {
            max_concurrency: Some(5),
            mtp_draft_tokens: Some(5),
            adaptive_verification: Some(false),
            ..Default::default()
        }
        .select(&mut [core], &mut configuration)
        .unwrap_err()
        .to_string();
        assert!(error.contains("no captured speculative width fits"), "{error}");
    }

    #[test]
    fn packed_prefill_selection_validates_geometry_and_filters_by_max_concurrency() {
        let make_core = |packed_graphs: &[(u64, u64, u64, &str)]| {
            let mut core = host_wide_round_core();
            core.execution.as_mut().unwrap().max_active = 8;
            let graphs = &mut core.execution.as_mut().unwrap().graphs;
            for batch in [4u64, 8] {
                for kind in ["init", "restore", "snapshot", "resume", "decode"] {
                    if graphs.iter().any(|g| g.kind == kind && g.batch_capacity == batch) {
                        continue;
                    }
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == kind && g.batch_capacity == 1)
                        .unwrap()
                        .clone();
                    g.name = format!("{kind}-b{batch}");
                    g.batch_capacity = batch;
                    graphs.push(g);
                }
            }
            let base_prefill = graphs
                .iter()
                .find(|g| g.kind == "prefill" && g.batch_capacity == 1)
                .cloned()
                .unwrap_or_else(|| {
                    let mut g = graphs
                        .iter()
                        .find(|g| g.kind == "decode" && g.batch_capacity == 1)
                        .unwrap()
                        .clone();
                    g.name = "prefill-b1-w1024".into();
                    g.kind = "prefill".into();
                    g.batch_capacity = 1;
                    g.token_capacity = 1024;
                    g.packed_token_capacity = 0;
                    g.speculation_enabled = None;
                    g.draft_tokens = None;
                    g.verify_tokens = None;
                    g.draft_source = 0;
                    graphs.push(g.clone());
                    g
                });
            for &(batch, width, packed, kind) in packed_graphs {
                let mut g = base_prefill.clone();
                g.name = format!("{kind}-b{batch}-w{width}-p{packed}");
                g.kind = kind.into();
                g.batch_capacity = batch;
                g.token_capacity = width;
                g.packed_token_capacity = packed;
                graphs.push(g);
            }
            refresh_graph_resources(&mut core);
            core
        };

        let valid_specs = [
            (4, 128, 512, "terminal_prefill"),
            (8, 128, 1024, "terminal_prefill"),
            (4, 128, 512, "prefill"),
        ];

        let make_cfg = || {
            serde_json::json!({
                "prefill_chunk_size": 1024,
                "speculative_widths": [1, 8],
                "speculative_token_capacity": 24
            })
        };

        // max_concurrency=8 retains all packed prefill graphs.
        let mut cores_c8 = [make_core(&valid_specs)];
        let mut cfg = make_cfg();
        LoadOptions {
            max_concurrency: Some(8),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores_c8, &mut cfg)
        .unwrap();

        // max_concurrency=4 retains B=4 packed prefill and drops B=8.
        let mut cores_c4 = [make_core(&valid_specs)];
        let mut cfg_c4 = make_cfg();
        LoadOptions {
            max_concurrency: Some(4),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores_c4, &mut cfg_c4)
        .unwrap();
        let kept_c4: Vec<_> = cores_c4[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .filter(|g| {
                matches!(g.kind.as_str(), "prefill" | "terminal_prefill") && g.batch_capacity >= 2
            })
            .map(|g| (g.kind.as_str(), g.batch_capacity, g.packed_token_capacity))
            .collect();
        assert_eq!(
            kept_c4,
            vec![("terminal_prefill", 4, 512), ("prefill", 4, 512)]
        );

        // max_concurrency=1 drops all B >= 2 packed prefill graphs while keeping B == 1 prefill.
        let mut cores_c1 = [make_core(&valid_specs)];
        let mut cfg_c1 = make_cfg();
        LoadOptions {
            max_concurrency: Some(1),
            mtp_draft_tokens: Some(0),
            ..Default::default()
        }
        .select(&mut cores_c1, &mut cfg_c1)
        .unwrap();
        assert!(cores_c1[0].execution.as_ref().unwrap().graphs.iter().all(|g| {
            !(matches!(g.kind.as_str(), "prefill" | "terminal_prefill") && g.batch_capacity >= 2)
        }));
        assert!(cores_c1[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .any(|g| g.kind == "prefill" && g.batch_capacity == 1));

        // Malformed packed prefill geometry (unaligned P, P > prefill_chunk_size, W > P) fails.
        for bad in [
            (4, 128, 96, "terminal_prefill"),
            (4, 512, 2048, "terminal_prefill"),
            (4, 256, 128, "prefill"),
        ] {
            let bad_core = make_core(&[bad]);
            let mut bad_cfg = make_cfg();
            assert!(
                LoadOptions {
                    max_concurrency: Some(8),
                    mtp_draft_tokens: Some(0),
                    ..Default::default()
                }
                .select(&mut [bad_core], &mut bad_cfg)
                .is_err(),
                "expected malformed packed prefill {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn diffusion_selection_validates_aspect_ratios_exclusivity_offload_and_batch_reduction() {
        let make_diffusion_core = || {
            let mut execution = wire::Execution {
                abi_version: crate::execution::ABI_VERSION,
                max_active: 4,
                input_frame_bytes: 8192,
                ..Default::default()
            };
            for batch in [1u64, 2, 4] {
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("encode_b{batch}"),
                    kind: "diffusion_encode".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: batch,
                    token_capacity: 512,
                    ..Default::default()
                });
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("denoise_b{batch}_t2048"),
                    kind: "diffusion_denoise".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: batch,
                    token_capacity: 2048,
                    ..Default::default()
                });
                // Two aspect ratios sharing batch_capacity and token_capacity=2048.
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("decode_b{batch}_1024x512"),
                    kind: "diffusion_decode".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: batch,
                    token_capacity: 2048,
                    output_bindings: vec![wire::OutputReadback {
                        buffer_name: "rgb_landscape".into(),
                        rank_zero_only: true,
                    }],
                    ..Default::default()
                });
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("decode_b{batch}_512x1024"),
                    kind: "diffusion_decode".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: batch,
                    token_capacity: 2048,
                    output_bindings: vec![wire::OutputReadback {
                        buffer_name: "rgb_portrait".into(),
                        rank_zero_only: true,
                    }],
                    ..Default::default()
                });
            }
            let graphs = execution
                .graphs
                .iter()
                .enumerate()
                .map(|(function, g)| Graph {
                    name: g.name.clone(),
                    flags: 0,
                    resource: g.name.clone(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![function],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![],
                })
                .collect();
            let functions = execution
                .graphs
                .iter()
                .enumerate()
                .map(|(id, g)| Function {
                    id,
                    module: g.name.clone(),
                    symbol: "kernel".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                })
                .collect();
            let modules = execution
                .graphs
                .iter()
                .map(|g| Module {
                    name: g.name.clone(),
                    file: format!("{}.cubin", g.name),
                    globals: vec![],
                })
                .collect();
            Core {
                resources: std::collections::HashMap::new(),
                events: vec![],
                architecture: [12, 0],
                graphs,
                functions,
                modules,
                execution: Some(execution),
                context: Context::default(),
                strided_initializers: vec![],
                external_extents: vec![],
                reservations: vec![],
                allocations: vec![],
            }
        };

        // Select max_concurrency=2 across 2 ranks: retains batches 1 and 2, drops batch 4.
        let mut ranks = [make_diffusion_core(), make_diffusion_core()];
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        let active = LoadOptions {
            max_concurrency: Some(2),
            ..Default::default()
        }
        .select(&mut ranks, &mut cfg)
        .unwrap();
        assert_eq!(active, 2);
        assert_eq!(ranks[0].execution.as_ref().unwrap().graphs.len(), 8);
        assert!(ranks[0].execution.as_ref().unwrap().graphs.iter().all(|g| g.batch_capacity <= 2));

        // Further batch reduction to 1 retains only batch 1 graphs (4 graphs).
        assert!(reduce_batch_catalog(&mut ranks[0], 1, None).unwrap());
        assert_eq!(ranks[0].execution.as_ref().unwrap().graphs.len(), 4);

        // Rank catalog rejects differing output_bindings across ranks.
        let mut mismatched = [make_diffusion_core(), make_diffusion_core()];
        mismatched[1].execution.as_mut().unwrap().graphs[2].output_bindings[0].buffer_name =
            "rgb_other".into();
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert!(LoadOptions::default().select(&mut mismatched, &mut cfg).is_err());

        let mut mismatched_rank_zero = [make_diffusion_core(), make_diffusion_core()];
        mismatched_rank_zero[1].execution.as_mut().unwrap().graphs[2].output_bindings[0]
            .rank_zero_only = false;
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert!(LoadOptions::default().select(&mut mismatched_rank_zero, &mut cfg).is_err());

        // Multi-rank selection keeps rank_zero_only = false when every rank declares the
        // same bindings and flags; ranks that disagree on the flag were rejected above.
        let mut peer_readback = [make_diffusion_core(), make_diffusion_core()];
        for rank in &mut peer_readback {
            rank.execution.as_mut().unwrap().graphs[2].output_bindings[0].rank_zero_only = false;
        }
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        LoadOptions::default()
            .select(&mut peer_readback, &mut cfg)
            .unwrap();
        for rank in &peer_readback {
            let decode = &rank.execution.as_ref().unwrap().graphs[2];
            assert_eq!(decode.name, "decode_b1_1024x512");
            assert!(!decode.output_bindings[0].rank_zero_only);
        }
        // A multi-host rank selects the same core through an explicit cluster_rank.
        let mut cluster_peer_readback = make_diffusion_core();
        cluster_peer_readback.execution.as_mut().unwrap().graphs[2].output_bindings[0]
            .rank_zero_only = false;
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        LoadOptions {
            cluster_rank: Some(0),
            ..Default::default()
        }
        .select(&mut [cluster_peer_readback], &mut cfg)
        .unwrap();

        let mut single_rank_peer_flag = make_diffusion_core();
        single_rank_peer_flag.execution.as_mut().unwrap().graphs[2].output_bindings[0]
            .rank_zero_only = false;
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert_eq!(
            LoadOptions::default()
                .select(&mut [single_rank_peer_flag], &mut cfg)
                .unwrap(),
            4
        );

        // Diffusion graphs accept speculation_enabled = Some(false) and reject Some(true).
        let mut explicit_false = make_diffusion_core();
        explicit_false.execution.as_mut().unwrap().graphs[0].speculation_enabled = Some(false);
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert_eq!(
            LoadOptions::default()
                .select(&mut [explicit_false], &mut cfg)
                .unwrap(),
            4
        );
        let mut explicit_true = make_diffusion_core();
        explicit_true.execution.as_mut().unwrap().graphs[0].speculation_enabled = Some(true);
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert!(LoadOptions::default().select(&mut [explicit_true], &mut cfg).is_err());

        // Reject mixing diffusion graphs with an incomplete text graph set (missing init/restore/snapshot/prefill).
        let mut mixed = make_diffusion_core();
        mixed.execution.as_mut().unwrap().graphs.push(wire::ExecutionGraph {
            name: "decode1".into(),
            kind: "decode".into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 1,
            ..Default::default()
        });
        mixed.graphs.push(Graph {
            name: "decode1".into(),
            flags: 0,
            resource: "decode1".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![],
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: vec![],
        });
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert!(LoadOptions::default().select(&mut [mixed], &mut cfg).is_err());

        // Reject mixing diffusion graphs with stray text lifecycle graphs (no text forward graphs).
        let mut stray_init = make_diffusion_core();
        stray_init.execution.as_mut().unwrap().graphs.push(wire::ExecutionGraph {
            name: "init1".into(),
            kind: "init".into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 1,
            ..Default::default()
        });
        stray_init.graphs.push(Graph {
            name: "init1".into(),
            flags: 0,
            resource: "init1".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![],
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: vec![],
        });
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        let err = LoadOptions::default()
            .select(&mut [stray_init], &mut cfg)
            .unwrap_err();
        assert!(
            err.to_string().contains("text lifecycle graphs"),
            "unexpected error: {err}"
        );

        // Reject --prefix-cache host/disk offload flags on diffusion / zero-KV cores.
        let mut offload = LoadOptions::default();
        offload.prefix_cache.memory_bytes = Some(1 << 30);
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert!(offload.select(&mut [make_diffusion_core()], &mut cfg).is_err());

        // Reject --kv-cache-limit on diffusion / zero-KV cores.
        let kv_limited = LoadOptions {
            kv_cache_limit: crate::runtime_core::KvCacheLimit::Context,
            ..Default::default()
        };
        let mut cfg = serde_json::json!({ "page_tokens": 0 });
        assert!(kv_limited.select(&mut [make_diffusion_core()], &mut cfg).is_err());
    }

    #[test]
    fn omni_core_selection_retains_both_text_and_diffusion_graphs_and_kv_limits() {
        let make_omni_core = || {
            let mut execution = wire::Execution {
                max_active: 4,
                ..Default::default()
            };
            // Complete text graph set up to batch 4.
            for batch in [1u64, 2, 4] {
                for kind in ["init", "restore", "snapshot", "resume", "decode"] {
                    execution.graphs.push(wire::ExecutionGraph {
                        name: format!("{kind}_b{batch}"),
                        kind: kind.into(),
                        sampling_mode: "general".into(),
                        batch_capacity: batch,
                        token_capacity: 1,
                        ..Default::default()
                    });
                }
            }
            execution.graphs.push(wire::ExecutionGraph {
                name: "prefill_64".into(),
                kind: "prefill".into(),
                sampling_mode: "general".into(),
                batch_capacity: 1,
                token_capacity: 64,
                ..Default::default()
            });
            // Complete diffusion graph set up to batch 2 (plus batch 4 denoise).
            execution.graphs.push(wire::ExecutionGraph {
                name: "diffusion_encode_64".into(),
                kind: "diffusion_encode".into(),
                sampling_mode: "general".into(),
                batch_capacity: 1,
                token_capacity: 64,
                ..Default::default()
            });
            for batch in [1u64, 2, 4] {
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("diffusion_denoise_b{batch}_t256"),
                    kind: "diffusion_denoise".into(),
                    sampling_mode: "general".into(),
                    batch_capacity: batch,
                    token_capacity: 256,
                    ..Default::default()
                });
            }
            execution.graphs.push(wire::ExecutionGraph {
                name: "diffusion_decode_64x64".into(),
                kind: "diffusion_decode".into(),
                sampling_mode: "general".into(),
                batch_capacity: 1,
                token_capacity: 256,
                output_bindings: vec![wire::OutputReadback {
                    buffer_name: "rgb_out".into(),
                    rank_zero_only: true,
                }],
                ..Default::default()
            });
            let graphs = execution
                .graphs
                .iter()
                .enumerate()
                .map(|(function, g)| Graph {
                    name: g.name.clone(),
                    flags: 0,
                    resource: g.name.clone(),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![function],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![],
                })
                .collect();
            let functions = execution
                .graphs
                .iter()
                .enumerate()
                .map(|(id, g)| Function {
                    id,
                    module: g.name.clone(),
                    symbol: "kernel".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                })
                .collect();
            let modules = execution
                .graphs
                .iter()
                .map(|g| Module {
                    name: g.name.clone(),
                    file: format!("{}.cubin", g.name),
                    globals: vec![],
                })
                .collect();
            Core {
                resources: std::collections::HashMap::new(),
                events: vec![],
                architecture: [12, 0],
                graphs,
                functions,
                modules,
                execution: Some(execution),
                context: Context::default(),
                strided_initializers: vec![],
                external_extents: vec![],
                reservations: vec![],
                allocations: vec![],
            }
        };

        let mut ranks = [make_omni_core(), make_omni_core()];
        let mut cfg = serde_json::json!({
            "page_tokens": 16,
            "pages": 32,
            "snapshots": 4,
            "max_sequence_tokens": 128,
        });
        let active = LoadOptions {
            max_concurrency: Some(2),
            kv_cache_limit: crate::runtime_core::KvCacheLimit::Context,
            ..Default::default()
        }
        .select(&mut ranks, &mut cfg)
        .unwrap();
        assert_eq!(active, 2);

        let selected = &ranks[0].execution.as_ref().unwrap().graphs;
        assert!(selected.iter().all(|g| g.batch_capacity <= 2));
        for required_kind in [
            "init",
            "restore",
            "snapshot",
            "resume",
            "prefill",
            "decode",
            "diffusion_encode",
            "diffusion_denoise",
            "diffusion_decode",
        ] {
            assert!(
                selected.iter().any(|g| g.kind == required_kind),
                "omni selection dropped required graph kind {required_kind}"
            );
        }

        // Batch reduction to 1 preserves both text and diffusion batch-1 graphs.
        assert!(reduce_batch_catalog(&mut ranks[0], 1, None).unwrap());
        let reduced = &ranks[0].execution.as_ref().unwrap().graphs;
        assert!(reduced.iter().all(|g| g.batch_capacity <= 1));
        assert!(reduced.iter().any(|g| g.kind == "decode"));
        assert!(reduced.iter().any(|g| g.kind == "diffusion_denoise"));
        assert!(reduced.iter().any(|g| g.kind == "diffusion_decode"));
    }

    #[test]
    fn diffusion_only_with_vision_selection_retains_vision_without_text_graphs() {
        use super::super::format::{Context, Function, Graph, Module};
        use super::super::protobuf::wire;

        let make_core = || {
            let execution = wire::Execution {
                abi_version: crate::execution::ABI_VERSION,
                max_active: 2,
                input_frame_bytes: 1024,
                completion_token_capacity: 1,
                graphs: vec![
                    wire::ExecutionGraph {
                        name: "vision_64".into(),
                        kind: "vision".into(),
                        sampling_mode: "general".into(),
                        batch_capacity: 1,
                        token_capacity: 64,
                        ..Default::default()
                    },
                    wire::ExecutionGraph {
                        name: "encode_b1".into(),
                        kind: "diffusion_encode".into(),
                        sampling_mode: "general".into(),
                        batch_capacity: 1,
                        token_capacity: 512,
                        ..Default::default()
                    },
                    wire::ExecutionGraph {
                        name: "denoise_b1".into(),
                        kind: "diffusion_denoise".into(),
                        sampling_mode: "general".into(),
                        batch_capacity: 1,
                        token_capacity: 256,
                        ..Default::default()
                    },
                    wire::ExecutionGraph {
                        name: "denoise_b2".into(),
                        kind: "diffusion_denoise".into(),
                        sampling_mode: "general".into(),
                        batch_capacity: 2,
                        token_capacity: 256,
                        ..Default::default()
                    },
                    wire::ExecutionGraph {
                        name: "decode_b1".into(),
                        kind: "diffusion_decode".into(),
                        sampling_mode: "general".into(),
                        batch_capacity: 1,
                        token_capacity: 256,
                        output_bindings: vec![wire::OutputReadback {
                            buffer_name: "rgb_out".into(),
                            rank_zero_only: true,
                        }],
                        ..Default::default()
                    },
                ],
                ..Default::default()
            };
            let graphs = execution
                .graphs
                .iter()
                .enumerate()
                .map(|(function, g)| Graph {
                    name: g.name.clone(),
                    flags: 0,
                    resource: format!("{}.graph", g.name),
                    node_count: 1,
                    edge_count: 0,
                    functions: vec![function],
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                    allocations: vec![],
                })
                .collect();
            let functions = execution
                .graphs
                .iter()
                .enumerate()
                .map(|(id, g)| Function {
                    id,
                    module: g.name.clone(),
                    symbol: "kernel".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                })
                .collect();
            let modules = execution
                .graphs
                .iter()
                .map(|g| Module {
                    name: g.name.clone(),
                    file: format!("{}.cubin", g.name),
                    globals: vec![],
                })
                .collect();
            Core {
                resources: std::collections::HashMap::new(),
                events: vec![],
                architecture: [12, 0],
                graphs,
                functions,
                modules,
                execution: Some(execution),
                context: Context::default(),
                strided_initializers: vec![],
                external_extents: vec![],
                reservations: vec![],
                allocations: vec![],
            }
        };

        let mut ranks = [make_core()];
        let mut cfg = serde_json::json!({
            "page_tokens": 0,
            "max_sequence_tokens": 512,
        });
        let active = LoadOptions::default().select(&mut ranks, &mut cfg).unwrap();
        assert_eq!(active, 2);
        let selected = &ranks[0].execution.as_ref().unwrap().graphs;
        assert_eq!(selected.len(), 5);
        assert!(selected.iter().any(|g| g.kind == "vision"));
        assert!(selected.iter().any(|g| g.kind == "diffusion_encode"));
        assert!(selected.iter().any(|g| g.kind == "diffusion_denoise"));
        assert!(selected.iter().any(|g| g.kind == "diffusion_decode"));

        // Reducing concurrency to 1 keeps the batch-1 vision graph alongside diffusion graphs.
        assert!(reduce_batch_catalog(&mut ranks[0], 1, None).unwrap());
        let reduced = &ranks[0].execution.as_ref().unwrap().graphs;
        assert!(reduced.iter().any(|g| g.kind == "vision"));
        assert!(reduced.iter().all(|g| g.batch_capacity == 1));
    }

    #[test]
    fn speculative_omni_selection_retains_diffusion_graphs_with_explicit_false_speculation() {
        use super::super::format::{Context, Function, Graph, Module};
        use super::super::protobuf::wire;

        let mut execution = wire::Execution {
            abi_version: crate::execution::ABI_VERSION,
            max_active: 2,
            input_frame_bytes: 1024,
            completion_token_capacity: 4,
            ..Default::default()
        };
        for batch in [1u64, 2] {
            for kind in ["init", "restore", "snapshot", "resume"] {
                execution.graphs.push(wire::ExecutionGraph {
                    name: format!("{kind}_b{batch}"),
                    kind: kind.into(),
                    sampling_mode: "general".into(),
                    batch_capacity: batch,
                    token_capacity: 1,
                    ..Default::default()
                });
            }
            execution.graphs.push(wire::ExecutionGraph {
                name: format!("spec_b{batch}_w1"),
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: batch,
                token_capacity: 1,
                packed_token_capacity: batch,
                draft_tokens: Some(0),
                verify_tokens: Some(1),
                draft_source: 1,
                speculation_enabled: Some(true),
                ..Default::default()
            });
            execution.graphs.push(wire::ExecutionGraph {
                name: format!("spec_b{batch}_w4"),
                kind: "speculative".into(),
                sampling_mode: "general".into(),
                batch_capacity: batch,
                token_capacity: 4,
                packed_token_capacity: batch * 4,
                draft_tokens: Some(3),
                verify_tokens: Some(4),
                draft_source: 1,
                speculation_enabled: Some(true),
                ..Default::default()
            });
        }
        execution.graphs.push(wire::ExecutionGraph {
            name: "prefill_64".into(),
            kind: "prefill".into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 64,
            ..Default::default()
        });
        execution.graphs.push(wire::ExecutionGraph {
            name: "diffusion_encode_64".into(),
            kind: "diffusion_encode".into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 64,
            speculation_enabled: Some(false),
            ..Default::default()
        });
        execution.graphs.push(wire::ExecutionGraph {
            name: "diffusion_denoise_b1".into(),
            kind: "diffusion_denoise".into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 256,
            speculation_enabled: Some(false),
            ..Default::default()
        });
        execution.graphs.push(wire::ExecutionGraph {
            name: "diffusion_decode_b1".into(),
            kind: "diffusion_decode".into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: 256,
            speculation_enabled: Some(false),
            output_bindings: vec![wire::OutputReadback {
                buffer_name: "rgb_out".into(),
                rank_zero_only: true,
            }],
            ..Default::default()
        });

        let graphs = execution
            .graphs
            .iter()
            .enumerate()
            .map(|(function, g)| Graph {
                name: g.name.clone(),
                flags: 0,
                resource: format!("{}.graph", g.name),
                node_count: 1,
                edge_count: 0,
                functions: vec![function],
                min_compute_sms: 0,
                max_cluster_size: 0,
                allocations: vec![],
            })
            .collect();
        let functions = execution
            .graphs
            .iter()
            .enumerate()
            .map(|(id, g)| Function {
                id,
                module: g.name.clone(),
                symbol: "kernel".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            })
            .collect();
        let modules = execution
            .graphs
            .iter()
            .map(|g| Module {
                name: g.name.clone(),
                file: format!("{}.cubin", g.name),
                globals: vec![],
            })
            .collect();
        let mut ranks = [Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [12, 0],
            graphs,
            functions,
            modules,
            execution: Some(execution),
            context: Context::default(),
            strided_initializers: vec![],
            external_extents: vec![],
            reservations: vec![],
            allocations: vec![],
        }];
        let mut cfg = serde_json::json!({
            "page_tokens": 16,
            "pages": 32,
            "snapshots": 4,
            "max_sequence_tokens": 128,
            "speculative_widths": [1, 4],
            "speculative_token_capacity": 8,
        });
        let active = LoadOptions::default().select(&mut ranks, &mut cfg).unwrap();
        assert_eq!(active, 2);
        assert_eq!(cfg["speculative_widths"], serde_json::json!([1, 4]));
        let selected = &ranks[0].execution.as_ref().unwrap().graphs;
        for required_kind in [
            "speculative",
            "diffusion_encode",
            "diffusion_denoise",
            "diffusion_decode",
        ] {
            assert!(
                selected.iter().any(|g| g.kind == required_kind),
                "speculative omni selection dropped required graph kind {required_kind}"
            );
        }
    }

    #[test]
    fn encode_batch_limits_preserve_longer_sequence_buckets() {
        let make_encode = |name: &str, batch: u64, tokens: u64| wire::ExecutionGraph {
            name: name.into(),
            kind: "encode".into(),
            batch_capacity: batch,
            token_capacity: tokens,
            packed_token_capacity: batch * tokens,
            ..Default::default()
        };
        let graphs = vec![
            make_encode("enc_b1_t16", 1, 16),
            make_encode("enc_b4_t16", 4, 16),
            make_encode("enc_b4_t32", 4, 32),
            make_encode("enc_b8_t32", 8, 32),
        ];
        let limits = batch_limits(&graphs, false, 1);
        let kept: Vec<&str> = graphs
            .iter()
            .filter(|g| within_batch_limit(g, 1, &limits))
            .map(|g| g.name.as_str())
            .collect();
        assert_eq!(kept, vec!["enc_b1_t16", "enc_b4_t32"]);
    }

}


/// A 45 by 45 merged grid needs 2,025 features and 45 row delimiters (2,070 tokens total).
#[cfg(test)]
pub(super) fn row_broken_fixture() -> super::protobuf::wire::ModelContract {
    use super::protobuf::wire;

    wire::ModelContract {
        vision: Some(wire::VisionCapacity {
            feature_slots: 1,
            features_per_request: 2025,
            max_images: 1,
            patches_per_feature: 4,
            patch_capacities: vec![8100],
            patch_features: 588,
        }),
        frontend: Some(wire::FrontendContract {
            image_preparation: Some(
                wire::ImagePreparationKind::MaxSidePatchMergeImagePreparation as i32,
            ),
            image_layout: Some(wire::ImageLayoutKind::RowBrokenImageLayout as i32),
            image_tokens: Some(wire::ImageTokenLayout {
                feature_token: 99,
                video_feature_token: None,
                span: Some(wire::ImageSpan {
                    start_token: 99,
                    end_token: 101,
                    max_tokens: 2070,
                    interior_tokens: vec![100],
                    ..Default::default()
                }),
            }),
            ..Default::default()
        }),
        ..Default::default()
    }
}

#[cfg(test)]
mod modal_and_reachability_pruning_tests {
    use super::*;
    use crate::runtime_core::{
        format::{
            Allocation, Context, Core, Function, Graph, Memory, Module, Relocation,
            RelocationKind, Reference, StridedField, StridedInitializer,
        },
        protobuf::wire,
    };
    use std::collections::HashMap;

    fn alloc(name: &str, addr: u64, memory: Memory) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes: 4096,
            alignment: 256,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(addr),
            memory,
            sizing: None,
        }
    }

    fn multimodal_core(with_reachability: bool) -> Core {
        let mut execution = wire::Execution {
            abi_version: crate::execution::ABI_VERSION,
            max_active: 2,
            input_frame_bytes: 4096,
            buffers: vec![wire::Buffer {
                name: "frame".into(),
                nbytes: 4096,
                dtype: "uint8".into(),
                shape: vec![4096],
                strides: vec![1],
                reference: Some(wire::Reference {
                    allocation: "host_frame".into(),
                    offset: 0,
                }),
            }],
            ..Default::default()
        };
        let specs = [
            ("init1", "init", 1, 1, 0, vec!["shared_w"]),
            ("restore1", "restore", 1, 1, 0, vec!["shared_w"]),
            ("snapshot1", "snapshot", 1, 1, 0, vec!["shared_w"]),
            ("resume1", "resume", 1, 1, 0, vec!["shared_w"]),
            ("decode1", "decode", 1, 1, 0, vec!["shared_w", "decode_scratch"]),
            ("prefill_2048", "prefill", 1, 2048, 0, vec!["shared_w", "prefill_small"]),
            ("prefill_16384", "prefill", 1, 16384, 0, vec!["shared_w", "prefill_large"]),
            ("tprefill_2048", "terminal_prefill", 1, 2048, 0, vec!["shared_w", "prefill_small"]),
            ("tprefill_16384", "terminal_prefill", 1, 16384, 0, vec!["shared_w", "prefill_large"]),
            ("vision_64", "vision", 1, 64, 0, vec!["shared_w", "vision_w", "vision_arena"]),
        ];
        let mut graphs = Vec::new();
        let mut functions = Vec::new();
        let mut modules = Vec::new();
        for (id, (name, kind, batch, tokens, prefill_cap, allocs)) in specs.into_iter().enumerate() {
            execution.graphs.push(wire::ExecutionGraph {
                name: name.into(),
                kind: kind.into(),
                sampling_mode: "general".into(),
                batch_capacity: batch,
                token_capacity: tokens,
                prefill_capacity: prefill_cap,
                speculation_enabled: Some(false),
                ..Default::default()
            });
            graphs.push(Graph {
                name: name.into(),
                flags: 0,
                resource: format!("{name}.graph"),
                node_count: 1,
                edge_count: 0,
                functions: vec![id],
                min_compute_sms: 0,
                max_cluster_size: 0,
                allocations: if with_reachability {
                    allocs.into_iter().map(str::to_owned).collect()
                } else {
                    vec![]
                },
            });
            functions.push(Function {
                id,
                module: name.into(),
                symbol: "kern".into(),
                parameter_sizes: vec![],
                attributes: vec![],
            });
            modules.push(Module {
                name: name.into(),
                file: format!("{name}.cubin"),
                globals: vec![],
            });
        }
        let mut vision_w = alloc("vision_w", 0x3000_0000, Memory::Device);
        vision_w.relocations.push(Relocation {
            offset: 0,
            target: Reference {
                allocation: "vision_reloc_leaf".into(),
                offset: 0,
            },
            kind: RelocationKind::Pointer,
        });
        let mut kv = alloc("kv_pages", 0x9000_0000, Memory::Device);
        kv.sizing = Some(wire::Sizing {
            capacity: wire::Capacity::KvPages as i32,
            unit_bytes: 4096,
            maximum: 1024,
            minimum: 1,
            pin_in_device: false,
        });
        Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            allocations: vec![
                alloc("host_frame", 0x1000_0000, Memory::MappedHost),
                alloc("shared_w", 0x2000_0000, Memory::Device),
                vision_w,
                alloc("vision_reloc_leaf", 0x3100_0000, Memory::Device),
                alloc("strided_pinned", 0x3200_0000, Memory::Device),
                alloc("vision_arena", 0x3300_0000, Memory::Device),
                alloc("decode_scratch", 0x4000_0000, Memory::Device),
                alloc("prefill_small", 0x5000_0000, Memory::Device),
                alloc("prefill_large", 0x6000_0000, Memory::Device),
                kv,
            ],
            modules,
            functions,
            graphs,
            reservations: vec![],
            execution: Some(execution),
            context: Context::default(),
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![StridedInitializer {
                resource: "weights".into(),
                is_weight_payload: true,
                offset: 0,
                record_stride: 128,
                record_count: 1,
                fields: vec![
                    StridedField {
                        allocation: "shared_w".into(),
                        destination_offset: 0,
                        destination_stride: 64,
                        source_offset: 0,
                        nbytes: 64,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                    StridedField {
                        allocation: "strided_pinned".into(),
                        destination_offset: 0,
                        destination_stride: 64,
                        source_offset: 64,
                        nbytes: 64,
                        inner_count: 1,
                        inner_source_stride: 0,
                        inner_destination_stride: 0,
                    },
                ],
            }],
        }
    }

    fn multimodal_config() -> Value {
        serde_json::json!({
            "page_tokens": 128,
            "pages": 64,
            "snapshots": 4,
            "max_sequence_tokens": 32768,
            "prefill_chunk_size": 16384,
            "frontend": {
                "image": {"qwen": {"min_pixels": 1, "max_pixels": 4}},
                "image_placeholder_token_id": 99
            },
            "model_contract": {
                "version": 3,
                "vision": {"max_images": 1, "patch_capacities": [64]},
                "frontend": {
                    "image_preparation": 1,
                    "image_layout": 1,
                    "image_tokens": {"feature_token": 99}
                },
                "graphs": [
                    {"graph": "decode1"},
                    {"graph": "prefill_2048"},
                    {"graph": "prefill_16384"},
                    {"graph": "tprefill_2048"},
                    {"graph": "tprefill_16384"},
                    {"graph": "vision_64"}
                ]
            }
        })
    }

    #[test]
    #[ignore = "requires FLARE_PRUNING_TEST_CORE exported by pruning_core_fixture.py on the assigned GPU"]
    fn exported_graph_pruning_releases_private_mappings_and_replays() {
        use crate::runtime_core::{NativeResources, payload::Files, protection::AuthorizedKind, test_support};
        use std::time::Duration;

        let root = std::path::PathBuf::from(std::env::var_os("FLARE_PRUNING_TEST_CORE").unwrap());
        for (no_vision, max_prefill_chunk) in [(false, None), (true, None), (false, Some(64)), (true, Some(64))] {
            let AuthorizedKind::Payload(payload) = test_support::authorize(root.join("core")).kind else {
                panic!("pruning fixture must publish a signed payload core");
            };
            let (files, mut ranks) = payload.into_parts();
            let core = &ranks[0];
            core.validate().unwrap();
            files.validate(core).unwrap();
            let mapping = |name: &str| {
                let graph = core.graphs.iter().find(|g| g.name == name).unwrap();
                let [allocation] = graph.allocations.as_slice() else {
                    panic!("{name} must touch one mapping");
                };
                allocation.clone()
            };
            let targets = [
                ("short", mapping("short"), 64, true),
                ("long", mapping("long"), 128, max_prefill_chunk.is_none()),
                ("image", mapping("image"), 64, !no_vision),
            ];
            let options = LoadOptions { no_vision, max_prefill_chunk, ..Default::default() };
            options.select(&mut ranks, &mut serde_json::json!({"prefill_chunk_size": 128})).unwrap();
            // SAFETY: the fixture owns the signed graphs and binds every kernel to its recorded VMM range.
            let owner = unsafe { NativeResources::load_prepared(&files, ranks.remove(0), 0).unwrap() };
            let worker = unsafe { crate::ReplayWorker::new(owner.graph_bundle(), 1).unwrap() };
            for (name, allocation, bytes, retained) in targets {
                let index = owner.graph_names().iter().position(|g| g == name);
                assert_eq!(index.is_some(), retained, "{name}");
                assert_eq!(owner.allocation(&allocation).is_ok(), retained, "{allocation}");
                if let Some(index) = index {
                    worker.submit(index, 2).unwrap();
                    let result = worker.poll(Duration::from_secs(10)).unwrap().unwrap();
                    assert!(result.error.is_none(), "{:?}", result.error);
                    let data = owner.download(&allocation).unwrap();
                    assert_eq!(data.len(), 12 << 20);
                    assert!(data[..bytes].iter().all(|&value| value == 2));
                    assert_eq!(data[bytes], 0);
                }
            }
            assert!(worker.close().drained);
        }
    }

    #[test]
    fn no_vision_and_max_prefill_chunk_prune_graphs_and_allocations_but_pin_strided_destinations() {
        let mut cores = [multimodal_core(true)];
        let mut cfg = multimodal_config();
        let opts = LoadOptions {
            no_vision: true,
            max_prefill_chunk: Some(4096),
            kv_cache_limit: crate::runtime_core::KvCacheLimit::Tokens(
                std::num::NonZeroU64::new(4096).unwrap(),
            ),
            ..Default::default()
        };
        opts.select(&mut cores, &mut cfg).unwrap();

        let graph_names: HashSet<&str> = cores[0].graphs.iter().map(|g| g.name.as_str()).collect();
        assert!(!graph_names.contains("vision_64"));
        assert!(!graph_names.contains("prefill_16384"));
        assert!(!graph_names.contains("tprefill_16384"));
        assert!(graph_names.contains("prefill_2048"));
        assert!(graph_names.contains("tprefill_2048"));

        let alloc_names: HashSet<&str> =
            cores[0].allocations.iter().map(|a| a.name.as_str()).collect();
        assert!(!alloc_names.contains("vision_w"));
        assert!(!alloc_names.contains("vision_reloc_leaf"));
        assert!(!alloc_names.contains("vision_arena"));
        assert!(!alloc_names.contains("prefill_large"));
        assert!(alloc_names.contains("shared_w"));
        assert!(alloc_names.contains("prefill_small"));
        assert!(alloc_names.contains("decode_scratch"));
        assert!(alloc_names.contains("host_frame"));
        assert!(alloc_names.contains("kv_pages"));

        // No retained graph reaches strided_pinned, yet strided destinations stay resident and
        // the strided initializer keeps both fields.
        assert_eq!(cores[0].strided_initializers.len(), 1);
        assert!(alloc_names.contains("strided_pinned"));
        assert_eq!(cores[0].strided_initializers[0].fields.len(), 2);

        // Config capabilities and prefill_chunk_size updated cleanly.
        assert_eq!(cfg["prefill_chunk_size"], 2048);
        let disabled_vision: crate::model::VisionCapabilities =
            serde_json::from_value(cfg["model_contract"]["vision"].clone()).unwrap();
        assert!(!disabled_vision.enabled());
        assert!(cfg["model_contract"]["frontend"].get("image_preparation").is_none());
        assert!(cfg["frontend"].get("image").is_none());
        let contract_graphs: HashSet<&str> = cfg["model_contract"]["graphs"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|v| v.get("graph").and_then(Value::as_str))
            .collect();
        assert!(!contract_graphs.contains("vision_64"));
        assert!(!contract_graphs.contains("prefill_16384"));
        assert!(contract_graphs.contains("prefill_2048"));
    }

    fn push_prefill_graph(core: &mut Core, name: &str, kind: &str, tokens: u64, allocations: &[&str]) {
        core.execution.as_mut().unwrap().graphs.push(wire::ExecutionGraph {
            name: name.into(),
            kind: kind.into(),
            sampling_mode: "general".into(),
            batch_capacity: 1,
            token_capacity: tokens,
            speculation_enabled: Some(false),
            ..Default::default()
        });
        core.graphs.push(Graph {
            name: name.into(),
            flags: 0,
            resource: format!("{name}.graph"),
            node_count: 1,
            edge_count: 0,
            functions: vec![],
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: allocations.iter().map(|name| (*name).to_owned()).collect(),
        });
    }

    #[test]
    fn max_prefill_chunk_anchors_to_a_capacity_shared_by_prefill_and_scored_prefill() {
        // The only scored prefill graph exceeds the limit: loading must reject before any GPU
        // allocation instead of keeping prompt logprob storage without a scored graph.
        let mut cores = [multimodal_core(true)];
        push_prefill_graph(&mut cores[0], "scored_16384", "scored_prefill", 16384, &["shared_w", "prefill_large"]);
        let opts = LoadOptions {
            max_prefill_chunk: Some(4096),
            ..Default::default()
        };
        let error = opts
            .select(&mut cores, &mut multimodal_config())
            .unwrap_err()
            .to_string();
        assert!(error.contains("scored_prefill"), "{error}");

        // A general prefill graph of 8192 tokens fits the limit but has no scored partner, so the
        // chunk anchors at 2048, where both catalogs end as the scheduler requires.
        let mut cores = [multimodal_core(true)];
        push_prefill_graph(&mut cores[0], "prefill_8192", "prefill", 8192, &["shared_w", "prefill_large"]);
        push_prefill_graph(&mut cores[0], "scored_2048", "scored_prefill", 2048, &["shared_w", "prefill_small"]);
        push_prefill_graph(&mut cores[0], "scored_16384", "scored_prefill", 16384, &["shared_w", "prefill_large"]);
        let mut cfg = multimodal_config();
        let opts = LoadOptions {
            max_prefill_chunk: Some(8192),
            ..Default::default()
        };
        opts.select(&mut cores, &mut cfg).unwrap();
        assert_eq!(cfg["prefill_chunk_size"], 2048);
        let names: HashSet<&str> = cores[0]
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|g| g.name.as_str())
            .collect();
        assert!(names.contains("prefill_2048") && names.contains("scored_2048"));
        assert!(!names.contains("prefill_8192") && !names.contains("scored_16384"));
        assert!(!cores[0].allocations.iter().any(|a| a.name == "prefill_large"));
    }

    #[test]
    fn concurrency_narrowing_alone_keeps_every_allocation() {
        // Dropping graphs through --max-concurrency does not enable allocation pruning; only
        // --no-vision and --max-prefill-chunk do.
        let mut cores = [multimodal_core(true)];
        cores[0].allocations.push(alloc("decode2_scratch", 0x7000_0000, Memory::Device));
        push_prefill_graph(&mut cores[0], "decode2", "decode", 1, &["shared_w", "decode2_scratch"]);
        cores[0].execution.as_mut().unwrap().graphs.last_mut().unwrap().batch_capacity = 2;
        let before = cores[0].allocations.len();
        let opts = LoadOptions {
            max_concurrency: Some(1),
            ..Default::default()
        };
        opts.select(&mut cores, &mut multimodal_config()).unwrap();
        assert!(!cores[0].graphs.iter().any(|g| g.name == "decode2"));
        assert_eq!(cores[0].allocations.len(), before);
    }

    #[test]
    fn storage_options_that_drop_no_graph_do_not_prune_after_concurrency_narrowing() {
        // --no-vision on a core without vision graphs and --max-prefill-chunk at the prepared
        // chunk drop no graph themselves, so the graph --max-concurrency drops does not enable
        // pruning, and decode2_scratch, which only that graph reaches, stays allocated.
        let text_only_core = || {
            let mut core = multimodal_core(true);
            core.execution.as_mut().unwrap().graphs.retain(|g| g.kind != "vision");
            core.graphs.retain(|g| g.name != "vision_64");
            core.allocations.push(alloc("decode2_scratch", 0x7000_0000, Memory::Device));
            push_prefill_graph(&mut core, "decode2", "decode", 1, &["shared_w", "decode2_scratch"]);
            core.execution.as_mut().unwrap().graphs.last_mut().unwrap().batch_capacity = 2;
            core
        };
        for opts in [
            LoadOptions {
                no_vision: true,
                max_concurrency: Some(1),
                ..Default::default()
            },
            LoadOptions {
                max_prefill_chunk: Some(16384),
                max_concurrency: Some(1),
                ..Default::default()
            },
        ] {
            let mut cores = [text_only_core()];
            let before = cores[0].allocations.len();
            opts.select(&mut cores, &mut multimodal_config()).unwrap();
            assert!(!cores[0].graphs.iter().any(|g| g.name == "decode2"));
            assert_eq!(cores[0].allocations.len(), before);
        }
    }

    #[test]
    fn one_missing_reachability_list_preserves_storage_and_peer_exports_on_every_rank() {
        let mut ranks = [multimodal_core(true), multimodal_core(true)];
        ranks[1].graphs.iter_mut().find(|g| g.name == "decode1").unwrap().allocations.clear();
        let mut peers = vec![wire::PeerMemory {
            owner: 0,
            address: 0x3000_0000,
            nbytes: 4096,
            readers: vec![0, 1],
        }];
        LoadOptions { no_vision: true, ..Default::default() }
            .select_with_topology(&mut ranks, &mut multimodal_config(), &[], Some(&mut peers), false)
            .unwrap();
        for rank in &ranks {
            assert!(!rank.graphs.iter().any(|g| g.name == "vision_64"));
            assert!(rank.allocations.iter().any(|a| a.name == "vision_w"));
        }
        assert_eq!(peers[0].address, 0x3000_0000);
    }

    #[test]
    fn unknown_graph_root_keeps_the_rank_and_backing_storage_for_its_peer_imports() {
        let reader_roots = ["local".into(), "missing".into()];
        let owner_roots = ["local".into()];
        let mut reader = PruneRank::from_graph_reachability([&reader_roots[..]], &[]).unwrap();
        let mut owner = PruneRank::from_graph_reachability([&owner_roots[..]], &[]).unwrap();
        let local = alloc("local", 0x1000, Memory::Device);
        let scratch = alloc("scratch", 0x2000, Memory::Device);
        let import = alloc("import", 0x3000, Memory::Peer);
        let backing = alloc("backing", 0x3000, Memory::Device);
        let initialized = HashSet::new();
        for rank in [&mut reader, &mut owner] {
            rank.add_allocation(local.prune_allocation(&initialized), []);
            rank.add_allocation(scratch.prune_allocation(&initialized), []);
        }
        reader.add_allocation(import.prune_allocation(&initialized), []);
        owner.add_allocation(backing.prune_allocation(&initialized), []);

        let masks = allocation_keep_masks(&[reader, owner], false, &HashSet::new());
        assert_eq!(masks[0], [true, true, true]);
        assert_eq!(masks[1], [true, false, true]);
    }

    #[test]
    fn legacy_cores_without_reachability_fail_closed_and_retain_all_allocations() {
        let mut cores = [multimodal_core(false)];
        let mut cfg = multimodal_config();
        let before = cores[0].allocations.len();
        let opts = LoadOptions {
            no_vision: true,
            max_prefill_chunk: Some(4096),
            ..Default::default()
        };
        opts.select(&mut cores, &mut cfg).unwrap();
        assert_eq!(cores[0].allocations.len(), before);
    }

    #[test]
    fn noop_storage_option_does_not_filter_contract_graphs_dropped_by_concurrency() {
        let mut core = multimodal_core(true);
        let function = core.functions.len();
        let mut decode2 = core.execution.as_ref().unwrap().graphs.iter()
            .find(|graph| graph.name == "decode1")
            .unwrap()
            .clone();
        decode2.name = "decode2".into();
        decode2.batch_capacity = 2;
        core.execution.as_mut().unwrap().graphs.push(decode2);
        core.graphs.push(Graph {
            name: "decode2".into(),
            flags: 0,
            resource: "decode2.graph".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![function],
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: vec!["shared_w".into(), "decode_scratch".into()],
        });
        core.functions.push(Function {
            id: function,
            module: "decode2".into(),
            symbol: "kern".into(),
            parameter_sizes: vec![],
            attributes: vec![],
        });
        core.modules.push(Module {
            name: "decode2".into(),
            file: "decode2.cubin".into(),
            globals: vec![],
        });
        let mut cores = [core];
        let mut cfg = multimodal_config();
        cfg["model_contract"]["graphs"].as_array_mut().unwrap()
            .push(serde_json::json!({"graph": "decode2"}));
        LoadOptions {
            max_concurrency: Some(1),
            max_prefill_chunk: Some(16384),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap();
        assert!(!cores[0].execution.as_ref().unwrap().graphs.iter()
            .any(|graph| graph.name == "decode2"));
        assert!(cfg["model_contract"]["graphs"].as_array().unwrap().iter()
            .any(|entry| entry["graph"] == "decode2"));
    }

    #[test]
    fn max_prefill_chunk_rejects_zero_or_empty_prefill_catalog() {
        let mut cores = [multimodal_core(true)];
        let mut cfg = multimodal_config();
        let err_zero = LoadOptions {
            max_prefill_chunk: Some(0),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap_err();
        assert!(err_zero.to_string().contains("positive"));

        let err_small = LoadOptions {
            max_prefill_chunk: Some(512),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap_err();
        assert!(err_small.to_string().contains("lacks prefill graph"));
    }

    #[test]
    fn max_prefill_chunk_rejects_a_chunk_below_the_bracketed_image_envelope() {
        // A declared atomic image span of `span_max_tokens` requires prefill chunks of at least
        // `span_max_tokens`. A 4096-token limit anchors the chunk at 2048.
        let bracketed = |span_max_tokens: u64| {
            let mut cfg = multimodal_config();
            cfg["model_contract"]["vision"] = serde_json::json!({
                "feature_slots": 1, "features_per_request": 4096, "max_images": 1,
                "patches_per_feature": 9, "patch_capacities": [36864], "patch_features": 768,
            });
            cfg["model_contract"]["frontend"]["image_layout"] =
                (crate::model::contract::ImageLayoutKind::Bracketed as i32).into();
            cfg["model_contract"]["frontend"]["image_tokens"] = serde_json::json!({
                "feature_token": 99,
                "span": {"start_token": 100, "end_token": 101, "max_tokens": span_max_tokens,
                         "interior_tokens": [], "unscoped_tokens": []},
            });
            cfg
        };
        let chunk = LoadOptions {
            max_prefill_chunk: Some(4096),
            ..Default::default()
        };

        let error = chunk
            .select(&mut [multimodal_core(true)], &mut bracketed(2049))
            .unwrap_err()
            .to_string();
        assert!(error.contains("image span of 2049 tokens"), "{error}");

        let zero_error = chunk
            .select(&mut [multimodal_core(true)], &mut bracketed(0))
            .unwrap_err()
            .to_string();
        assert!(zero_error.contains("positive max_tokens"), "{zero_error}");

        let mut cfg = bracketed(2048);
        chunk.select(&mut [multimodal_core(true)], &mut cfg).unwrap();
        assert_eq!(cfg["prefill_chunk_size"], 2048);

        // Dropping vision removes the span requirement.
        let mut cfg = bracketed(2049);
        LoadOptions {
            no_vision: true,
            ..chunk
        }
        .select(&mut [multimodal_core(true)], &mut cfg)
        .unwrap();
        assert_eq!(cfg["prefill_chunk_size"], 2048);
    }

    #[test]
    fn row_broken_spans_require_room_for_every_row_delimiter() {
        let contract = row_broken_fixture();
        let mut cfg = multimodal_config();
        cfg["model_contract"] = serde_json::to_value(contract).unwrap();
        let options = LoadOptions {
            max_prefill_chunk: Some(2048),
            ..Default::default()
        };
        let error = options
            .select(&mut [multimodal_core(true)], &mut cfg)
            .unwrap_err()
            .to_string();
        assert!(error.contains("image span of 2070 tokens"), "{error}");
        assert_eq!(cfg["prefill_chunk_size"], 16384);

        let mut text = cfg.clone();
        LoadOptions {
            no_vision: true,
            ..options.clone()
        }
        .select(&mut [multimodal_core(true)], &mut text)
        .unwrap();
        assert_eq!(text["prefill_chunk_size"], 2048);
        LoadOptions {
            max_prefill_chunk: Some(16384),
            ..options.clone()
        }
        .select(&mut [multimodal_core(true)], &mut cfg)
        .unwrap();
        assert_eq!(cfg["prefill_chunk_size"], 16384);

        cfg["model_contract"]["frontend"]["image_tokens"]["span"] = Value::Null;
        options
            .select(&mut [multimodal_core(true)], &mut cfg)
            .unwrap();
        assert_eq!(cfg["prefill_chunk_size"], 2048);
    }

    #[test]
    fn strided_initialized_peer_exports_pin_raw_targets_even_when_local_storage_pins_the_owner() {
        for (cluster_rank, single_rank_cluster, with_reader) in [
            (None, false, true),
            (Some(0), true, false),
            (None, true, false),
        ] {
            let mut owner = multimodal_core(true);
            owner.allocations.push(alloc("table", 0x7100_0000, Memory::Device));
            owner.strided_initializers[0].fields.push(StridedField {
                allocation: "table".into(),
                destination_offset: 0,
                destination_stride: 64,
                source_offset: 128,
                nbytes: 64,
                inner_count: 1,
                inner_source_stride: 0,
                inner_destination_stride: 0,
            });
            owner.execution.as_mut().unwrap().buffers.push(wire::Buffer {
                name: "table".into(),
                reference: Some(wire::Reference { allocation: "table".into(), offset: 0 }),
                ..Default::default()
            });
            let mut peers = vec![wire::PeerMemory {
                owner: 0,
                address: 0x7100_0000,
                nbytes: 4096,
                readers: vec![0, 1],
            }];
            let mut ranks = vec![owner];
            if with_reader {
                let mut reader = multimodal_core(true);
                reader.allocations.push(alloc("import", 0x7100_0000, Memory::Peer));
                reader.graphs[0].allocations.push("import".into());
                ranks.push(reader);
            }
            LoadOptions { cluster_rank, no_vision: true, ..Default::default() }
                .select_with_topology(
                    &mut ranks,
                    &mut multimodal_config(),
                    &[],
                    Some(&mut peers),
                    single_rank_cluster,
                )
                .unwrap();
            assert!(ranks[0].allocations.iter().any(|a| a.name == "vision_w"));
            if let Some(reader) = ranks.get(1) {
                assert!(!reader.allocations.iter().any(|a| a.name == "vision_w"));
            }
        }
    }

    #[test]
    fn initialized_peer_exports_pin_raw_targets_even_when_local_storage_pins_the_owner() {
        for cluster_rank in [None, Some(0)] {
            let mut owner = multimodal_core(true);
            let mut table = alloc("table", 0x7100_0000, Memory::Device);
            table.data_spans.push([0, 64]);
            owner.allocations.push(table);
            owner.execution.as_mut().unwrap().buffers.push(wire::Buffer {
                name: "table".into(),
                reference: Some(wire::Reference { allocation: "table".into(), offset: 0 }),
                ..Default::default()
            });
            let mut peers = vec![wire::PeerMemory {
                owner: 0,
                address: 0x7100_0000,
                nbytes: 4096,
                readers: vec![0, 1],
            }];
            let mut ranks = vec![owner];
            if cluster_rank.is_none() {
                let mut reader = multimodal_core(true);
                reader.allocations.push(alloc("import", 0x7100_0000, Memory::Peer));
                reader.graphs[0].allocations.push("import".into());
                ranks.push(reader);
            }
            LoadOptions { cluster_rank, no_vision: true, ..Default::default() }
                .select_with_topology(
                    &mut ranks,
                    &mut multimodal_config(),
                    &[],
                    Some(&mut peers),
                    cluster_rank.is_some(),
                )
                .unwrap();
            assert!(ranks[0].allocations.iter().any(|a| a.name == "vision_w"));
            if let Some(reader) = ranks.get(1) {
                assert!(!reader.allocations.iter().any(|a| a.name == "vision_w"));
            }
        }
    }

    #[test]
    fn multi_rank_peer_closure_retains_owner_device_allocation_when_peer_kept() {
        let mut rank0 = multimodal_core(true);
        let mut rank1 = multimodal_core(true);
        // Rank 0 owns peer_owner_dev at 0x7000_0000 (not directly listed by rank 0's retained graphs),
        // while rank 1's retained decode1 graph imports it as Memory::Peer at 0x7000_0000.
        rank0
            .allocations
            .push(alloc("peer_owner_dev", 0x7000_0000, Memory::Device));
        rank1
            .allocations
            .push(alloc("peer_import", 0x7000_0000, Memory::Peer));
        rank1
            .graphs
            .iter_mut()
            .find(|g| g.name == "decode1")
            .unwrap()
            .allocations
            .push("peer_import".into());

        let mut cores = [rank0, rank1];
        let mut cfg = multimodal_config();
        LoadOptions {
            no_vision: true,
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap();

        assert!(
            cores[0]
                .allocations
                .iter()
                .any(|a| a.name == "peer_owner_dev"),
            "owner rank must keep device allocation imported by another rank"
        );
        assert!(
            !cores[0].allocations.iter().any(|a| a.name == "vision_w"),
            "pruned vision_w should still be dropped"
        );
    }

    #[test]
    fn no_vision_and_intermediate_max_prefill_chunk_round_trip_prepared_contract_and_catalog() {
        selected_multimodal_config(false);
    }

    #[cfg(feature = "server")]
    #[test]
    fn no_vision_bootstraps_a_video_capable_core_as_text_only() {
        use serde_json::json;
        use sha2::{Digest, Sha256};

        let (mut cfg, manifest) = selected_multimodal_config(true);
        assert!(cfg["frontend"].get("video").is_none());
        assert!(cfg["frontend"].get("image_placeholder_token_id").is_none());

        let vocab: tokenizers::models::bpe::Vocab = (0..128)
            .map(|id| ((id as u8 as char).to_string(), id))
            .collect();
        let tokenizer = tokenizers::Tokenizer::new(
            tokenizers::models::bpe::BPE::builder()
                .vocab_and_merges(vocab, vec![])
                .build()
                .unwrap(),
        );
        let directory = std::env::temp_dir().join(format!("flare-no-vision-{}", std::process::id()));
        std::fs::create_dir(&directory).unwrap();
        let asset = |name: &str, bytes: &[u8]| {
            let path = directory.join(name);
            std::fs::write(&path, bytes).unwrap();
            json!({"path": path, "sha256": format!("{:x}", Sha256::digest(bytes))})
        };
        cfg["sampling_defaults"] = json!(crate::model::SamplingParameters::default());
        cfg["assets"] = json!({
            "tokenizer": asset("tokenizer.json", tokenizer.to_string(false).unwrap().as_bytes()),
            "chat_template": asset("chat_template.jinja", b"{% mark %}{{ messages[0].content }}"),
        });
        let loaded = crate::server::Bootstrap::load(&cfg.to_string(), &manifest);
        std::fs::remove_dir_all(directory).unwrap();
        let loaded = loaded.unwrap();
        assert!(loaded.images.is_none());
        assert!(!loaded.model.contract.vision.enabled());
        assert!(loaded.model.contract.frontend.image_tokens.is_none());
    }

    fn selected_multimodal_config(video: bool) -> (Value, crate::execution::ExecutionManifest) {
        // Scored prefill anchoring is covered by
        // max_prefill_chunk_anchors_to_a_capacity_shared_by_prefill_and_scored_prefill; the base
        // test contract has no prompt logprob bindings, so this round trip uses general prefill.
        let core = multimodal_core(true);

        // Build a real PreparedContract JSON using serde_json::to_value so every field matches production schema.
        let mut contract = crate::model::testing::metadata();
        contract.vision = crate::model::VisionCapabilities {
            feature_slots: 2,
            features_per_request: 16,
            max_images: 2,
            patches_per_feature: 4,
            patch_capacities: vec![64],
            patch_features: 0,
        };
        contract.frontend.image_preparation = Some(crate::model::contract::ImagePreparationKind::Qwen);
        contract.frontend.image_layout = Some(crate::model::contract::ImageLayoutKind::Qwen);
        contract.frontend.image_tokens = Some(crate::model::contract::ImageTokenLayout {
            feature_token: 99,
            video_feature_token: video.then_some(100),
            span: None,
        });
        let orig_graphs = contract.graphs.clone();
        contract.graphs = core
            .execution
            .as_ref()
            .unwrap()
            .graphs
            .iter()
            .map(|g| {
                let op = match g.kind.as_str() {
                    "init" => crate::model::contract::GraphOperation::Init,
                    "restore" => crate::model::contract::GraphOperation::Restore,
                    "snapshot" => crate::model::contract::GraphOperation::Snapshot,
                    "resume" => crate::model::contract::GraphOperation::Resume,
                    "decode" => crate::model::contract::GraphOperation::Decode,
                    "prefill" => crate::model::contract::GraphOperation::Prefill,
                    "terminal_prefill" => crate::model::contract::GraphOperation::TerminalPrefill,
                    "scored_prefill" => crate::model::contract::GraphOperation::ScoredPrefill,
                    "mixed" => crate::model::contract::GraphOperation::Mixed,
                    "speculative" => crate::model::contract::GraphOperation::Speculative,
                    "vision" => crate::model::contract::GraphOperation::Vision,
                    other => panic!("unexpected graph kind {other}"),
                };
                let mut gc = orig_graphs
                    .iter()
                    .find(|cand| cand.kind == op)
                    .unwrap_or(&orig_graphs[0])
                    .clone();
                gc.graph = g.name.clone();
                gc.kind = op;
                gc
            })
            .collect();

        let mut cfg = serde_json::json!({
            "page_tokens": 128,
            "pages": 64,
            "snapshots": 4,
            "max_sequence_tokens": 32768,
            "prefill_chunk_size": 16384,
            "identity": "11".repeat(32),
            "model_id": "mm-test",
            "frontend": {
                "tokenizer": {}, "eos_token_ids": [1],
                "image": {"qwen": {
                    "min_pixels": 4096, "max_pixels": 65536, "position_side": 48,
                    "image_token_id": 99, "video_token_id": 100
                }},
                "image_placeholder_token_id": 99
            },
            "model_contract": serde_json::to_value(&contract).unwrap(),
        });
        if video {
            cfg["frontend"]["video"] = serde_json::json!({
                "temporal_patch_size": 2, "chunk_frames": 2, "fps": 2.0,
                "min_frames": 4, "max_frames": 768, "min_pixels": 4096,
                "max_pixels": 65536, "framing": 2
            });
        }

        let mut cores = [core];
        // The 6144-token limit falls between the 2048 and 16384 general prefill graphs, so the chunk
        // anchors at 2048.
        LoadOptions {
            no_vision: true,
            max_prefill_chunk: Some(6144),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap();

        assert_eq!(cfg["prefill_chunk_size"], 2048);
        let retained_names: HashSet<&str> = cores[0].graphs.iter().map(|g| g.name.as_str()).collect();
        assert!(!retained_names.contains("prefill_16384"));
        assert!(!retained_names.contains("vision_64"));
        assert!(retained_names.contains("prefill_2048"));

        // Deserializing cfg["model_contract"] into real PreparedContract and validating it
        // through both PreparedContract::validate and model::catalog::validate must succeed!
        let parsed: crate::model::PreparedContract =
            serde_json::from_value(cfg["model_contract"].clone()).unwrap();
        assert!(!parsed.vision.enabled());
        assert!(parsed.frontend.image_preparation.is_none());
        assert!(parsed.frontend.image_layout.is_none());
        assert!(parsed.frontend.image_tokens.is_none());
        assert!(parsed.graphs.iter().all(|g| retained_names.contains(g.graph.as_str())));

        let execution = cores[0].execution.as_ref().unwrap();
        let model_cfg = crate::model::ModelConfig {
            completion_token_capacity: crate::execution::resolve_completion_token_capacity(
                execution.completion_token_capacity,
            ),
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 32768,
            contract: parsed.clone(),
            identity: [1; 32],
            model_id: "mm-test".into(),
            limits: crate::scheduler::SchedulerLimits {
                request_slots: execution.max_active as usize,
                max_active: execution.max_active as usize,
                max_sequence_tokens: 32768,
                prefill_chunk_size: cfg["prefill_chunk_size"].as_u64().unwrap() as usize,
                pages: 64,
                snapshots: 4,
            },
            eos_token_ids: vec![1],
            sampling_ranges: Default::default(),
            sampling_defaults: crate::model::SamplingParameters::default(),
            max_new_tokens: 256,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 0,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        let mut base_cfg = model_cfg.clone();
        base_cfg.contract = crate::model::testing::metadata();
        let mut manifest = crate::model::testing::manifest(&base_cfg);
        let base_graphs = manifest.graphs.clone();
        manifest.max_active = execution.max_active as usize;
        manifest.graphs = execution
            .graphs
            .iter()
            .enumerate()
            .map(|(idx, g)| {
                let kind = crate::execution::GraphKind::try_from(g.kind.as_str()).unwrap();
                let input_bindings = base_graphs
                    .iter()
                    .find(|bg| bg.kind == kind)
                    .unwrap_or(&base_graphs[0])
                    .input_bindings
                    .clone();
                crate::execution::GraphDescriptor {
                    confidence_width: g.confidence_width as usize,
                    draft_tokens: g.draft_tokens.unwrap_or(0) as usize,
                    name: g.name.clone(),
                    kind,
                    sampling_mode: crate::execution::SamplingMode::try_from(
                        g.sampling_mode.as_str(),
                    )
                    .unwrap(),
                    handle: idx + 1,
                    batch_capacity: g.batch_capacity as usize,
                    token_capacity: g.token_capacity as usize,
                    packed_token_capacity: g.packed_token_capacity as usize,
                    prefill_capacity: g.prefill_capacity as usize,
                    estimated_duration_ns: 0,
                    input_bindings,
                    tuned_bindings: vec![],
                    output_bindings: vec![],
                    grammar_delivery: g.grammar_delivery,
                }
            })
            .collect();
        parsed.validate(&manifest).unwrap();
        crate::model::catalog::validate(&model_cfg, &manifest).unwrap();
        (cfg, manifest)
    }

    #[test]
    fn single_concurrency_with_batch2_terminal_prefill_and_max_prefill_chunk_succeeds() {
        let mut core = multimodal_core(true);
        core.graphs.push(Graph {
            name: "term_b2_8192".into(),
            flags: 0,
            resource: "term_b2_8192.graph".into(),
            node_count: 1,
            edge_count: 0,
            functions: vec![0],
            min_compute_sms: 0,
            max_cluster_size: 0,
            allocations: vec!["shared_w".into(), "prefill_large".into()],
        });
        core.execution
            .as_mut()
            .unwrap()
            .graphs
            .push(wire::ExecutionGraph {
                name: "term_b2_8192".into(),
                kind: "terminal_prefill".into(),
                sampling_mode: "general".into(),
                batch_capacity: 2,
                token_capacity: 4096,
                packed_token_capacity: 8192,
                speculation_enabled: Some(false),
                ..Default::default()
            });
        core.execution.as_mut().unwrap().max_active = 2;
        let mut cores = [core];
        let mut cfg = multimodal_config();
        // max_concurrency=1 drops batch=2 terminal_prefill BEFORE max_prefill_chunk runs,
        // so max_prefill_chunk=2048 must NOT falsely reject missing terminal_prefill.
        LoadOptions {
            max_concurrency: Some(1),
            max_prefill_chunk: Some(2048),
            ..Default::default()
        }
        .select(&mut cores, &mut cfg)
        .unwrap();
        assert_eq!(cfg["prefill_chunk_size"], 2048);
        assert!(cores[0].graphs.iter().any(|g| g.name == "prefill_2048"));
        assert!(!cores[0].graphs.iter().any(|g| g.name == "term_b2_8192"));
    }

    #[test]
    fn roce_counters_and_legacy_peer_memory_and_initialized_peer_owner_fail_closed() {
        // 1. RoCE counters Device allocation is pinned even if not listed in retained graph allocations.
        let mut core = multimodal_core(true);
        core.allocations
            .push(alloc("roce_counters", 0x8000_0000, Memory::Device));
        let mut cores = [core];
        let mut cfg = multimodal_config();
        let roce_addrs = vec![vec![0x8000_0000]];
        LoadOptions {
            no_vision: true,
            ..Default::default()
        }
        .select_with_topology(&mut cores, &mut cfg, &roce_addrs, None, false)
        .unwrap();
        assert!(cores[0].allocations.iter().any(|a| a.name == "roce_counters"));
        assert!(!cores[0].allocations.iter().any(|a| a.name == "vision_w"));

        // 2. Legacy core (no reachability metadata) NEVER silently filters peer_memory.
        let mut legacy = [multimodal_core(false)];
        let mut legacy_cfg = multimodal_config();
        let mut peers = vec![wire::PeerMemory {
            owner: 0,
            address: 0xDEAD_BEEF,
            nbytes: 4096,
            readers: vec![0],
        }];
        LoadOptions {
            no_vision: true,
            ..Default::default()
        }
        .select_with_topology(&mut legacy, &mut legacy_cfg, &[], Some(&mut peers), false)
        .unwrap();
        assert_eq!(peers.len(), 1, "legacy core must preserve peer_memory for fail-closed validation");

        // 3. Multi-rank peer closure fails closed on owner when peer-only owner alloc has initialized data_spans.
        let mut rank0 = multimodal_core(true);
        let mut rank1 = multimodal_core(true);
        let mut init_owner = alloc("peer_init_table", 0x7100_0000, Memory::Device);
        init_owner.data_spans.push([0, 64]);
        rank0.allocations.push(init_owner);
        rank1.allocations.push(alloc("peer_import", 0x7100_0000, Memory::Peer));
        rank1
            .graphs
            .iter_mut()
            .find(|g| g.name == "decode1")
            .unwrap()
            .allocations
            .push("peer_import".into());
        let mut pair = [rank0, rank1];
        let mut pair_cfg = multimodal_config();
        LoadOptions {
            no_vision: true,
            ..Default::default()
        }
        .select_with_topology(&mut pair, &mut pair_cfg, &[], None, false)
        .unwrap();
        assert!(pair[0].allocations.iter().any(|a| a.name == "peer_init_table"));
        assert!(pair[0].allocations.iter().any(|a| a.name == "vision_w"), "owner with initialized peer-only table fails closed");

        // 4. Normal load with neither --no-vision nor --max-prefill-chunk (0 graphs dropped)
        // skips prune_allocations completely and retains unattributed explicit roots.
        let mut normal = multimodal_core(true);
        normal.allocations.push(alloc("explicit_root", 0x8500_0000, Memory::Device));
        let mut normal_cores = [normal];
        let mut normal_cfg = multimodal_config();
        LoadOptions::default()
            .select(&mut normal_cores, &mut normal_cfg)
            .unwrap();
        assert!(normal_cores[0].allocations.iter().any(|a| a.name == "explicit_root"));
    }
}

#[cfg(test)]
mod codec_configuration_tests {
    use super::*;
    use crate::offload::KvCompression;

    #[test]
    fn decode_requires_an_offload_tier() {
        for mode in [KvCompression::Cpu, KvCompression::Gpu] {
            let mut options = LoadOptions::default();
            options.prefix_cache.compression = mode;
            let error = options.select(&mut [], &mut Value::Null).unwrap_err();
            assert!(
                error.to_string().contains("requires an offload tier"),
                "{mode}: {error}"
            );
        }
    }
}
