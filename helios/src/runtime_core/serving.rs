/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{NativeResources, format::invalid, protobuf::size};
use crate::{
    Result,
    execution::{
        BufferDescriptor, ExecutionManifest, GraphDescriptor, InputBinding,
        PersistentWorkerDescriptor, TunedBinding, TuningGraphDescriptor,
    },
};

impl NativeResources {
    pub fn execution_manifest(&self) -> Result<ExecutionManifest> {
        let execution = self
            .execution
            .as_ref()
            .ok_or_else(|| invalid("core has no serving contract"))?;
        let buffers = execution
            .buffers
            .iter()
            .map(|b| {
                let reference = b
                    .reference
                    .as_ref()
                    .ok_or_else(|| invalid("missing execution buffer reference"))?;
                let allocation = self.allocation(&reference.allocation)?;
                let offset = size(reference.offset)?;
                let nbytes = size(b.nbytes)?;
                if offset
                    .checked_add(nbytes)
                    .is_none_or(|end| end > allocation.nbytes)
                {
                    return Err(invalid("execution buffer exceeds its allocation"));
                }
                Ok(BufferDescriptor {
                    name: b.name.clone(),
                    address: allocation.address + offset,
                    nbytes,
                    dtype: b.dtype.as_str().try_into()?,
                    shape: b.shape.iter().copied().map(size).collect::<Result<_>>()?,
                    strides: b.strides.iter().copied().map(size).collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut peer_copy_graphs = Vec::with_capacity(execution.graphs.len());
        let mut lazy_graphs = Vec::with_capacity(execution.graphs.len());
        let graphs = execution
            .graphs
            .iter()
            .map(|g| {
                let index = self
                    .names
                    .iter()
                    .position(|name| *name == g.name)
                    .ok_or_else(|| invalid("execution references an unknown graph"))?;
                peer_copy_graphs.push(self.graph_uses_copy_gate(index));
                let lazy = self.lazy_templates.get(index).copied().flatten();
                lazy_graphs.push(lazy);
                let handle = lazy.map_or(self.executables[index] as usize, |tpl| tpl.template);
                Ok(GraphDescriptor {
                    tuned_bindings: g.tuned_bindings.iter().map(|binding| TunedBinding {
                        buffer: binding.buffer.clone(), tuning_graph: binding.tuning_graph.clone(),
                    }).collect(),
                    confidence_width: g.confidence_width as usize,
                    draft_tokens: if g.kind == "speculative" {
                        g.draft_tokens.ok_or_else(|| {
                            invalid("speculative graph lacks proposal depth")
                        })? as usize
                    } else {
                        0
                    },
                    packed_token_capacity: size(g.packed_token_capacity)?,
                    name: g.name.clone(),
                    kind: g.kind.as_str().try_into()?,
                    sampling_mode: g.sampling_mode.as_str().try_into()?,
                    handle,
                    batch_capacity: size(g.batch_capacity)?,
                    token_capacity: size(g.token_capacity)?,
                    prefill_capacity: size(g.prefill_capacity)?,
                    estimated_duration_ns: g.estimated_duration_ns,
                    input_bindings: g
                        .input_bindings
                        .iter()
                        .map(|b| {
                            Ok(InputBinding {
                                buffer_name: b.buffer_name.clone(),
                                host_offset: size(b.host_offset)?,
                                nbytes: size(b.nbytes)?,
                            })
                        })
                        .collect::<Result<_>>()?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let tuning_graphs = execution.tuning_graphs.iter().map(|graph| {
            let index = self.names.iter().position(|name| *name == graph.name)
                .ok_or_else(|| invalid("tuning metadata references an unknown graph"))?;
            Ok(TuningGraphDescriptor {
                name: graph.name.clone(), handle: self.executables[index] as usize,
                outputs: graph.outputs.clone(), status_buffer: graph.status_buffer.clone(),
            })
        }).collect::<Result<Vec<_>>>()?;
        if execution.persistent_workers.len() > 1 {
            return Err(invalid(
                "at most one persistent worker is supported per rank",
            ));
        }
        let persistent_workers = execution
            .persistent_workers
            .iter()
            .map(|worker| -> Result<PersistentWorkerDescriptor> {
                let index = self
                    .names
                    .iter()
                    .position(|name| *name == worker.graph)
                    .ok_or_else(|| invalid("persistent worker references an unknown graph"))?;
                let stop_flag = worker
                    .stop_flag
                    .as_ref()
                    .ok_or_else(|| invalid("persistent worker requires a stop_flag reference"))?;
                let stop_alloc = self.allocation(&stop_flag.allocation)?;
                let stop_flag_offset = size(stop_flag.offset)?;
                if stop_flag_offset % 4 != 0
                    || stop_flag_offset
                        .checked_add(4)
                        .is_none_or(|end| end > stop_alloc.nbytes)
                {
                    return Err(invalid(
                        "persistent worker stop flag offset must be 4-byte aligned and in bounds",
                    ));
                }
                let (metrics_allocation, metrics_offset, metrics_address, metrics_count) =
                    match (worker.metrics.as_ref(), worker.metrics_count) {
                        (None, 0) => (None, 0usize, 0usize, 0usize),
                        (Some(_), 0) => {
                            return Err(invalid(
                                "persistent worker metrics reference requires a positive metrics_count",
                            ));
                        }
                        (None, _) => {
                            return Err(invalid(
                                "persistent worker metrics_count requires a metrics reference",
                            ));
                        }
                        (Some(metrics), count) => {
                            let metrics_alloc = self.allocation(&metrics.allocation)?;
                            let metrics_offset = size(metrics.offset)?;
                            let count = count as usize;
                            let metrics_bytes = count
                                .checked_mul(std::mem::size_of::<u64>())
                                .ok_or_else(|| {
                                    invalid("persistent worker metrics size overflow")
                                })?;
                            if metrics_offset % std::mem::align_of::<u64>() != 0
                                || metrics_offset
                                    .checked_add(metrics_bytes)
                                    .is_none_or(|end| end > metrics_alloc.nbytes)
                            {
                                return Err(invalid(
                                    "persistent worker metrics offset must be 8-byte aligned and in bounds",
                                ));
                            }
                            let address = metrics_alloc
                                .address
                                .checked_add(metrics_offset)
                                .ok_or_else(|| {
                                    invalid("persistent worker metrics address overflow")
                                })?;
                            (Some(metrics.allocation.clone()), metrics_offset, address, count)
                        }
                    };
                Ok(PersistentWorkerDescriptor {
                    worker_sm_count: worker.worker_sm_count,
                    graph: worker.graph.clone(),
                    handle: self.executables[index] as usize,
                    stop_flag_allocation: stop_flag.allocation.clone(),
                    stop_flag_offset,
                    stop_flag_address: stop_alloc.address + stop_flag_offset,
                    metrics_allocation,
                    metrics_offset,
                    metrics_address,
                    metrics_count,
                    control: self.persistent_worker_control(),
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let async_transfer_channels = self.async_transfer_handles();
        let async_transfers = (!async_transfer_channels.is_empty()).then(|| {
            crate::execution::AsyncTransferHealth::with_pause_mode(std::sync::Arc::new(
                move |allow_paused| {
                    for channel in &async_transfer_channels {
                        if allow_paused {
                            crate::async_transfer::validate_channel_health_paused(
                                channel.name(),
                                channel.rank(),
                                channel.state(),
                                channel.fatal_error(),
                            )?;
                        } else {
                            crate::async_transfer::validate_channel_health(
                                channel.name(),
                                channel.rank(),
                                channel.state(),
                                channel.fatal_error(),
                            )?;
                        }
                    }
                    Ok(())
                },
            ))
        });
        let lazy_graphs = if lazy_graphs.iter().any(Option::is_some) {
            lazy_graphs
        } else {
            Vec::new()
        };
        let manifest = ExecutionManifest {
            tuning_graphs,
            persistent_workers,
            collectives: None,
            async_transfers,
            engram: None,
            host_embed: None,
            cache: self.cache.clone(),
            offload: None,
            abi_version: execution.abi_version,
            completion_token_capacity: crate::execution::resolve_completion_token_capacity(execution.completion_token_capacity),
            context: self.execution_context() as usize,
            device: self.device,
            max_active: size(execution.max_active)?,
            input_frame_bytes: size(execution.input_frame_bytes)?,
            buffers,
            graphs,
            async_transfer_channels: execution.async_transfers.len(),
            queued_upload_module: self.modules.iter()
                .find(|(name, _)| name == crate::queued_copy::MODULE_NAME)
                .map(|(_, handle)| *handle as usize),
            peer_copy_graphs,
            lazy_graphs,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Resolve per-rank CPU-staged host embedding delivery when the loaded core declares
    /// `host_embed_table` + `host_embed_stage` + `host_embed_ready`. Returns `Ok(None)` for
    /// cores without host-embedding staging.
    pub fn host_embed_copy_bytes_for(&self, graph_name: &str) -> usize {
        self.names
            .iter()
            .position(|name| name == graph_name)
            .and_then(|index| self.host_embed_copy_bytes.get(index).copied())
            .unwrap_or(0)
    }

    pub fn host_embed_binding(
        &self,
        rank: usize,
        world: usize,
        manifest: &ExecutionManifest,
        peer_ranks: Option<&[Self]>,
    ) -> Result<Option<crate::host_embed::Binding>> {
        let has_stage = manifest
            .buffers
            .iter()
            .any(|b| b.name == crate::host_embed::STAGE_BUFFER);
        let has_table = manifest
            .buffers
            .iter()
            .any(|b| b.name == crate::host_embed::TABLE_BUFFER);
        let has_consumed = manifest
            .buffers
            .iter()
            .any(|b| b.name == crate::host_embed::CONSUMED_BUFFER);
        let has_event = self.events.contains_key(crate::host_embed::READY_EVENT);
        let has_copies = self.host_embed_copy_bytes.iter().any(|&bytes| bytes > 0);
        if !has_stage && !has_table && !has_consumed && !has_event && !has_copies {
            return Ok(None);
        }
        let table = manifest.buffer(crate::host_embed::TABLE_BUFFER)?;
        let stage = manifest.buffer(crate::host_embed::STAGE_BUFFER)?;
        let ready_event = self
            .events
            .get(crate::host_embed::READY_EVENT)
            .map(|event| *event as usize)
            .ok_or_else(|| invalid("host_embed_ready event is missing"))?;
        if table.shape.len() != 2 || stage.shape.len() != 2 {
            return Err(invalid(
                "host_embed_table and host_embed_stage must be 2D contiguous tensors",
            ));
        }
        let row_bytes = table.shape[1]
            .checked_mul(table.dtype.size())
            .ok_or_else(|| invalid("host_embed row byte width overflow"))?;
        let max_stage_rows = stage.shape[0];
        let mut layouts = Vec::with_capacity(manifest.graphs.len());
        let mut peer_buf = Vec::new();
        for graph in &manifest.graphs {
            let index = self
                .names
                .iter()
                .position(|name| *name == graph.name)
                .ok_or_else(|| invalid("execution references an unknown graph"))?;
            let copy_bytes = self
                .host_embed_copy_bytes
                .get(index)
                .copied()
                .unwrap_or(0);
            let peer_slice = peer_ranks.map(|peers| {
                peer_buf.clear();
                peer_buf.extend(
                    peers
                        .iter()
                        .map(|p| p.host_embed_copy_bytes_for(&graph.name)),
                );
                peer_buf.as_slice()
            });
            layouts.push(crate::host_embed::resolve_graph_layout_with_peers(
                copy_bytes,
                row_bytes,
                max_stage_rows,
                crate::host_embed::effective_token_capacity(graph),
                rank,
                world,
                peer_slice,
            )?);
        }
        let binding = crate::host_embed::Binding {
            rank,
            world,
            ready_event,
            layouts,
        };
        crate::host_embed::validate_manifest_binding(manifest, &binding)?;
        Ok(Some(binding))
    }
}
