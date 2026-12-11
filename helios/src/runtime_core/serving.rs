/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

use super::{NativeResources, format::invalid, protobuf::size};
use crate::{
    Result,
    execution::{
        BufferDescriptor, ExecutionManifest, GraphDescriptor, InputBinding, OutputReadback,
        PersistentWorkerDescriptor, TunedBinding, TuningGraphDescriptor,
    },
};

fn reject_non_serving_host_embed_graphs(
    manifest: &ExecutionManifest,
    copy_bytes_for: impl Fn(&str) -> usize,
) -> Result<()> {
    for tuning in &manifest.tuning_graphs {
        if copy_bytes_for(&tuning.name) > 0 {
            return Err(invalid(format!(
                "tuning graph {} cannot wait on host_embed_ready or copy from host_embed_stage",
                tuning.name
            )));
        }
    }
    for worker in &manifest.persistent_workers {
        if copy_bytes_for(&worker.graph) > 0 {
            return Err(invalid(format!(
                "persistent worker graph {} cannot wait on host_embed_ready or copy from host_embed_stage",
                worker.graph
            )));
        }
    }
    Ok(())
}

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
                    handle: self.executables[index] as usize,
                    batch_capacity: size(g.batch_capacity)?,
                    token_capacity: size(g.token_capacity)?,
                    prefill_capacity: size(g.prefill_capacity)?,
                    estimated_duration_ns: g.estimated_duration_ns,
                    output_bindings: g
                        .output_bindings
                        .iter()
                        .map(|binding| OutputReadback {
                            buffer_name: binding.buffer_name.clone(),
                            rank_zero_only: binding.rank_zero_only,
                        })
                        .collect(),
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
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Resolve per-rank CPU-staged host embedding delivery when the loaded core declares
    /// `host_embed_table` + `host_embed_stage` + `host_embed_ready`. Returns `Ok(None)` for
    /// cores without host-embedding staging.
    pub fn host_embed_copy_bytes_for(&self, graph_name: &str) -> Option<usize> {
        self.names
            .iter()
            .position(|name| name == graph_name)
            .and_then(|index| self.host_embed_copy_bytes.get(index).copied())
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
        reject_non_serving_host_embed_graphs(manifest, |name| {
            self.host_embed_copy_bytes_for(name).unwrap_or(0)
        })?;
        if world > 1 && peer_ranks.is_none() {
            return Err(invalid(
                "host_embed requires all tensor-parallel ranks to be local (multi-host cluster host_embed is unsupported)",
            ));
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
            let copy_bytes = self
                .host_embed_copy_bytes_for(&graph.name)
                .ok_or_else(|| invalid("execution references an unknown graph"))?;
            let peer_slice = peer_ranks.map(|peers| {
                peer_buf.clear();
                peer_buf.extend(
                    peers
                        .iter()
                        .map(|p| p.host_embed_copy_bytes_for(&graph.name).unwrap_or(0)),
                );
                peer_buf.as_slice()
            });
            layouts.push(crate::host_embed::resolve_graph_layout_with_peers(
                copy_bytes,
                row_bytes,
                max_stage_rows,
                graph.packed_tokens(),
                rank,
                world,
                peer_slice,
            )?);
        }
        if layouts.iter().all(|layout| !layout.is_active()) {
            return Ok(None);
        }
        Ok(Some(crate::host_embed::Binding {
            rank,
            world,
            ready_event,
            layouts,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::execution::ABI_VERSION;

    fn minimal_manifest() -> ExecutionManifest {
        ExecutionManifest {
            abi_version: ABI_VERSION,
            completion_token_capacity: 1,
            context: 1,
            device: 0,
            max_active: 1,
            input_frame_bytes: 16,
            async_transfer_channels: 0,
            queued_upload_module: None,
            buffers: vec![],
            graphs: vec![],
            tuning_graphs: vec![TuningGraphDescriptor {
                name: "tune_gemm".into(),
                handle: 1,
                outputs: vec![],
                status_buffer: "tune_status".into(),
            }],
            persistent_workers: vec![PersistentWorkerDescriptor {
                worker_sm_count: 1,
                graph: "worker_loop".into(),
                handle: 2,
                stop_flag_allocation: "stop".into(),
                stop_flag_offset: 0,
                stop_flag_address: 0x1000,
                metrics_allocation: None,
                metrics_offset: 0,
                metrics_address: 0,
                metrics_count: 0,
                control: None,
            }],
            peer_copy_graphs: vec![],
            cache: None,
            collectives: None,
            engram: None,
            host_embed: None,
            async_transfers: None,
            offload: None,
        }
    }

    #[test]
    fn non_serving_tuning_and_persistent_worker_graphs_reject_host_embed_copies() {
        let manifest = minimal_manifest();
        assert!(reject_non_serving_host_embed_graphs(&manifest, |_| 0).is_ok());

        let err = reject_non_serving_host_embed_graphs(&manifest, |name| {
            usize::from(name == "tune_gemm") * 64
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("tuning graph tune_gemm"), "{err}");

        let err = reject_non_serving_host_embed_graphs(&manifest, |name| {
            usize::from(name == "worker_loop") * 64
        })
        .unwrap_err()
        .to_string();
        assert!(err.contains("persistent worker graph worker_loop"), "{err}");
    }
}
