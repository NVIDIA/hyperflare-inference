/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Domain-agnostic controller interface for single-owner whole-handle CUDA VMM sharing
//! between export-certified disposable scratch allocations and an elastic KV cache band.

use std::sync::Arc;

use crate::Result;

/// Exclusive physical owner of the shared CUDA VMM allocation handles across all local ranks.
///
/// Every retained `CUmemGenericAllocationHandle` is mapped at most once at any instant:
/// either at its phase-exclusive scratch virtual address (`PrefillScratch`), at its elastic
/// KV plane virtual address (`KvBand`), or released while sleeping (`Sleeping`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolOwner {
    /// Physical handles back the phase-exclusive disposable scratch allocations (`prefill_graph_pool`).
    /// The elastic KV page band `[permanent_kv_pages, permanent_kv_pages + elastic_kv_pages)` is unmapped.
    PrefillScratch,
    /// Physical handles back the elastic KV page band `[permanent_kv_pages, permanent_kv_pages + elastic_kv_pages)`.
    /// The shared portion of phase-exclusive disposable scratch is unmapped.
    KvBand,
    /// Physical handles have been unmapped and released during VMM GPU sleep.
    Sleeping,
}

/// Lockstep single-owner CUDA VMM transition controller spanning all local ranks.
pub trait SharedPoolController: Send + Sync {
    /// Return the current unanimous physical owner across all local ranks.
    ///
    /// Fails closed if the underlying model has been torn down, any rank is poisoned,
    /// or ranks disagree on ownership.
    fn owner(&self) -> Result<PoolOwner>;

    /// Atomically transfer physical handle ownership across every local rank to `target`
    /// (`PrefillScratch` or `KvBand`).
    ///
    /// Callers must drain all in-flight GPU execution and ensure zero live references to the
    /// outgoing side before invoking this transition.
    fn transition(&self, target: PoolOwner) -> Result<()>;
}

/// Execution-manifest binding describing a shared physical scratch/KV pool across local ranks.
#[derive(Clone)]
pub struct SharedPoolBinding {
    /// Permanent device-VRAM KV page boundary (`D_perm`). Pages `[0, permanent_kv_pages)` and
    /// all snapshot row aliases remain permanently resident in device VRAM.
    pub permanent_kv_pages: u32,
    /// Elastic device-VRAM KV page count (`D_elastic`). Pages
    /// `[permanent_kv_pages, permanent_kv_pages + elastic_kv_pages)` share whole VMM handles
    /// with phase-exclusive disposable scratch.
    pub elastic_kv_pages: u32,
    /// Parallel to `ExecutionManifest.graphs`: true for every serving graph whose signed
    /// allocation reachability references any allocation backed by this shared pool.
    pub graph_requires_shared_pool: Vec<bool>,
    controller: Arc<dyn SharedPoolController>,
}

impl SharedPoolBinding {
    pub fn new(
        permanent_kv_pages: u32,
        elastic_kv_pages: u32,
        graph_requires_shared_pool: Vec<bool>,
        controller: Arc<dyn SharedPoolController>,
    ) -> Self {
        Self {
            permanent_kv_pages,
            elastic_kv_pages,
            graph_requires_shared_pool,
            controller,
        }
    }

    /// Total device-VRAM KV page boundary (`permanent_kv_pages + elastic_kv_pages`).
    pub fn device_kv_pages(&self) -> u32 {
        self.permanent_kv_pages
            .saturating_add(self.elastic_kv_pages)
    }

    /// True when serving graph `graph_index` requires `PoolOwner::PrefillScratch`.
    pub fn requires_shared_pool(&self, graph_index: usize) -> bool {
        self.graph_requires_shared_pool
            .get(graph_index)
            .copied()
            .unwrap_or(false)
    }

    pub fn owner(&self) -> Result<PoolOwner> {
        self.controller.owner()
    }

    pub fn transition(&self, target: PoolOwner) -> Result<()> {
        self.controller.transition(target)
    }

    /// True when two rank manifests share the identical shared-pool geometry and controller.
    pub fn same_layout(&self, other: &Self) -> bool {
        self.permanent_kv_pages == other.permanent_kv_pages
            && self.elastic_kv_pages == other.elastic_kv_pages
            && self.graph_requires_shared_pool == other.graph_requires_shared_pool
            && Arc::ptr_eq(&self.controller, &other.controller)
    }
}

impl std::fmt::Debug for SharedPoolBinding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SharedPoolBinding")
            .field("permanent_kv_pages", &self.permanent_kv_pages)
            .field("elastic_kv_pages", &self.elastic_kv_pages)
            .field(
                "shared_pool_graphs",
                &self
                    .graph_requires_shared_pool
                    .iter()
                    .filter(|&&b| b)
                    .count(),
            )
            .finish()
    }
}
