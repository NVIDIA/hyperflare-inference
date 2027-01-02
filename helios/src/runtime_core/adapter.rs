/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Live discovery, cryptographic verification, and quiesced VMM execution for signed
//! weight-patching adapter cores.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs,
    path::{Component, Path, PathBuf},
    ptr::null_mut,
    sync::{Arc, Mutex, Weak},
    time::{Instant, SystemTime},
};

#[cfg(unix)]
use std::os::unix::fs::MetadataExt;

use super::{
    PartitionClusterContext, ResolvedAllocation,
    driver::{
        Access, AllocationProperties, CU_STREAM_NON_BLOCKING, Driver, Handle, Location,
    },
    format::{Graph, Memory, invalid},
    payload::{self, DeviceLoadPlan, Files as _},
    protection::{AuthorizedKind, Publisher, VerifiedCore},
    sleep::{RankVmmState, ResolvedDeviceRelocation},
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    core::{
        cache,
        schema::{
            ContractMode, RankSignedInitializers, base_span_metadata_commitment,
            validate_contract_mode,
        },
    },
    execution::{
        AdapterCohort, AdapterController, AdapterDescriptor, AdapterSpec, AdapterSwitchOutcome,
        GraphKind, PatchPhase, ResolvedAdapter, canonical_scale, merge_va_ranges, union_va_ranges,
    },
};

/// Publisher verification policy reused from `flare run` for authenticating adapter cores.
#[derive(Clone, Debug)]
pub struct AdapterTrustPolicy {
    pub publishers: Vec<Publisher>,
    /// Publisher namespaces explicitly accepted for loading adapter cores (empty accepts any
    /// publisher in `publishers`, matching already-approved trust-store keys).
    pub accepted_namespaces: Vec<String>,
}

impl AdapterTrustPolicy {
    pub fn new(publishers: Vec<Publisher>, accepted_namespaces: Vec<String>) -> Self {
        Self {
            publishers,
            accepted_namespaces,
        }
    }

    fn is_namespace_accepted(&self, namespace: &str) -> bool {
        self.accepted_namespaces.is_empty()
            || self
                .accepted_namespaces
                .iter()
                .any(|accepted| accepted == namespace)
    }
}

#[derive(Clone, Debug)]
struct DiscoveredAdapter {
    id: String,
    adapter_name: String,
    core_id: [u8; 32],
    base_model_identity: String,
    default_scale: f32,
    phases: Vec<PatchPhase>,
    touched_bytes: u64,
    weight_bytes: u64,
    path: PathBuf,
}

struct AdapterAllocationSpec {
    name: String,
    fixed_va: u64,
    nbytes: usize,
    has_payload: bool,
    is_staging: bool,
    /// True when this allocation holds adapter-specific initialized data (payloads, relocations,
    /// or `adapter_scale`) and must retain a private physical handle across the cohort switch.
    is_private: bool,
}

struct PhaseGraphState {
    graph_header: Graph,
    graph_bytes: Vec<u8>,
    executable: Option<Handle>,
}

struct StagedTargetGraphs {
    begin: PhaseGraphState,
    accumulate: PhaseGraphState,
    commit: PhaseGraphState,
}

impl StagedTargetGraphs {
    fn phase_mut(&mut self, phase: PatchPhase) -> &mut PhaseGraphState {
        match phase {
            PatchPhase::Begin => &mut self.begin,
            PatchPhase::Accumulate => &mut self.accumulate,
            PatchPhase::Commit => &mut self.commit,
        }
    }
}

struct LoadedAdapterRank {
    rank_vmm: Weak<Mutex<RankVmmState>>,
    driver: Arc<Driver>,
    context: Handle,
    execution_context: Handle,
    device: i32,
    rank: usize,
    host_vmm: bool,
    partition_cluster: Option<PartitionClusterContext>,
    source_path: PathBuf,
    base_va_spans: Vec<(u64, u64)>,
    allocations: Vec<AdapterAllocationSpec>,
    reference_allocations: HashMap<String, ResolvedAllocation>,
    device_plan: DeviceLoadPlan,
    relocations: Vec<ResolvedDeviceRelocation>,
    scale_address: Option<u64>,
    modules: Vec<(String, Handle)>,
    functions: HashMap<usize, Handle>,
    function_symbols: HashMap<usize, String>,
    direct_phases: HashMap<PatchPhase, PhaseGraphState>,
    staged_targets: BTreeMap<String, StagedTargetGraphs>,
    _retained_files: Vec<Arc<std::fs::File>>,
    undrained: bool,
}

// SAFETY: CUDA handles are accessed strictly while holding `NativeAdapterController`'s state mutex
// (or the base rank's `RankVmmState` mutex during teardown/drop) with `cuCtxSetCurrent` issued
// before every driver call.
unsafe impl Send for LoadedAdapterRank {}

impl Drop for LoadedAdapterRank {
    fn drop(&mut self) {
        if self.undrained {
            // Unconfirmed GPU work may still reference modules or graphs; leak until process exit.
            return;
        }
        let Some(rank_lock) = self.rank_vmm.upgrade() else {
            // Base rank VMM state and CUDA contexts have already been torn down.
            return;
        };
        let vmm = rank_lock.lock().unwrap_or_else(|e| e.into_inner());
        if vmm.adapter_view().poisoned {
            // Teardown or an unconfirmed drain has invalidated the rank's CUDA contexts.
            return;
        }
        let mut executables = Vec::new();
        for phase in self.direct_phases.values_mut() {
            if let Some(exec) = phase.executable.take() {
                executables.push(exec);
            }
        }
        for target in self.staged_targets.values_mut() {
            for phase in [&mut target.begin, &mut target.accumulate, &mut target.commit] {
                if let Some(exec) = phase.executable.take() {
                    executables.push(exec);
                }
            }
        }
        if executables.is_empty() && self.modules.is_empty() {
            return;
        }
        unsafe {
            let mut previous = null_mut();
            if (self.driver.context_get)(&mut previous) != 0 {
                return;
            }
            let mut current = previous;
            if !executables.is_empty() && (self.driver.context_set)(self.execution_context) == 0 {
                current = self.execution_context;
                for exec in executables {
                    let _ = (self.driver.executable_destroy)(exec);
                }
            }
            if !self.modules.is_empty() && (self.driver.context_set)(self.context) == 0 {
                current = self.context;
                for (_, module) in self.modules.drain(..) {
                    let _ = (self.driver.module_unload)(module);
                }
            }
            if current != previous {
                let _ = (self.driver.context_set)(previous);
            }
        }
    }
}

struct LoadedAdapter {
    ranks: Vec<LoadedAdapterRank>,
}

/// CPU-verified adapter rank metadata and plans ready for paused CUDA module loading.
struct PreparedAdapterRank {
    rank_vmm: Weak<Mutex<RankVmmState>>,
    driver: Arc<Driver>,
    context: Handle,
    execution_context: Handle,
    device: i32,
    rank: usize,
    host_vmm: bool,
    partition_cluster: Option<PartitionClusterContext>,
    rank_core: super::format::Core,
    source_path: PathBuf,
    base_va_spans: Vec<(u64, u64)>,
    allocations: Vec<AdapterAllocationSpec>,
    reference_allocations: HashMap<String, ResolvedAllocation>,
    device_plan: DeviceLoadPlan,
    relocations: Vec<ResolvedDeviceRelocation>,
    scale_address: Option<u64>,
    direct_phases: HashMap<PatchPhase, PhaseGraphState>,
    staged_targets: BTreeMap<String, StagedTargetGraphs>,
    retained_files: Vec<Arc<std::fs::File>>,
}

// SAFETY: CUDA handles are only dereferenced on the scoped adapter CUDA thread after
// `super::load_adapter_rank_modules` binds `self.context` via `cuCtxSetCurrent` while persistent
// workers are paused.
unsafe impl Send for PreparedAdapterRank {}

struct PreparedAdapter {
    source: super::protection::PayloadSource,
    ranks: Vec<PreparedAdapterRank>,
}

impl PreparedAdapter {
    /// Load cubins, initialized globals, and kernel functions for every local rank into its CUDA
    /// context while persistent workers and async-transfer channels are paused.
    fn load_modules_paused(self) -> Result<LoadedAdapter> {
        let Self { source, ranks } = self;
        let mut loaded_ranks = Vec::with_capacity(ranks.len());
        for prepared in ranks {
            let (modules, functions, function_symbols) = unsafe {
                super::load_adapter_rank_modules(
                    &prepared.driver,
                    prepared.context,
                    &source,
                    &prepared.rank_core,
                    &prepared.reference_allocations,
                )?
            };
            loaded_ranks.push(LoadedAdapterRank {
                rank_vmm: prepared.rank_vmm,
                driver: prepared.driver,
                context: prepared.context,
                execution_context: prepared.execution_context,
                device: prepared.device,
                rank: prepared.rank,
                host_vmm: prepared.host_vmm,
                partition_cluster: prepared.partition_cluster,
                source_path: prepared.source_path,
                base_va_spans: prepared.base_va_spans,
                allocations: prepared.allocations,
                reference_allocations: prepared.reference_allocations,
                device_plan: prepared.device_plan,
                relocations: prepared.relocations,
                scale_address: prepared.scale_address,
                modules,
                functions,
                function_symbols,
                direct_phases: prepared.direct_phases,
                staged_targets: prepared.staged_targets,
                _retained_files: prepared.retained_files,
                undrained: false,
            });
        }
        Ok(LoadedAdapter {
            ranks: loaded_ranks,
        })
    }
}

/// Physical VMM backing for one adapter rank retained in VRAM across one cohort switch.
///
/// Each entry pairs an allocation index in `LoadedAdapterRank::allocations` with the physical
/// handle (`CUmemGenericAllocationHandle`) mapped to that allocation's fixed VA when active:
/// - `is_staging` allocations bind the cohort-wide shared staging handle (`shared_staging`)
/// - zero-payload non-private scratch allocations bind cohort-wide `shared_scratch[slot]`
/// - `is_private` allocations own a private handle loaded once per cohort switch.
struct AdapterRankBindings {
    /// `(fixed_va, mapped_len, physical_handle)` mapped whenever this adapter is active.
    mappings: Vec<(u64, usize, u64)>,
}

/// Cohort-scoped CUDA VMM session for one rank executing both direct whole-adapter graphs and
/// inverted per-target staged `BEGIN -> ACCUMULATE* -> COMMIT` graphs over a single shared
/// physical staging allocation, releasing every physical handle and VA reservation on drop.
struct CohortRankSession<'a> {
    driver: &'a Driver,
    context: Handle,
    execution_context: Handle,
    access: Access,
    stream: Handle,
    /// Currently mapped `(fixed_va, mapped_len, physical_handle)` entries for `active_adapter`.
    active_adapter: Option<usize>,
    active_mapped: Vec<(u64, usize, u64)>,
    bindings: Vec<AdapterRankBindings>,
    /// Owned physical handles freed on drop (private payload handles + shared staging + shared scratch).
    owned_handles: Vec<u64>,
    /// Merged 1 GiB fixed VA reservations covering all cohort adapters on this rank.
    reservations: Vec<(u64, usize)>,
    /// True while asynchronous uploads/memsets on `self.context` await `cuCtxSynchronize`.
    needs_context_sync: bool,
    undrained: bool,
}

impl<'a> CohortRankSession<'a> {
    unsafe fn prepare(
        driver: &'a Driver,
        ranks: &[&LoadedAdapterRank],
        scales: &[f32],
        undrained_out: &mut bool,
    ) -> Result<Self> {
        let first = ranks
            .first()
            .ok_or_else(|| invalid("cohort rank session requires at least one adapter"))?;
        let context = first.context;
        let execution_context = first.execution_context;
        let device = first.device;
        let prop = AllocationProperties {
            kind: 1, // CU_MEM_ALLOCATION_TYPE_PINNED
            handles: 0,
            location: Location {
                kind: 1, // CU_MEM_LOCATION_TYPE_DEVICE
                device,
            },
            windows: null_mut(),
            flags: [0; 8],
        };
        let access = Access {
            location: prop.location,
            flags: 3, // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        };

        unsafe {
            driver.check(
                "cuCtxSetCurrent(adapter_cohort_prepare)",
                (driver.context_set)(context),
            )?;
        }
        let mut granularity = 0usize;
        unsafe {
            driver.check(
                "cuMemGetAllocationGranularity(adapter)",
                (driver.granularity)(&mut granularity, &prop, 0),
            )?;
        }
        let gran = granularity.max(4096);
        let res_gran = (gran as u64).max(1u64 << 30);

        let mut session = Self {
            driver,
            context,
            execution_context,
            access,
            stream: null_mut(),
            active_adapter: None,
            active_mapped: Vec::new(),
            bindings: Vec::with_capacity(ranks.len()),
            owned_handles: Vec::new(),
            reservations: Vec::new(),
            needs_context_sync: false,
            undrained: false,
        };

        // 1. Reserve merged 1 GiB fixed VA windows covering every adapter in this cohort once,
        // and collect requested mapped sizes per shared region (`staging` and each `scratch` slot).
        let mut raw_res: Vec<(u64, u64)> = Vec::new();
        let mut staging_sizes: Vec<usize> = Vec::new();
        let mut scratch_sizes: Vec<Vec<usize>> = Vec::new();
        for rank in ranks {
            let mut scratch_slot = 0usize;
            for alloc in &rank.allocations {
                if alloc.nbytes == 0 {
                    continue;
                }
                let mapped_len = alloc.nbytes.div_ceil(gran) * gran;
                let start = alloc.fixed_va & !(res_gran - 1);
                let end = alloc
                    .fixed_va
                    .saturating_add(mapped_len as u64)
                    .div_ceil(res_gran)
                    .saturating_mul(res_gran);
                raw_res.push((start, end));
                if alloc.is_staging {
                    staging_sizes.push(mapped_len);
                } else if !alloc.is_private {
                    if scratch_slot >= scratch_sizes.len() {
                        scratch_sizes.push(vec![mapped_len]);
                    } else {
                        scratch_sizes[scratch_slot].push(mapped_len);
                    }
                    scratch_slot += 1;
                }
            }
        }
        for (res_start, res_end) in merge_va_ranges(raw_res) {
            let res_len = usize::try_from(res_end - res_start).map_err(|_| {
                Error::execution(
                    ExecutionError::Manifest,
                    "adapter VA reservation size overflow",
                )
            })?;
            let mut va = 0u64;
            unsafe {
                driver.check(
                    "cuMemAddressReserve(adapter_cohort)",
                    (driver.reserve)(&mut va, res_len, gran, res_start, 0),
                )?;
            }
            if va != res_start {
                unsafe {
                    let _ = (driver.release_address)(va, res_len);
                }
                return Err(Error::execution(
                    ExecutionError::Manifest,
                    format!(
                        "adapter cohort could not reserve fixed VA window 0x{res_start:x} ({res_len} bytes, got 0x{va:x})"
                    ),
                ));
            }
            session.reservations.push((va, res_len));
        }

        // 2. Allocate shared physical handles for staging and zero-payload scratch partitioned at
        // the cohort's distinct mapped-size boundaries so every `cuMemMap` maps a full handle
        // (`cuMemMap` rejects partial-handle mappings with `CUDA_ERROR_NOT_SUPPORTED`) while total
        // physical VRAM equals the cohort peak (`max`) and prefixes alias identical bytes.
        let mut create_shared_chunks = |sizes: &[usize], label: &str| -> Result<Vec<(usize, u64)>> {
            let chunk_lens = partition_shared_handle_sizes(sizes);
            let mut chunks = Vec::with_capacity(chunk_lens.len());
            for chunk_len in chunk_lens {
                let mut handle = 0u64;
                unsafe {
                    driver.check(
                        label,
                        (driver.physical_create)(&mut handle, chunk_len, &prop, 0),
                    )?;
                }
                session.owned_handles.push(handle);
                chunks.push((chunk_len, handle));
            }
            Ok(chunks)
        };
        let shared_staging_chunks =
            create_shared_chunks(&staging_sizes, "cuMemCreate(adapter_shared_staging)")?;
        let mut shared_scratch_chunks = Vec::with_capacity(scratch_sizes.len());
        for slot_sizes in &scratch_sizes {
            shared_scratch_chunks.push(create_shared_chunks(
                slot_sizes,
                "cuMemCreate(adapter_shared_scratch)",
            )?);
        }

        // 3. Allocate private physical handles for each adapter, load payloads + relocations +
        // scale ONCE into VRAM, then unmap VAs while retaining the populated handles.
        for (rank, &scale) in ranks.iter().zip(scales.iter()) {
            let mut mappings = Vec::with_capacity(rank.allocations.len());
            let mut private_to_load: Vec<(u64, usize, u64, bool)> = Vec::new();
            let mut scratch_slot = 0usize;
            for alloc in &rank.allocations {
                if alloc.nbytes == 0 {
                    continue;
                }
                let mapped_len = alloc.nbytes.div_ceil(gran) * gran;
                if alloc.is_staging {
                    append_chunked_mappings(
                        alloc.fixed_va,
                        mapped_len,
                        &shared_staging_chunks,
                        &mut mappings,
                    )?;
                } else if !alloc.is_private {
                    append_chunked_mappings(
                        alloc.fixed_va,
                        mapped_len,
                        &shared_scratch_chunks[scratch_slot],
                        &mut mappings,
                    )?;
                    scratch_slot += 1;
                } else {
                    let mut phys = 0u64;
                    unsafe {
                        driver.check(
                            "cuMemCreate(adapter_private)",
                            (driver.physical_create)(&mut phys, mapped_len, &prop, 0),
                        )?;
                    }
                    session.owned_handles.push(phys);
                    private_to_load.push((alloc.fixed_va, mapped_len, phys, alloc.has_payload));
                    mappings.push((alloc.fixed_va, mapped_len, phys));
                }
            }
            session.bindings.push(AdapterRankBindings { mappings });

            // Populate private allocations once.
            if !private_to_load.is_empty() {
                unsafe {
                    for &(va, mapped_len, phys, _) in &private_to_load {
                        driver.check(
                            "cuMemMap(adapter_load)",
                            (driver.map)(va, mapped_len, 0, phys, 0),
                        )?;
                        session.active_mapped.push((va, mapped_len, phys));
                        driver.check(
                            "cuMemSetAccess(adapter_load)",
                            (driver.access)(va, mapped_len, &session.access, 1),
                        )?;
                    }
                    session.needs_context_sync = true;
                    let upload_result: Result<()> = (|| {
                        for &(va, mapped_len, _, has_payload) in &private_to_load {
                            if !has_payload {
                                driver.check(
                                    "cuMemsetD8_v2(adapter_private_zero)",
                                    (driver.zero)(va, 0, mapped_len),
                                )?;
                            }
                        }
                        payload::load_device_plan_direct(
                            driver,
                            &rank.source_path,
                            &rank.device_plan,
                        )?;
                        for reloc in &rank.relocations {
                            super::apply_adapter_relocation(
                                driver,
                                reloc.target_address,
                                reloc.destination_address,
                                reloc.kind,
                            )?;
                        }
                        if let Some(scale_addr) = rank.scale_address {
                            let bytes = scale.to_le_bytes();
                            driver.check(
                                "cuMemcpyHtoD_v2(adapter_scale)",
                                (driver.upload)(scale_addr, bytes.as_ptr().cast(), 4),
                            )?;
                        }
                        Ok(())
                    })();
                    let sync_rc = if (driver.context_set)(context) != 0 {
                        -1
                    } else {
                        (driver.context_sync)()
                    };
                    if sync_rc != 0 {
                        session.undrained = true;
                        *undrained_out = true;
                        if let Err(err) = upload_result {
                            return Err(err);
                        }
                        driver.check("cuCtxSynchronize(adapter_load)", sync_rc)?;
                    }
                    session.needs_context_sync = false;
                    upload_result?;
                    while let Some(&(va, mapped_len, _)) = session.active_mapped.last() {
                        driver.check(
                            "cuMemUnmap(adapter_load)",
                            (driver.unmap)(va, mapped_len),
                        )?;
                        session.active_mapped.pop();
                    }
                }
            }
        }

        // 4. Create one execution stream on `execution_context`.
        unsafe {
            driver.check(
                "cuCtxSetCurrent(adapter_stream_create)",
                (driver.context_set)(execution_context),
            )?;
            driver.check(
                "cuStreamCreate(adapter_cohort)",
                (driver.stream_create)(&mut session.stream, CU_STREAM_NON_BLOCKING),
            )?;
        }

        Ok(session)
    }

    /// Ensure adapter `adapter_idx` is currently mapped at its fixed VAs. No-op if already mapped;
    /// otherwise drains `self.stream` and updates only the VMM mappings that differ from the
    /// currently mapped set (leaving identical shared staging / scratch mappings untouched).
    unsafe fn switch_to(&mut self, adapter_idx: usize) -> Result<()> {
        if self.active_adapter == Some(adapter_idx) {
            return Ok(());
        }
        let target_mappings = &self.bindings[adapter_idx].mappings;
        let overlaps = |a_va: u64, a_len: usize, b_va: u64, b_len: usize| -> bool {
            let a_end = a_va.saturating_add(a_len as u64);
            let b_end = b_va.saturating_add(b_len as u64);
            a_va < b_end && b_va < a_end
        };

        // Keep any existing mapping that appears verbatim in `target_mappings` and does not
        // overlap any distinct entry in `target_mappings`.
        let mut kept: Vec<(u64, usize, u64)> = Vec::with_capacity(self.active_mapped.len());
        let mut to_unmap: Vec<(u64, usize)> = Vec::new();
        for &cur in &self.active_mapped {
            let exact_match = target_mappings.contains(&cur);
            let collides = exact_match
                && target_mappings
                    .iter()
                    .any(|&t| t != cur && overlaps(cur.0, cur.1, t.0, t.1));
            if exact_match && !collides {
                kept.push(cur);
            } else {
                to_unmap.push((cur.0, cur.1));
            }
        }
        let to_map: Vec<(u64, usize, u64)> = target_mappings
            .iter()
            .copied()
            .filter(|m| !kept.contains(m))
            .collect();

        unsafe {
            if !self.active_mapped.is_empty() {
                self.driver.check(
                    "cuCtxSetCurrent(adapter_switch_sync)",
                    (self.driver.context_set)(self.execution_context),
                )?;
                let sync_rc = (self.driver.stream_sync)(self.stream);
                if sync_rc != 0 {
                    self.undrained = true;
                    self.driver
                        .check("cuStreamSynchronize(adapter_switch)", sync_rc)?;
                }
            }
            if !to_unmap.is_empty() || !to_map.is_empty() {
                self.driver.check(
                    "cuCtxSetCurrent(adapter_switch_map)",
                    (self.driver.context_set)(self.context),
                )?;
                self.active_adapter = None;
                for (va, len) in to_unmap.into_iter().rev() {
                    self.driver
                        .check("cuMemUnmap(adapter_switch)", (self.driver.unmap)(va, len))?;
                    if let Some(pos) = self
                        .active_mapped
                        .iter()
                        .rposition(|&(m_va, m_len, _)| m_va == va && m_len == len)
                    {
                        self.active_mapped.remove(pos);
                    }
                }
                for (va, mapped_len, phys) in to_map {
                    self.driver.check(
                        "cuMemMap(adapter_switch)",
                        (self.driver.map)(va, mapped_len, 0, phys, 0),
                    )?;
                    self.active_mapped.push((va, mapped_len, phys));
                    self.driver.check(
                        "cuMemSetAccess(adapter_switch)",
                        (self.driver.access)(va, mapped_len, &self.access, 1),
                    )?;
                }
            }
            self.active_adapter = Some(adapter_idx);
        }
        Ok(())
    }

    unsafe fn launch_graph(&mut self, exec: Handle) -> Result<()> {
        unsafe {
            self.driver.check(
                "cuCtxSetCurrent(adapter_launch)",
                (self.driver.context_set)(self.execution_context),
            )?;
            self.driver.check(
                "cuGraphLaunch(adapter)",
                (self.driver.graph_launch)(exec, self.stream),
            )?;
        }
        Ok(())
    }

    /// Synchronize the execution stream, unmap any active adapter, and destroy the stream.
    unsafe fn finish(mut self) -> Result<()> {
        unsafe {
            self.driver.check(
                "cuCtxSetCurrent(adapter_finish)",
                (self.driver.context_set)(self.execution_context),
            )?;
            let sync_rc = (self.driver.stream_sync)(self.stream);
            if sync_rc != 0 {
                self.undrained = true;
                return self
                    .driver
                    .check("cuStreamSynchronize(adapter_finish)", sync_rc);
            }
            self.driver.check(
                "cuStreamDestroy(adapter_finish)",
                (self.driver.stream_destroy)(self.stream),
            )?;
            self.stream = null_mut();
        }
        Ok(())
    }
}

impl Drop for CohortRankSession<'_> {
    fn drop(&mut self) {
        if self.undrained {
            return;
        }
        unsafe {
            if self.needs_context_sync {
                if (self.driver.context_set)(self.context) != 0 || (self.driver.context_sync)() != 0
                {
                    // Emergency drain failed; leak handles so GPU work never touches freed memory.
                    self.undrained = true;
                    return;
                }
                self.needs_context_sync = false;
            }
            if !self.stream.is_null() {
                if (self.driver.context_set)(self.execution_context) != 0
                    || (self.driver.stream_sync)(self.stream) != 0
                {
                    // Emergency drain failed; leak handles so GPU work never touches freed memory.
                    self.undrained = true;
                    return;
                }
                let _ = (self.driver.stream_destroy)(self.stream);
                self.stream = null_mut();
            }
            let _ = (self.driver.context_set)(self.context);
            for (va, len, _) in self.active_mapped.drain(..).rev() {
                let _ = (self.driver.unmap)(va, len);
            }
            for handle in self.owned_handles.drain(..).rev() {
                let _ = (self.driver.physical_release)(handle);
            }
            for (va, len) in self.reservations.drain(..).rev() {
                let _ = (self.driver.release_address)(va, len);
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CandidateStamp {
    hint_id: Option<String>,
    path: PathBuf,
    len: Option<u64>,
    modified: Option<SystemTime>,
    #[cfg(unix)]
    ino: Option<u64>,
    #[cfg(unix)]
    ctime: Option<(i64, i64)>,
}

struct DiscoveryCache {
    fingerprint: Vec<CandidateStamp>,
    discovered: Vec<DiscoveredAdapter>,
}

fn candidate_stamp(hint_id: Option<String>, path: PathBuf) -> CandidateStamp {
    let meta = fs::metadata(path.join("model.safetensors")).ok();
    CandidateStamp {
        hint_id,
        path,
        len: meta.as_ref().map(fs::Metadata::len),
        modified: meta.as_ref().and_then(|m| m.modified().ok()),
        #[cfg(unix)]
        ino: meta.as_ref().map(MetadataExt::ino),
        #[cfg(unix)]
        ctime: meta.as_ref().map(|m| (m.ctime(), m.ctime_nsec())),
    }
}

struct AdapterControllerState {
    active: AdapterCohort,
    loaded: HashMap<[u8; 32], LoadedAdapter>,
    /// Merged half-open dirty base VA intervals per rank modified since clean base weights.
    /// `None` forces a full base-weight reload on that rank.
    dirty_va_ranges: Vec<Option<Vec<(u64, u64)>>>,
    poisoned: bool,
    undrained: bool,
}

impl AdapterControllerState {
    fn mark_all_loaded_undrained(&mut self) {
        for adapter in self.loaded.values_mut() {
            for rank in &mut adapter.ranks {
                rank.undrained = true;
            }
        }
    }
}

impl Drop for AdapterControllerState {
    fn drop(&mut self) {
        if self.undrained {
            self.mark_all_loaded_undrained();
        }
    }
}

/// Native Helios adapter controller executing signed weight-patching adapter cores against a
/// loaded base model's fixed-VA GPU weight allocations.
pub struct NativeAdapterController {
    base_model_identity: String,
    base_architecture: [i32; 2],
    base_tensor_parallel: u32,
    /// Global TP rank ordinals owned by this process (e.g. `[0, 1]` for single-host TP=2,
    /// `[0]` on host 0 and `[1]` on host 1 for multi-host TP=2).
    local_rank_ordinals: Vec<usize>,
    ranks: Vec<Weak<Mutex<RankVmmState>>>,
    /// Per-rank mapped non-pinned fixed allocations sorted by ascending base virtual address.
    base_allocations: Vec<Vec<(String, u64, usize)>>,
    base_reservations: Vec<Vec<(u64, u64)>>,
    base_initializers: Vec<RankSignedInitializers>,
    adapter_roots: Vec<PathBuf>,
    trust: AdapterTrustPolicy,
    discovery_cache: Mutex<Option<DiscoveryCache>>,
    state: Mutex<AdapterControllerState>,
}

impl NativeAdapterController {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        base_model_identity: String,
        base_architecture: [i32; 2],
        base_tensor_parallel: u32,
        local_rank_ordinals: Vec<usize>,
        ranks: Vec<Weak<Mutex<RankVmmState>>>,
        base_allocations: Vec<HashMap<String, (u64, usize)>>,
        base_reservations: Vec<Vec<(u64, u64)>>,
        base_initializers: Vec<RankSignedInitializers>,
        adapter_roots: Vec<PathBuf>,
        trust: AdapterTrustPolicy,
    ) -> Result<Arc<Self>> {
        let rank_count = ranks.len();
        if local_rank_ordinals.len() != rank_count {
            return Err(invalid(format!(
                "adapter controller local_rank_ordinals length {} does not match local rank count {rank_count}",
                local_rank_ordinals.len()
            )));
        }
        let mut seen_ordinals = std::collections::HashSet::with_capacity(rank_count);
        for &ordinal in &local_rank_ordinals {
            if !seen_ordinals.insert(ordinal) {
                return Err(invalid(format!(
                    "adapter controller contains duplicate local rank ordinal {ordinal}"
                )));
            }
            if ordinal >= base_tensor_parallel as usize {
                return Err(invalid(format!(
                    "adapter controller local rank ordinal {ordinal} is outside base tensor_parallel {base_tensor_parallel}"
                )));
            }
        }
        let base_allocations: Vec<Vec<(String, u64, usize)>> = base_allocations
            .into_iter()
            .map(|rank_map| {
                let mut sorted: Vec<(String, u64, usize)> = rank_map
                    .into_iter()
                    .filter(|(_, (_, nbytes))| *nbytes > 0)
                    .map(|(name, (addr, nbytes))| (name, addr, nbytes))
                    .collect();
                sorted.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
                sorted
            })
            .collect();
        Ok(Arc::new(Self {
            base_model_identity,
            base_architecture,
            base_tensor_parallel,
            local_rank_ordinals,
            ranks,
            base_allocations,
            base_reservations,
            base_initializers,
            adapter_roots: deduplicate_adapter_roots(adapter_roots),
            trust,
            discovery_cache: Mutex::new(None),
            state: Mutex::new(AdapterControllerState {
                active: AdapterCohort::base(),
                loaded: HashMap::new(),
                dirty_va_ranges: vec![Some(Vec::new()); rank_count],
                poisoned: false,
                undrained: false,
            }),
        }))
    }

    /// Verify every `AdapterBaseSpan` for one rank against its mapped non-pinned fixed
    /// allocations (sorted by ascending base virtual address) and signed initializer metadata
    /// commitments, returning merged touched base VA intervals.
    ///
    /// Spans resolve by virtual-address containment (`[fixed_va + byte_offset, fixed_va +
    /// byte_offset + byte_length)`) rather than allocation name so an adapter exported against one
    /// core build remains compatible with another build of the same weights whenever the patched
    /// weight bytes occupy the exact same GPU virtual addresses, even if sequential allocation
    /// names changed because of added resolution or scratch allocations.
    fn verify_rank_base_spans(
        &self,
        adapter_id: &str,
        rank_idx: usize,
        base_spans: &[super::protobuf::wire::AdapterBaseSpan],
        base_allocs: &[(&str, u64, usize)],
    ) -> Result<Vec<(u64, u64)>> {
        if base_spans.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("adapter '{adapter_id}' rank {rank_idx} declares no base weight spans"),
            ));
        }
        let rank_inits = self.base_initializers.get(rank_idx).ok_or_else(|| {
            Error::admission(
                AdmissionError::Invalid,
                format!("base model rank {rank_idx} lacks signed payload initializer metadata"),
            )
        })?;
        let mut raw_base_va_spans = Vec::with_capacity(base_spans.len());
        for span in base_spans {
            if span.byte_length == 0 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("adapter '{adapter_id}' declares empty base span on rank {rank_idx}"),
                ));
            }
            let va_start = span
                .fixed_va
                .checked_add(span.byte_offset)
                .ok_or_else(|| invalid("adapter base span VA overflow"))?;
            let va_end = va_start
                .checked_add(span.byte_length)
                .ok_or_else(|| invalid("adapter base span VA end overflow"))?;
            let idx = base_allocs.partition_point(|&(_, base_va, _)| base_va <= va_start);
            let (alloc_name, alloc_va, _alloc_nbytes) = idx
                .checked_sub(1)
                .and_then(|i| base_allocs.get(i).copied())
                .filter(|&(_, base_va, base_nbytes)| {
                    base_va
                        .checked_add(base_nbytes as u64)
                        .is_some_and(|base_end| va_start >= base_va && va_end <= base_end)
                })
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "adapter '{adapter_id}' base span [0x{va_start:x}..0x{va_end:x}) ({:?}+0x{:x}, {} bytes) is not contained in any mapped base allocation on rank {rank_idx}",
                            span.allocation, span.byte_offset, span.byte_length
                        ),
                    )
                })?;
            let actual_offset = va_start - alloc_va;
            let expected = base_span_metadata_commitment(
                rank_inits,
                alloc_name,
                actual_offset,
                span.byte_length,
            )
            .map_err(|err| {
                Error::admission(
                    AdmissionError::Invalid,
                    format!("adapter '{adapter_id}' base span verification failed: {err}"),
                )
            })?;
            if expected.as_slice() != span.base_payload_sha256.as_slice() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "adapter '{adapter_id}' base weight metadata commitment mismatch at [0x{va_start:x}..0x{va_end:x}) in base allocation {alloc_name:?}+0x{actual_offset:x} ({} bytes)",
                        span.byte_length
                    ),
                ));
            }
            raw_base_va_spans.push((va_start, va_end));
        }
        Ok(merge_va_ranges(raw_base_va_spans))
    }

    fn upgrade_ranks(&self) -> Result<Vec<Arc<Mutex<RankVmmState>>>> {
        let mut upgraded = Vec::with_capacity(self.ranks.len());
        for rank in &self.ranks {
            upgraded.push(rank.upgrade().ok_or_else(|| {
                Error::execution(
                    ExecutionError::Drain,
                    "base model GPU owner has been torn down",
                )
            })?);
        }
        Ok(upgraded)
    }

    /// Scan every configured root in `self.adapter_roots` (in priority order) for candidate
    /// adapter core directories.
    fn candidate_entries(&self) -> Vec<(Option<String>, PathBuf)> {
        let mut results = Vec::new();
        for root in &self.adapter_roots {
            collect_candidate_entries_for_root(root, &mut results);
        }
        results
    }

    /// Verify Ed25519 signature + structural metadata of one adapter core candidate without
    /// reading base payload bytes from disk. Returns `None` when incompatible with this base
    /// model.
    fn inspect_candidate(
        &self,
        hint_id: Option<String>,
        path: PathBuf,
    ) -> Option<DiscoveredAdapter> {
        let verified = VerifiedCore::open_tensor_parallel(
            &path,
            &self.trust.publishers,
            self.base_tensor_parallel,
            None,
        )
        .ok()?;
        let publisher_namespace = verified.publisher().namespace.clone();
        if !self.trust.is_namespace_accepted(&publisher_namespace) {
            return None;
        }
        let authorized = verified
            .authorize_with_progress(&publisher_namespace, false, false, None)
            .ok()?;
        let AuthorizedKind::Payload(payload_core) = authorized.kind else {
            return None;
        };
        let verified_core = payload_core.source().verified();
        let core_body = verified_core.core();
        let adapter_info = core_body.adapter.as_ref()?;
        if adapter_info.base_model_identity != self.base_model_identity {
            return None;
        }
        let id = hint_id.unwrap_or_else(|| adapter_info.adapter_name.clone());
        let deployment = verified_core.deployment()?;
        if deployment.architecture.as_slice() != self.base_architecture.as_slice() {
            return None;
        }
        let ranks = verified_core.ranks();
        if self.local_rank_ordinals.is_empty() || ranks.len() < self.local_rank_ordinals.len() {
            return None;
        }
        // Verify base weight spans for each local TP rank against this loaded base core's signed
        // metadata so incompatible builds (e.g. BF16 vs MXFP8 sharing base_model_identity) are
        // filtered out on both single-host and multi-host TP deployments.
        for (local_idx, &global_rank) in self.local_rank_ordinals.iter().enumerate() {
            let rank_body = ranks.iter().find(|r| r.rank as usize == global_rank)?;
            let base_alloc_owned = self.base_allocations.get(local_idx)?;
            let base_allocs: Vec<(&str, u64, usize)> = base_alloc_owned
                .iter()
                .map(|(name, addr, nbytes)| (name.as_str(), *addr, *nbytes))
                .collect();
            self.verify_rank_base_spans(&id, local_idx, &rank_body.adapter_base_spans, &base_allocs)
                .ok()?;
        }
        let model_contract = deployment
            .contract
            .as_ref()
            .and_then(|c| c.model_contract.as_ref())?;
        if validate_contract_mode(model_contract).ok()? != ContractMode::Adapter {
            return None;
        }
        let core_id: [u8; 32] = core_body.core_id.as_slice().try_into().ok()?;
        let mut phases = Vec::new();
        for phase in PatchPhase::ALL {
            let expected_op = match phase {
                PatchPhase::Begin => super::protobuf::wire::GraphOperation::PatchBegin as i32,
                PatchPhase::Accumulate => {
                    super::protobuf::wire::GraphOperation::PatchAccumulate as i32
                }
                PatchPhase::Commit => super::protobuf::wire::GraphOperation::PatchCommit as i32,
            };
            if model_contract.graphs.iter().any(|g| g.kind == expected_op) {
                phases.push(phase);
            }
        }
        if phases.is_empty() {
            return None;
        }
        let touched_bytes: u64 = ranks
            .iter()
            .flat_map(|r| &r.adapter_base_spans)
            .map(|s| s.byte_length)
            .sum();
        let weight_bytes: u64 = ranks
            .iter()
            .flat_map(|r| &r.allocations)
            .filter(|a| a.memory == super::protobuf::wire::Memory::Device as i32)
            .map(|a| a.nbytes)
            .sum();
        let default_scale = if adapter_info.default_scale == 0.0 {
            1.0
        } else {
            canonical_scale(adapter_info.default_scale)
        };
        Some(DiscoveredAdapter {
            id,
            adapter_name: adapter_info.adapter_name.clone(),
            core_id,
            base_model_identity: adapter_info.base_model_identity.clone(),
            default_scale,
            phases,
            touched_bytes,
            weight_bytes,
            path,
        })
    }

    fn discover_compatible(&self) -> Vec<DiscoveredAdapter> {
        let candidates = self.candidate_entries();
        let fingerprint: Vec<CandidateStamp> = candidates
            .iter()
            .map(|(hint_id, path)| candidate_stamp(hint_id.clone(), path.clone()))
            .collect();
        {
            let guard = self.discovery_cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cache) = guard.as_ref()
                && cache.fingerprint == fingerprint
            {
                return cache.discovered.clone();
            }
        }
        let mut seen_cores = HashSet::new();
        let mut seen_ids = HashSet::new();
        let mut out = Vec::new();
        for (hint_id, path) in candidates {
            if let Some(ref id) = hint_id
                && seen_ids.contains(id)
            {
                continue;
            }
            if let Some(item) = self.inspect_candidate(hint_id, path)
                && !seen_ids.contains(&item.id)
                && seen_cores.insert(item.core_id)
            {
                seen_ids.insert(item.id.clone());
                out.push(item);
            }
        }
        out.sort_by(|a, b| a.id.cmp(&b.id).then_with(|| a.core_id.cmp(&b.core_id)));
        let mut guard = self.discovery_cache.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(DiscoveryCache {
            fingerprint,
            discovered: out.clone(),
        });
        out
    }

    /// Open and fully verify on the CPU (signature + stored adapter payloads + base VA
    /// disjointness + signed base-span metadata commitment + graph node decoding) without issuing
    /// any CUDA driver calls, returning a `PreparedAdapter` whose CUDA modules load strictly
    /// after persistent workers are paused.
    fn verify_and_prepare_adapter(
        &self,
        info: &DiscoveredAdapter,
        rank_locks: &[Arc<Mutex<RankVmmState>>],
    ) -> Result<PreparedAdapter> {
        let verified = VerifiedCore::open_tensor_parallel(
            &info.path,
            &self.trust.publishers,
            self.base_tensor_parallel,
            None,
        )?;
        let publisher_namespace = verified.publisher().namespace.clone();
        if !self.trust.is_namespace_accepted(&publisher_namespace) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "adapter '{}' publisher '{}' is not trusted",
                    info.id, publisher_namespace
                ),
            ));
        }
        let authorized =
            verified.authorize_with_progress(&publisher_namespace, true, true, None)?;
        let AuthorizedKind::Payload(payload_core) = authorized.kind else {
            return Err(invalid("adapter core must use payload core format"));
        };
        let verified_core = payload_core.source().verified();
        let core_body = verified_core.core();
        let adapter_info = core_body
            .adapter
            .as_ref()
            .ok_or_else(|| invalid("core lacks adapter metadata"))?;
        if adapter_info.base_model_identity != self.base_model_identity {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "adapter '{}' targets model {:?}, not loaded model {:?}",
                    info.id, adapter_info.base_model_identity, self.base_model_identity
                ),
            ));
        }
        let deployment = verified_core
            .deployment()
            .ok_or_else(|| invalid("adapter core lacks selected deployment"))?;
        if deployment.architecture.as_slice() != self.base_architecture.as_slice() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "adapter '{}' targets architecture {:?}, not {:?}",
                    info.id, deployment.architecture, self.base_architecture
                ),
            ));
        }
        let rank_bodies = verified_core.ranks();
        if self.local_rank_ordinals.is_empty() {
            return Err(Error::admission(
                AdmissionError::Feature,
                "base model has no VMM-managed ranks for dynamic adapters",
            ));
        }
        if rank_bodies.len() < self.local_rank_ordinals.len() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "adapter '{}' rank count {} is smaller than local rank count {}",
                    info.id,
                    rank_bodies.len(),
                    self.local_rank_ordinals.len()
                ),
            ));
        }
        let mut selected_indices = Vec::with_capacity(self.local_rank_ordinals.len());
        for &global_rank in &self.local_rank_ordinals {
            let pos = rank_bodies
                .iter()
                .position(|r| r.rank as usize == global_rank)
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "adapter '{}' is missing rank {global_rank} required by this host",
                            info.id
                        ),
                    )
                })?;
            selected_indices.push(pos);
        }
        let model_contract = deployment
            .contract
            .as_ref()
            .and_then(|c| c.model_contract.as_ref())
            .ok_or_else(|| invalid("adapter core lacks model_contract"))?;
        if validate_contract_mode(model_contract)? != ContractMode::Adapter {
            return Err(invalid("adapter core does not declare ContractMode::Adapter"));
        }

        // Capture base spans and staging buffer name before consuming `payload_core`.
        let staging_buffer_name = adapter_info.staging_buffer.clone();
        let rank_base_spans: Vec<Vec<super::protobuf::wire::AdapterBaseSpan>> = selected_indices
            .iter()
            .map(|&idx| rank_bodies[idx].adapter_base_spans.clone())
            .collect();
        let model_graphs = model_contract.graphs.clone();

        let (source, mut all_rank_cores) = payload_core.into_parts();
        let retained_files = source.retained_files()?;
        let mut rank_core_slots: Vec<Option<super::format::Core>> =
            all_rank_cores.drain(..).map(Some).collect();
        let mut local_rank_cores = Vec::with_capacity(selected_indices.len());
        for idx in selected_indices {
            local_rank_cores.push(
                rank_core_slots[idx]
                    .take()
                    .ok_or_else(|| invalid("duplicate local rank ordinal in adapter controller"))?,
            );
        }

        let mut prepared_ranks = Vec::with_capacity(local_rank_cores.len());
        for (rank_idx, (rank_core, base_spans)) in
            local_rank_cores.into_iter().zip(rank_base_spans).enumerate()
        {
            let vmm = rank_locks[rank_idx].lock().unwrap_or_else(|e| e.into_inner());
            let view = vmm.adapter_view();
            if view.poisoned {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "cannot load adapter on a poisoned base rank",
                ));
            }
            // 1. Build sorted patchable base fixed-allocation table & forbidden VA intervals.
            let mut base_allocs: Vec<(&str, u64, usize)> = view
                .fixed_allocations
                .iter()
                .filter(|a| !a.pinned && a.nbytes > 0)
                .map(|a| (a.name.as_str(), a.address, a.nbytes))
                .collect();
            base_allocs.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            let mut forbidden_va: Vec<(u64, u64)> = view
                .fixed_allocations
                .iter()
                .filter_map(|a| a.address.checked_add(a.nbytes as u64).map(|e| (a.address, e)))
                .collect();
            if let Some(res_list) = self.base_reservations.get(rank_idx) {
                forbidden_va.extend(res_list.iter().copied());
            }

            // 2. Verify every AdapterBaseSpan matches the loaded base rank by GPU virtual address
            // containment and signed initializer metadata commitment (zero disk I/O).
            let base_va_spans =
                self.verify_rank_base_spans(&info.id, rank_idx, &base_spans, &base_allocs)?;

            // 3. Validate adapter allocations are fixed-VA Device allocations strictly disjoint
            // from every base-core fixed allocation and reservation.
            let mut adapter_allocs = Vec::with_capacity(rank_core.allocations.len());
            let mut alloc_bases: HashMap<String, u64> = HashMap::new();
            let mut ref_allocs: HashMap<String, ResolvedAllocation> = HashMap::new();
            // Include base fixed allocations in `ref_allocs` so graph relocations referencing
            // base weight allocations (if any) resolve cleanly.
            for base_alloc in view.fixed_allocations {
                ref_allocs.insert(
                    base_alloc.name.clone(),
                    ResolvedAllocation {
                        address: base_alloc.address,
                        nbytes: base_alloc.nbytes,
                        memory: Memory::Device,
                    },
                );
            }
            for alloc in &rank_core.allocations {
                if alloc.memory != Memory::Device {
                    return Err(invalid(format!(
                        "adapter allocation {:?} must use Memory::Device",
                        alloc.name
                    )));
                }
                let fixed_va = alloc.address.ok_or_else(|| {
                    invalid(format!(
                        "adapter allocation {:?} requires a fixed virtual address",
                        alloc.name
                    ))
                })?;
                let end_va = fixed_va
                    .checked_add(alloc.nbytes as u64)
                    .ok_or_else(|| invalid("adapter allocation VA overflow"))?;
                let res_gran = 1u64 << 30;
                let res_start = fixed_va & !(res_gran - 1);
                let res_end = end_va.div_ceil(res_gran).saturating_mul(res_gran);
                for &(forbid_start, forbid_end) in &forbidden_va {
                    if res_start < forbid_end && forbid_start < res_end {
                        return Err(Error::admission(
                            AdmissionError::Invalid,
                            format!(
                                "adapter '{}' allocation {:?} reservation [0x{res_start:x}..0x{res_end:x}) overlaps base allocation [0x{forbid_start:x}..0x{forbid_end:x})",
                                info.id, alloc.name
                            ),
                        ));
                    }
                }
                let has_payload = !alloc.data_spans.is_empty();
                let has_relocations = !alloc.relocations.is_empty();
                alloc_bases.insert(alloc.name.clone(), fixed_va);
                ref_allocs.insert(
                    alloc.name.clone(),
                    ResolvedAllocation {
                        address: fixed_va,
                        nbytes: alloc.nbytes,
                        memory: Memory::Device,
                    },
                );
                adapter_allocs.push(AdapterAllocationSpec {
                    name: alloc.name.clone(),
                    fixed_va,
                    nbytes: alloc.nbytes,
                    has_payload,
                    is_staging: false,
                    is_private: has_payload || has_relocations,
                });
            }

            // 4. Plan adapter device payload load + relocations.
            let mut device_plan = payload::collect_device_chunks_for_addresses(
                |name| alloc_bases[name],
                &source,
                &rank_core,
                rank_locks.len(),
                view.integrated,
            )?;
            device_plan.rebind_to_direct()?;
            let mut relocations = Vec::new();
            for alloc in &rank_core.allocations {
                let base_addr = alloc_bases[&alloc.name];
                for rel in &alloc.relocations {
                    let target = ref_allocs.get(&rel.target.allocation).ok_or_else(|| {
                        invalid(format!(
                            "adapter relocation references unknown allocation {:?}",
                            rel.target.allocation
                        ))
                    })?;
                    let target_address = target
                        .address
                        .checked_add(rel.target.offset as u64)
                        .ok_or_else(|| invalid("adapter relocation target overflow"))?;
                    let destination_address = base_addr
                        .checked_add(rel.offset as u64)
                        .ok_or_else(|| invalid("adapter relocation destination overflow"))?;
                    relocations.push(ResolvedDeviceRelocation {
                        destination_address,
                        target_address,
                        kind: rel.kind,
                    });
                }
            }

            let exec = rank_core
                .execution
                .as_ref()
                .ok_or_else(|| invalid("adapter rank lacks execution metadata"))?;

            // 5. Resolve and strictly confine optional `adapter_scale` scalar f32[1] input buffer
            // to an adapter-owned private allocation, rejecting base or staging allocations,
            // mismatched dtypes/shapes/bounds, or distinct `AdapterScale` bindings across graphs.
            let scale_address =
                resolve_adapter_scale_address(&model_graphs, &exec.buffers, &mut adapter_allocs)?;

            // 5b. Validate optional shared staging buffer binding when declared by `AdapterInfo`.
            let staging_buffer_name = staging_buffer_name.as_str();
            let mut has_staging_alloc = false;
            if !staging_buffer_name.is_empty() {
                let buf = exec
                    .buffers
                    .iter()
                    .find(|b| b.name == staging_buffer_name)
                    .ok_or_else(|| {
                        invalid(format!(
                            "adapter missing declared staging_buffer {staging_buffer_name:?}"
                        ))
                    })?;
                if buf.nbytes == 0 {
                    return Err(invalid("adapter staging_buffer must have positive byte length"));
                }
                let reference = buf
                    .reference
                    .as_ref()
                    .ok_or_else(|| invalid("adapter staging_buffer lacks allocation reference"))?;
                if reference.offset != 0 {
                    return Err(invalid(
                        "adapter staging_buffer must bind at offset 0 of a dedicated allocation",
                    ));
                }
                let spec = adapter_allocs
                    .iter_mut()
                    .find(|a| a.name == reference.allocation)
                    .ok_or_else(|| invalid("adapter staging_buffer references unknown allocation"))?;
                if spec.has_payload || spec.is_private {
                    return Err(invalid(
                        "adapter staging_buffer allocation must be zero-payload and separate from private adapter state",
                    ));
                }
                if (buf.nbytes as usize) > spec.nbytes {
                    return Err(invalid(
                        "adapter staging_buffer byte length exceeds its allocation",
                    ));
                }
                spec.is_staging = true;
                has_staging_alloc = true;
            }

            // 6. Map graph names to direct phases and per-target staged `(begin, accumulate, commit)`
            // bundles using `model_contract.graphs[*].patch_target`, eagerly validating every node.
            let graph_by_name: HashMap<&str, &Graph> = rank_core
                .graphs
                .iter()
                .map(|g| (g.name.as_str(), g))
                .collect();
            let target_by_graph: HashMap<&str, &str> = model_graphs
                .iter()
                .map(|g| (g.graph.as_str(), g.patch_target.as_str()))
                .collect();
            let mut direct_phases = HashMap::new();
            let mut staged_partial: BTreeMap<
                String,
                (
                    Option<PhaseGraphState>,
                    Option<PhaseGraphState>,
                    Option<PhaseGraphState>,
                ),
            > = BTreeMap::new();
            for exec_graph in &exec.graphs {
                let kind = GraphKind::try_from(exec_graph.kind.as_str())?;
                let phase = match kind {
                    GraphKind::PatchBegin => PatchPhase::Begin,
                    GraphKind::PatchAccumulate => PatchPhase::Accumulate,
                    GraphKind::PatchCommit => PatchPhase::Commit,
                    other => {
                        return Err(invalid(format!(
                            "unexpected non-patch graph kind {other:?} in adapter core"
                        )));
                    }
                };
                let header = graph_by_name.get(exec_graph.name.as_str()).ok_or_else(|| {
                    invalid(format!(
                        "adapter execution graph {:?} missing from rank graphs",
                        exec_graph.name
                    ))
                })?;
                let graph_bytes = source.read(&rank_core, &header.resource)?;
                // Eagerly decode and validate graph nodes before base weights are ever mutated.
                {
                    let mut records = payload::RecordReader::Borrowed {
                        bytes: &graph_bytes,
                        position: 0,
                    };
                    for _ in 0..header.node_count {
                        let node = super::protobuf::node(records.read()?)?;
                        rank_core.validate_node(&node)?;
                    }
                    for _ in 0..header.edge_count {
                        let _ = super::protobuf::edge(records.read()?)?;
                    }
                    records.finish()?;
                }
                let state = PhaseGraphState {
                    graph_header: (*header).clone(),
                    graph_bytes,
                    executable: None,
                };
                let patch_target = target_by_graph
                    .get(exec_graph.name.as_str())
                    .copied()
                    .unwrap_or("");
                if patch_target.is_empty() {
                    if direct_phases.insert(phase, state).is_some() {
                        return Err(invalid(format!(
                            "duplicate direct adapter graph for phase {}",
                            phase.as_str()
                        )));
                    }
                } else {
                    let entry = staged_partial
                        .entry(patch_target.to_string())
                        .or_insert((None, None, None));
                    let slot = match phase {
                        PatchPhase::Begin => &mut entry.0,
                        PatchPhase::Accumulate => &mut entry.1,
                        PatchPhase::Commit => &mut entry.2,
                    };
                    if slot.replace(state).is_some() {
                        return Err(invalid(format!(
                            "duplicate staged adapter graph for target {patch_target:?} phase {}",
                            phase.as_str()
                        )));
                    }
                }
            }
            let mut staged_targets = BTreeMap::new();
            for (target_key, (begin, accumulate, commit)) in staged_partial {
                let (Some(begin), Some(accumulate), Some(commit)) = (begin, accumulate, commit)
                else {
                    return Err(invalid(format!(
                        "staged adapter target {target_key:?} must declare PATCH_BEGIN, PATCH_ACCUMULATE, and PATCH_COMMIT"
                    )));
                };
                staged_targets.insert(
                    target_key,
                    StagedTargetGraphs {
                        begin,
                        accumulate,
                        commit,
                    },
                );
            }
            if !staged_targets.is_empty() && !has_staging_alloc {
                return Err(invalid(
                    "adapter core with staged targets requires a validated adapter.staging_buffer",
                ));
            }

            // Capture rank handles for paused CUDA module loading without binding any CUDA
            // context or issuing driver calls while persistent workers are still running.
            let driver = Arc::clone(view.driver);
            let context = view.context;
            let execution_context = view.execution_context;
            let device = view.device;
            let rank = view.rank;
            let host_vmm = view.host_vmm;
            let partition_cluster = view.compute_partition;
            drop(vmm);

            prepared_ranks.push(PreparedAdapterRank {
                rank_vmm: Arc::downgrade(&rank_locks[rank_idx]),
                driver,
                context,
                execution_context,
                device,
                rank,
                host_vmm,
                partition_cluster,
                rank_core,
                source_path: info.path.clone(),
                base_va_spans,
                allocations: adapter_allocs,
                reference_allocations: ref_allocs,
                device_plan,
                relocations,
                scale_address,
                direct_phases,
                staged_targets,
                retained_files: retained_files.clone(),
            });
        }

        Ok(PreparedAdapter {
            source,
            ranks: prepared_ranks,
        })
    }

    /// Execute the CUDA portion of an adapter cohort transition on a dedicated helper thread:
    /// pause persistent workers and async-transfer channels across all local ranks, load any cold
    /// adapter modules, restore dirty base weights, apply the target cohort's patch graphs (or
    /// roll back to clean base weights on recoverable error), and resume workers.
    fn apply_cohort_paused(
        state: &mut AdapterControllerState,
        rank_locks: &[Arc<Mutex<RankVmmState>>],
        target: &AdapterCohort,
        prepared_adapters: Vec<([u8; 32], PreparedAdapter)>,
        started: Instant,
    ) -> Result<AdapterSwitchOutcome> {
        // Pause persistent workers and async-transfer channels across every rank before any
        // `cuModuleLoadData`, `cuMemcpyHtoD_v2`, `cuCtxSynchronize`, in-place base weight reload,
        // or adapter VMM mapping runs. Any pause error fails closed (poisoning the controller and
        // marking undrained work on `ExecutionError::Drain`) matching VMM sleep/ballooning
        // invariants.
        for rank in rank_locks {
            let vmm = rank.lock().unwrap_or_else(|e| e.into_inner());
            if let Err(err) = vmm.pause_workers() {
                state.poisoned = true;
                if matches!(err, Error::Execution(ExecutionError::Drain(_))) {
                    state.undrained = true;
                }
                return Err(err);
            }
        }

        let resume_all_workers = |state: &mut AdapterControllerState| -> Result<()> {
            let mut first_err: Option<Error> = None;
            for rank in rank_locks {
                let vmm = rank.lock().unwrap_or_else(|e| e.into_inner());
                if let Err(err) = vmm.resume_workers() {
                    if matches!(err, Error::Execution(ExecutionError::Drain(_))) {
                        state.undrained = true;
                    }
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
            if let Some(err) = first_err {
                state.poisoned = true;
                return Err(err);
            }
            Ok(())
        };

        // Load cold adapter cubins and module globals strictly while persistent workers are paused
        // and BEFORE mutating base weights. Any partial modules unload while workers remain paused.
        if !prepared_adapters.is_empty() {
            let mut newly_loaded: Vec<([u8; 32], LoadedAdapter)> =
                Vec::with_capacity(prepared_adapters.len());
            for (core_id, prepared) in prepared_adapters {
                match prepared.load_modules_paused() {
                    Ok(loaded) => newly_loaded.push((core_id, loaded)),
                    Err(err) => {
                        drop(newly_loaded);
                        let _ = resume_all_workers(state);
                        return Err(err);
                    }
                }
            }
            for (core_id, loaded) in newly_loaded {
                state.loaded.insert(core_id, loaded);
            }
        }

        let mut restored_base = false;
        let mut reloaded_bytes = 0u64;
        let needs_restore = !state.active.is_base()
            || state
                .dirty_va_ranges
                .iter()
                .any(|slot| slot.as_ref().is_none_or(|ranges| !ranges.is_empty()));
        if needs_restore {
            for (rank_idx, rank) in rank_locks.iter().enumerate() {
                let mut vmm = rank.lock().unwrap_or_else(|e| e.into_inner());
                let dirty_slice = state
                    .dirty_va_ranges
                    .get(rank_idx)
                    .and_then(Option::as_deref);
                let reload_res = match vmm.reload_base_weights_in_place_paused(dirty_slice) {
                    Ok(bytes) => Ok(bytes),
                    Err(selective_err)
                        if dirty_slice.is_some()
                            && !matches!(
                                selective_err,
                                Error::Execution(
                                    ExecutionError::Drain(_) | ExecutionError::Driver(_)
                                )
                            ) =>
                    {
                        vmm.reload_base_weights_in_place_paused(None)
                    }
                    Err(err) => Err(err),
                };
                match reload_res {
                    Ok(bytes) => {
                        reloaded_bytes = reloaded_bytes.saturating_add(bytes);
                        if let Some(slot) = state.dirty_va_ranges.get_mut(rank_idx) {
                            *slot = Some(Vec::new());
                        }
                    }
                    Err(err) => {
                        state.poisoned = true;
                        if matches!(
                            err,
                            Error::Execution(ExecutionError::Drain(_) | ExecutionError::Driver(_))
                        ) {
                            state.undrained = true;
                        }
                        return Err(err);
                    }
                }
            }
            restored_base = true;
            state.active = AdapterCohort::base();
        }

        if target.is_base() {
            resume_all_workers(state)?;
            return Ok(AdapterSwitchOutcome {
                switched: true,
                restored_base,
                reloaded_bytes,
                phases_executed: 0,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            });
        }

        // Record the union of every target adapter's touched base VA spans BEFORE executing any
        // patch graph so an interrupted switch still tracks every byte that may have been written.
        for entry in target.entries() {
            let Some(adapter) = state.loaded.get(&entry.core_id) else {
                let _ = resume_all_workers(state);
                return Err(invalid(format!(
                    "loaded adapter '{}' missing from cache",
                    entry.id
                )));
            };
            for (rank_idx, rank) in adapter.ranks.iter().enumerate() {
                if let Some(Some(dirty)) = state.dirty_va_ranges.get_mut(rank_idx) {
                    union_va_ranges(dirty, &rank.base_va_spans);
                }
            }
        }

        struct TakenAdaptersGuard {
            items: Vec<([u8; 32], LoadedAdapter)>,
            armed: bool,
        }
        impl Drop for TakenAdaptersGuard {
            fn drop(&mut self) {
                if self.armed {
                    for (_, adapter) in &mut self.items {
                        for rank in &mut adapter.ranks {
                            rank.undrained = true;
                        }
                    }
                }
            }
        }

        let mut phases_executed = 0usize;
        let apply_result: Result<()> = (|| {
            // Pull cohort adapters temporarily out of `state.loaded` so we can mutably borrow all
            // cohort adapters simultaneously on each rank, then unconditionally re-insert. If a
            // panic unwinds during execution, `TakenAdaptersGuard` marks every rank `undrained`
            // before dropping so `LoadedAdapterRank::drop` skips CUDA destroys and unloads.
            let core_ids: Vec<[u8; 32]> = target.entries().iter().map(|e| e.core_id).collect();
            let scales: Vec<f32> = target.entries().iter().map(|e| e.scale).collect();
            let mut taken = TakenAdaptersGuard {
                items: Vec::with_capacity(core_ids.len()),
                armed: true,
            };
            for (entry, &core_id) in target.entries().iter().zip(core_ids.iter()) {
                let adapter = state.loaded.remove(&core_id).ok_or_else(|| {
                    invalid(format!("loaded adapter '{}' missing from cache", entry.id))
                })?;
                taken.items.push((core_id, adapter));
            }
            let exec_res: Result<()> = (|| {
                let rank_count = rank_locks.len();
                for rank_idx in 0..rank_count {
                    let mut rank_muts: Vec<&mut LoadedAdapterRank> = taken
                        .items
                        .iter_mut()
                        .map(|(_, adapter)| &mut adapter.ranks[rank_idx])
                        .collect();
                    phases_executed += execute_cohort_rank(&mut rank_muts, &scales)?;
                }
                Ok(())
            })();
            taken.armed = false;
            for (core_id, adapter) in taken.items.drain(..) {
                state.loaded.insert(core_id, adapter);
            }
            exec_res
        })();

        match apply_result {
            Ok(()) => {
                state.active = target.clone();
                resume_all_workers(state)?;
                Ok(AdapterSwitchOutcome {
                    switched: true,
                    restored_base,
                    reloaded_bytes,
                    phases_executed,
                    elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
                })
            }
            Err(err) => {
                let any_undrained = state
                    .loaded
                    .values()
                    .any(|a| a.ranks.iter().any(|r| r.undrained));
                if any_undrained {
                    state.undrained = true;
                    state.poisoned = true;
                    return Err(err);
                }
                // Fail closed: perform a full base-weight restore on unexpected patch execution
                // error so no out-of-span or partial write can survive.
                for (rank_idx, rank) in rank_locks.iter().enumerate() {
                    let mut vmm = rank.lock().unwrap_or_else(|e| e.into_inner());
                    if let Err(reload_err) = vmm.reload_base_weights_in_place_paused(None) {
                        state.poisoned = true;
                        if matches!(
                            reload_err,
                            Error::Execution(ExecutionError::Drain(_) | ExecutionError::Driver(_))
                        ) {
                            state.undrained = true;
                        }
                        return Err(err);
                    }
                    if let Some(slot) = state.dirty_va_ranges.get_mut(rank_idx) {
                        *slot = Some(Vec::new());
                    }
                }
                state.active = AdapterCohort::base();
                let _ = resume_all_workers(state);
                Err(err)
            }
        }
    }
}

impl LoadedAdapterRank {
    /// Lazily instantiate one cached `PhaseGraphState` on `execution_context` while this rank's
    /// VMM allocations are mapped, returning its `CUgraphExec` handle.
    #[allow(clippy::too_many_arguments)]
    unsafe fn ensure_executable(
        driver: &Driver,
        execution_context: Handle,
        device: i32,
        rank: usize,
        functions: &HashMap<usize, Handle>,
        function_symbols: &HashMap<usize, String>,
        reference_allocations: &HashMap<String, ResolvedAllocation>,
        partition_cluster: Option<PartitionClusterContext>,
        host_vmm: bool,
        phase_state: &mut PhaseGraphState,
    ) -> Result<Handle> {
        if let Some(handle) = phase_state.executable {
            return Ok(handle);
        }
        let handle = unsafe {
            super::instantiate_adapter_graph(
                driver,
                execution_context,
                device,
                rank,
                &phase_state.graph_header,
                &phase_state.graph_bytes,
                functions,
                function_symbols,
                reference_allocations,
                partition_cluster,
                host_vmm,
            )?
        };
        phase_state.executable = Some(handle);
        Ok(handle)
    }

    unsafe fn ensure_direct_executable(&mut self, phase: PatchPhase) -> Result<Option<Handle>> {
        let Some(phase_state) = self.direct_phases.get_mut(&phase) else {
            return Ok(None);
        };
        let handle = unsafe {
            Self::ensure_executable(
                &self.driver,
                self.execution_context,
                self.device,
                self.rank,
                &self.functions,
                &self.function_symbols,
                &self.reference_allocations,
                self.partition_cluster,
                self.host_vmm,
                phase_state,
            )?
        };
        Ok(Some(handle))
    }

    unsafe fn ensure_staged_executable(
        &mut self,
        target_key: &str,
        phase: PatchPhase,
    ) -> Result<Handle> {
        let target = self.staged_targets.get_mut(target_key).ok_or_else(|| {
            invalid(format!("adapter missing staged target {target_key:?}"))
        })?;
        unsafe {
            Self::ensure_executable(
                &self.driver,
                self.execution_context,
                self.device,
                self.rank,
                &self.functions,
                &self.function_symbols,
                &self.reference_allocations,
                self.partition_cluster,
                self.host_vmm,
                target.phase_mut(phase),
            )
        }
    }
}

/// Execute all direct and staged per-target patch graphs for one cohort on rank `rank_idx`.
///
/// Single-owner staged targets (all targets when `K == 1`) execute `BEGIN -> ACCUMULATE -> COMMIT`
/// back-to-back per adapter with zero intermediate VMM remaps or stream synchronizations.
/// Multi-owner staged targets (`>= 2` adapters touching the same target) invert the loop per
/// affected target over one VMM-shared physical `adapter_staging` allocation so every quantized
/// weight tensor is dequantized once, accumulated across all adapters in FP32, and requantized once.
fn execute_cohort_rank(
    ranks: &mut [&mut LoadedAdapterRank],
    scales: &[f32],
) -> Result<usize> {
    if ranks.is_empty() {
        return Ok(0);
    }
    let driver = ranks[0].driver.clone();
    let rank_refs: Vec<&LoadedAdapterRank> = ranks.iter().map(|r| &**r).collect();

    // Collect every staged target key and the ordered list of touching adapter indices.
    let mut target_owners: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (adapter_idx, rank) in rank_refs.iter().enumerate() {
        for target_key in rank.staged_targets.keys() {
            target_owners
                .entry(target_key.clone())
                .or_default()
                .push(adapter_idx);
        }
    }
    let mut single_owner_by_adapter: Vec<Vec<String>> = vec![Vec::new(); ranks.len()];
    let mut multi_owner_targets: Vec<(String, Vec<usize>)> = Vec::new();
    for (target_key, owners) in target_owners {
        if owners.len() == 1 {
            single_owner_by_adapter[owners[0]].push(target_key);
        } else {
            multi_owner_targets.push((target_key, owners));
        }
    }

    let mut phases_executed = 0usize;
    let mut prepare_undrained = false;
    let mut session = match unsafe {
        CohortRankSession::prepare(&driver, &rank_refs, scales, &mut prepare_undrained)
    } {
        Ok(session) => session,
        Err(err) => {
            if prepare_undrained {
                for rank in ranks.iter_mut() {
                    rank.undrained = true;
                }
            }
            return Err(err);
        }
    };
    drop(rank_refs);

    let run_result: Result<()> = (|| unsafe {
        // 1. Direct (untargeted) phases (for example unquantized BF16/FP16/FP32 layers).
        for phase in PatchPhase::ALL {
            for (adapter_idx, rank) in ranks.iter_mut().enumerate() {
                if !rank.direct_phases.contains_key(&phase) {
                    continue;
                }
                session.switch_to(adapter_idx)?;
                if let Some(exec) = rank.ensure_direct_executable(phase)? {
                    session.launch_graph(exec)?;
                    phases_executed += 1;
                }
            }
        }

        // 2. Single-owner staged targets grouped by adapter: map once, run BEGIN->ACC->COMMIT
        // back-to-back with zero intermediate VMM remaps or stream synchronizations.
        for (adapter_idx, targets) in single_owner_by_adapter.iter().enumerate() {
            if targets.is_empty() {
                continue;
            }
            session.switch_to(adapter_idx)?;
            for target_key in targets {
                for phase in PatchPhase::ALL {
                    let exec = ranks[adapter_idx].ensure_staged_executable(target_key, phase)?;
                    session.launch_graph(exec)?;
                    phases_executed += 1;
                }
            }
        }

        // 3. Multi-owner staged targets (inverted loop): dequantize once into the shared physical
        // staging buffer, accumulate every touching adapter in FP32, and requantize once.
        for (target_key, owners) in &multi_owner_targets {
            // If one of the touching adapters is already mapped, run it first to save one VMM swap
            // while remaining 100% deterministic because `AdapterCohort` and targets are canonical.
            let mut ordered: Vec<usize> = Vec::with_capacity(owners.len());
            if let Some(active) = session.active_adapter
                && owners.contains(&active)
            {
                ordered.push(active);
                for &idx in owners {
                    if idx != active {
                        ordered.push(idx);
                    }
                }
            } else {
                ordered.extend_from_slice(owners);
            }

            let last_pos = ordered.len() - 1;
            for (pos, &adapter_idx) in ordered.iter().enumerate() {
                session.switch_to(adapter_idx)?;
                if pos == 0 {
                    let exec_begin = ranks[adapter_idx]
                        .ensure_staged_executable(target_key, PatchPhase::Begin)?;
                    session.launch_graph(exec_begin)?;
                    phases_executed += 1;
                }
                let exec_acc = ranks[adapter_idx]
                    .ensure_staged_executable(target_key, PatchPhase::Accumulate)?;
                session.launch_graph(exec_acc)?;
                phases_executed += 1;
                if pos == last_pos {
                    let exec_commit = ranks[adapter_idx]
                        .ensure_staged_executable(target_key, PatchPhase::Commit)?;
                    session.launch_graph(exec_commit)?;
                    phases_executed += 1;
                }
            }
        }

        Ok(())
    })();

    match run_result {
        Ok(()) => {
            if let Err(err) = unsafe { session.finish() } {
                for rank in ranks.iter_mut() {
                    rank.undrained = true;
                }
                return Err(err);
            }
            Ok(phases_executed)
        }
        Err(err) => {
            // Drop `session` (which attempts an emergency stream drain before freeing handles).
            let mut session = session;
            if session.undrained {
                for rank in ranks.iter_mut() {
                    rank.undrained = true;
                }
            } else {
                // Attempt explicit drain before drop so we know whether handles stayed live.
                unsafe {
                    if !session.stream.is_null()
                        && ((driver.context_set)(session.execution_context) != 0
                            || (driver.stream_sync)(session.stream) != 0)
                    {
                        session.undrained = true;
                        for rank in ranks.iter_mut() {
                            rank.undrained = true;
                        }
                    }
                }
            }
            drop(session);
            Err(err)
        }
    }
}

impl AdapterController for NativeAdapterController {
    fn list_adapters(&self) -> Result<Vec<AdapterDescriptor>> {
        let discovered = self.discover_compatible();
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let active_scales: HashMap<[u8; 32], f32> = state
            .active
            .entries()
            .iter()
            .map(|e| (e.core_id, e.scale))
            .collect();
        Ok(discovered
            .into_iter()
            .map(|item| {
                let active_scale = active_scales.get(&item.core_id).copied();
                let core_id_hex: String = item.core_id.iter().map(|b| format!("{b:02x}")).collect();
                AdapterDescriptor {
                    id: item.id,
                    adapter_name: item.adapter_name,
                    core_id: core_id_hex,
                    base_model_identity: item.base_model_identity,
                    default_scale: item.default_scale,
                    phases: item
                        .phases
                        .iter()
                        .map(|p| p.as_str().to_string())
                        .collect(),
                    touched_bytes: item.touched_bytes,
                    weight_bytes: item.weight_bytes,
                    loaded: state.loaded.contains_key(&item.core_id),
                    active: active_scale.is_some(),
                    active_scale,
                }
            })
            .collect())
    }

    fn resolve_cohort(&self, requested: &[AdapterSpec]) -> Result<AdapterCohort> {
        if requested.is_empty() {
            return Ok(AdapterCohort::base());
        }
        let discovered = self.discover_compatible();
        let mut resolved = Vec::with_capacity(requested.len());
        for spec in requested {
            if spec.id.trim().is_empty() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    "adapter id must be non-empty",
                ));
            }
            let found = discovered.iter().find(|item| {
                let hex: String = item.core_id.iter().map(|b| format!("{b:02x}")).collect();
                item.id == spec.id || item.adapter_name == spec.id || hex == spec.id
            });
            let Some(item) = found else {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "adapter '{}' not found or incompatible with loaded model '{}'",
                        spec.id, self.base_model_identity
                    ),
                ));
            };
            let scale = spec.scale.unwrap_or(item.default_scale);
            if !scale.is_finite() {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!("adapter '{}' scale must be a finite float", spec.id),
                ));
            }
            resolved.push(ResolvedAdapter {
                id: item.id.clone(),
                adapter_name: item.adapter_name.clone(),
                core_id: item.core_id,
                scale,
            });
        }
        AdapterCohort::from_resolved(resolved)
    }

    fn active_cohort(&self) -> AdapterCohort {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .active
            .clone()
    }

    fn apply_cohort(&self, target: &AdapterCohort) -> Result<AdapterSwitchOutcome> {
        let started = Instant::now();
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.poisoned {
            return Err(Error::execution(
                ExecutionError::Drain,
                "adapter controller is poisoned after an unrecoverable weight-patch failure",
            ));
        }
        if &state.active == target {
            return Ok(AdapterSwitchOutcome {
                switched: false,
                restored_base: false,
                reloaded_bytes: 0,
                phases_executed: 0,
                elapsed_ms: 0.0,
            });
        }

        let rank_locks = match self.upgrade_ranks() {
            Ok(locks) => locks,
            Err(err) => {
                state.poisoned = true;
                return Err(err);
            }
        };
        for rank in &rank_locks {
            let vmm = rank.lock().unwrap_or_else(|e| e.into_inner());
            let view = vmm.adapter_view();
            if view.poisoned {
                state.poisoned = true;
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "cannot switch adapters on a poisoned base rank",
                ));
            }
            if view.sleeping {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "cannot switch adapters while the model is sleeping",
                ));
            }
        }

        // Open and fully verify every cold target adapter on the CPU BEFORE spawning the CUDA
        // helper thread, pausing persistent workers, or mutating base weights so invalid adapters
        // reject cleanly without pausing workers or paying a reload cost.
        // Skip discovery completely when every target adapter is already loaded (warm switch).
        let mut prepared_adapters: Vec<([u8; 32], PreparedAdapter)> = Vec::new();
        if !target.is_base()
            && target
                .entries()
                .iter()
                .any(|entry| !state.loaded.contains_key(&entry.core_id))
        {
            let discovered = self.discover_compatible();
            let by_core_id: BTreeMap<[u8; 32], &DiscoveredAdapter> =
                discovered.iter().map(|d| (d.core_id, d)).collect();
            for entry in target.entries() {
                if state.loaded.contains_key(&entry.core_id) {
                    continue;
                }
                let info = by_core_id.get(&entry.core_id).copied().ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("adapter '{}' is no longer present in cache", entry.id),
                    )
                })?;
                let prepared = self.verify_and_prepare_adapter(info, &rank_locks)?;
                prepared_adapters.push((entry.core_id, prepared));
            }
        }

        // Run all CUDA work on a dedicated scoped thread so the calling serving thread's bound
        // CUDA context (primary or Green Context on rank 0) is never clobbered across single-host
        // multi-rank TP or Green Context switches.
        enum ScopedOutcome<T> {
            Completed(Result<T>),
            Panicked,
        }
        let scoped = std::thread::scope(|scope| {
            let state_ref: &mut AdapterControllerState = &mut state;
            let rank_locks_ref: &[Arc<Mutex<RankVmmState>>] = &rank_locks;
            let handle = std::thread::Builder::new()
                .name("flare-adapter-cuda".into())
                .spawn_scoped(scope, move || {
                    Self::apply_cohort_paused(
                        state_ref,
                        rank_locks_ref,
                        target,
                        prepared_adapters,
                        started,
                    )
                });
            match handle {
                Ok(handle) => match handle.join() {
                    Ok(res) => ScopedOutcome::Completed(res),
                    Err(_) => ScopedOutcome::Panicked,
                },
                Err(err) => ScopedOutcome::Completed(Err(Error::execution(
                    ExecutionError::Worker,
                    format!("failed to spawn adapter CUDA helper thread: {err}"),
                ))),
            }
        });
        match scoped {
            ScopedOutcome::Completed(res) => res,
            ScopedOutcome::Panicked => {
                state.poisoned = true;
                state.undrained = true;
                state.mark_all_loaded_undrained();
                Err(Error::execution(
                    ExecutionError::Worker,
                    "adapter CUDA helper thread panicked",
                ))
            }
        }
    }

    fn note_base_weights_restored(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.active = AdapterCohort::base();
        for slot in &mut state.dirty_va_ranges {
            *slot = Some(Vec::new());
        }
    }

    fn has_undrained_work(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .undrained
    }

    fn is_poisoned(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .poisoned
    }
}

/// Validate and resolve the optional `ValueSource::AdapterScale` buffer across all patch graphs.
///
/// Enforces that every `AdapterScale` input targets one scalar `float32` `[1]` (4-byte) buffer
/// confined strictly within an adapter-owned non-staging allocation, and marks that allocation
/// private so its uploaded scalar stays resident across cohort remaps.
fn resolve_adapter_scale_address(
    model_graphs: &[super::protobuf::wire::GraphContract],
    exec_buffers: &[super::protobuf::wire::Buffer],
    adapter_allocs: &mut [AdapterAllocationSpec],
) -> Result<Option<u64>> {
    let mut scale_buffer_name: Option<&str> = None;
    for graph in model_graphs {
        for binding in &graph.inputs {
            if binding.source != super::protobuf::wire::ValueSource::AdapterScale as i32 {
                continue;
            }
            if binding.indexing != super::protobuf::wire::InputIndexing::Scalar as i32
                || binding.value_offset != 0
                || binding.padding != 0
                || !binding.tensor.is_empty()
                || !binding.parameter.is_empty()
            {
                return Err(invalid(
                    "adapter_scale requires a scalar binding with zero offset, zero padding, and no tensor or parameter name",
                ));
            }
            if binding.buffer.is_empty() {
                return Err(invalid("adapter_scale binding requires a non-empty buffer name"));
            }
            if let Some(prev) = scale_buffer_name {
                if prev != binding.buffer.as_str() {
                    return Err(invalid(format!(
                        "adapter graphs declare distinct adapter_scale buffers {prev:?} and {:?}",
                        binding.buffer
                    )));
                }
            } else {
                scale_buffer_name = Some(binding.buffer.as_str());
            }
        }
    }
    let Some(buf_name) = scale_buffer_name else {
        return Ok(None);
    };
    let buf = exec_buffers
        .iter()
        .find(|b| b.name == buf_name)
        .ok_or_else(|| invalid(format!("adapter missing buffer {buf_name:?}")))?;
    if buf.dtype != "float32" || buf.nbytes != 4 || buf.shape.as_slice() != [1] {
        return Err(invalid(format!(
            "adapter_scale buffer {buf_name:?} must be float32[1] (4 bytes), got dtype={:?} nbytes={} shape={:?}",
            buf.dtype, buf.nbytes, buf.shape
        )));
    }
    let reference = buf
        .reference
        .as_ref()
        .ok_or_else(|| invalid("adapter_scale buffer lacks allocation reference"))?;
    let spec = adapter_allocs
        .iter_mut()
        .find(|a| a.name == reference.allocation)
        .ok_or_else(|| {
            invalid(format!(
                "adapter_scale references non-adapter or unknown allocation {:?}",
                reference.allocation
            ))
        })?;
    if spec.is_staging {
        return Err(invalid(
            "adapter_scale cannot reside inside the shared staging allocation",
        ));
    }
    let end_off = reference
        .offset
        .checked_add(4)
        .ok_or_else(|| invalid("adapter_scale offset overflow"))?;
    if end_off > spec.nbytes as u64 {
        return Err(invalid(format!(
            "adapter_scale slice [{}..{}) exceeds adapter allocation {:?} ({} bytes)",
            reference.offset, end_off, spec.name, spec.nbytes
        )));
    }
    let addr = spec
        .fixed_va
        .checked_add(reference.offset)
        .ok_or_else(|| invalid("adapter_scale address overflow"))?;
    addr.checked_add(4)
        .ok_or_else(|| invalid("adapter_scale address end overflow"))?;
    spec.is_private = true;
    Ok(Some(addr))
}

fn is_safe_ref_component(name: &str) -> bool {
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains('\0') {
        return false;
    }
    let mut components = Path::new(name).components();
    matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None)
    )
}

/// Deduplicate adapter search roots while preserving priority order, matching by canonical path
/// when resolvable and falling back to the raw path.
fn deduplicate_adapter_roots(roots: Vec<PathBuf>) -> Vec<PathBuf> {
    let mut seen: HashSet<PathBuf> = HashSet::new();
    let mut out = Vec::with_capacity(roots.len());
    for root in roots {
        let key = fs::canonicalize(&root).unwrap_or_else(|_| root.clone());
        if seen.insert(key) {
            out.push(root);
        }
    }
    out
}

/// Collect candidate `(optional_id_hint, core_dir)` entries under one adapter search root.
///
/// Supports four directory layouts:
/// 1. Single adapter core directory (`<root>/model.safetensors`).
/// 2. Flat collection (`<root>/<name>/model.safetensors`).
/// 3. Managed cache layout (`<root>/<key>/<entry>/model.safetensors` with `<root>/refs/<key>`),
///    emitting `refs/<key>` first and remaining builds newest-first under `Some(decoded_key)`.
/// 4. Grouped unmanaged layout (`<root>/<group>/<name>/model.safetensors` without `refs/`),
///    emitting `None` so each adapter's signed `AdapterInfo.adapter_name` supplies its ID.
fn collect_candidate_entries_for_root(root: &Path, results: &mut Vec<(Option<String>, PathBuf)>) {
    if !root.is_dir() {
        return;
    }
    if root.join("model.safetensors").is_file() {
        results.push((None, root.to_path_buf()));
        return;
    }
    let refs_dir = root.join("refs");
    let has_refs_dir = refs_dir.is_dir();
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    let mut sorted: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.is_dir())
        .collect();
    sorted.sort();
    for dir in sorted {
        let Some(name) = dir.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name == "refs" || name.starts_with('.') {
            continue;
        }
        if dir.join("model.safetensors").is_file() {
            let id = cache::model_identity(name).unwrap_or_else(|_| name.to_string());
            results.push((Some(id), dir));
            continue;
        }
        let decoded_id = cache::model_identity(name).unwrap_or_else(|_| name.to_string());
        let preferred = if has_refs_dir {
            fs::read_to_string(refs_dir.join(name))
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| is_safe_ref_component(s))
                .map(|entry_name| dir.join(entry_name))
                .filter(|p| p.join("model.safetensors").is_file())
        } else {
            None
        };
        if let Some(ref pref_path) = preferred {
            results.push((Some(decoded_id.clone()), pref_path.clone()));
        }
        let Ok(children) = fs::read_dir(&dir) else {
            continue;
        };
        let mut subdirs: Vec<PathBuf> = children
            .filter_map(|e| e.ok().map(|entry| entry.path()))
            .filter(|p| {
                p.is_dir()
                    && p.join("model.safetensors").is_file()
                    && preferred.as_ref().is_none_or(|pref| pref != p)
            })
            .collect();
        subdirs.sort();
        let nested_hint = has_refs_dir.then_some(decoded_id);
        for candidate in subdirs.into_iter().rev() {
            results.push((nested_hint.clone(), candidate));
        }
    }
}

/// Partition a cohort's requested positive mapped sizes into contiguous handle chunk lengths so
/// every requested prefix `[0, size)` is covered by exact full-handle `cuMemMap` calls while the
/// total physical bytes allocated equals `max(requested)`.
fn partition_shared_handle_sizes(requested: &[usize]) -> Vec<usize> {
    let mut boundaries: Vec<usize> = requested.iter().copied().filter(|&s| s > 0).collect();
    boundaries.sort_unstable();
    boundaries.dedup();
    let mut chunks = Vec::with_capacity(boundaries.len());
    let mut prev = 0usize;
    for end in boundaries {
        chunks.push(end - prev);
        prev = end;
    }
    chunks
}

/// Append contiguous full-handle `(va, chunk_len, handle)` mappings covering `[fixed_va, fixed_va + mapped_len)`.
fn append_chunked_mappings(
    fixed_va: u64,
    mapped_len: usize,
    chunks: &[(usize, u64)],
    out: &mut Vec<(u64, usize, u64)>,
) -> Result<()> {
    let mut covered = 0usize;
    for &(chunk_len, handle) in chunks {
        if covered == mapped_len {
            return Ok(());
        }
        let next = covered
            .checked_add(chunk_len)
            .ok_or_else(|| invalid("adapter shared handle chunk size overflow"))?;
        if next > mapped_len {
            return Err(invalid(format!(
                "adapter shared mapping size {mapped_len} does not align with partitioned handle boundary {next}"
            )));
        }
        let va = fixed_va
            .checked_add(covered as u64)
            .ok_or_else(|| invalid("adapter shared mapping VA overflow"))?;
        out.push((va, chunk_len, handle));
        covered = next;
    }
    if covered != mapped_len {
        return Err(invalid(format!(
            "adapter shared mapping size {mapped_len} exceeds allocated shared handles ({covered})"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_handle_partitioning_covers_heterogeneous_sizes_with_full_handles() {
        assert_eq!(partition_shared_handle_sizes(&[]), Vec::<usize>::new());
        assert_eq!(
            partition_shared_handle_sizes(&[384 << 20, 384 << 20]),
            vec![384 << 20]
        );
        let sizes = [256 << 20, 384 << 20, 64 << 20, 256 << 20];
        let chunk_lens = partition_shared_handle_sizes(&sizes);
        assert_eq!(chunk_lens, vec![64 << 20, 192 << 20, 128 << 20]);
        assert_eq!(chunk_lens.iter().sum::<usize>(), 384 << 20);

        let chunks: Vec<(usize, u64)> = chunk_lens
            .iter()
            .enumerate()
            .map(|(i, &len)| (len, (i + 1) as u64))
            .collect();
        let va = 0xA00_0000_0000u64;

        let mut small = Vec::new();
        append_chunked_mappings(va, 64 << 20, &chunks, &mut small).unwrap();
        assert_eq!(small, vec![(va, 64 << 20, 1)]);

        let mut mid = Vec::new();
        append_chunked_mappings(va, 256 << 20, &chunks, &mut mid).unwrap();
        assert_eq!(
            mid,
            vec![(va, 64 << 20, 1), (va + (64 << 20), 192 << 20, 2)]
        );

        let mut large = Vec::new();
        append_chunked_mappings(va, 384 << 20, &chunks, &mut large).unwrap();
        assert_eq!(
            large,
            vec![
                (va, 64 << 20, 1),
                (va + (64 << 20), 192 << 20, 2),
                (va + (256 << 20), 128 << 20, 3),
            ]
        );
        // Unaligned size fails closed.
        let mut bad = Vec::new();
        assert!(append_chunked_mappings(va, 128 << 20, &chunks, &mut bad).is_err());
    }

    #[test]
    fn candidate_collection_supports_single_flat_managed_and_grouped_roots() {
        struct TempRoot(PathBuf);
        impl Drop for TempRoot {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let unique = format!(
            "flare-adapter-roots-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root_path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&root_path).unwrap();
        let tmp = TempRoot(root_path);
        let touch_core = |dir: &Path| {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("model.safetensors"), b"stub").unwrap();
        };

        // 1. Single adapter core directory.
        let single = tmp.0.join("single_core");
        touch_core(&single);
        let mut out = Vec::new();
        collect_candidate_entries_for_root(&single, &mut out);
        assert_eq!(out, vec![(None, single.clone())]);

        // 2. Flat collection directory.
        let flat = tmp.0.join("flat");
        touch_core(&flat.join("alpha"));
        touch_core(&flat.join("beta"));
        out.clear();
        collect_candidate_entries_for_root(&flat, &mut out);
        assert_eq!(
            out,
            vec![
                (Some("alpha".into()), flat.join("alpha")),
                (Some("beta".into()), flat.join("beta")),
            ]
        );

        // 3. Managed cache directory with `refs/` selects preferred ref first, then remaining newest-first.
        let managed = tmp.0.join("managed");
        touch_core(&managed.join("style-a/gb202-tp1-20260101"));
        touch_core(&managed.join("style-a/gb202-tp1-20260102"));
        fs::create_dir_all(managed.join("refs")).unwrap();
        fs::write(managed.join("refs/style-a"), "gb202-tp1-20260101\n").unwrap();
        out.clear();
        collect_candidate_entries_for_root(&managed, &mut out);
        assert_eq!(
            out,
            vec![
                (
                    Some("style-a".into()),
                    managed.join("style-a/gb202-tp1-20260101")
                ),
                (
                    Some("style-a".into()),
                    managed.join("style-a/gb202-tp1-20260102")
                ),
            ]
        );

        // 4. Grouped unmanaged directory (e.g. `extra_adapters/group_a/<adapter>`) leaves hint
        // None so each adapter resolves its own signed `adapter_name` instead of collapsing onto
        // `group_a`.
        let grouped = tmp.0.join("grouped");
        touch_core(&grouped.join("group_a/lora_a"));
        touch_core(&grouped.join("group_a/lora_b"));
        out.clear();
        collect_candidate_entries_for_root(&grouped, &mut out);
        assert_eq!(
            out,
            vec![
                (None, grouped.join("group_a/lora_b")),
                (None, grouped.join("group_a/lora_a")),
            ]
        );

        // 5. Deduplication preserves priority order across canonical aliases.
        let deduped = deduplicate_adapter_roots(vec![
            flat.clone(),
            managed.clone(),
            flat.join("."),
        ]);
        assert_eq!(deduped, vec![flat, managed]);
    }

    #[test]
    fn candidate_collection_rejects_unsafe_ref_traversal() {
        struct TempRoot(PathBuf);
        impl Drop for TempRoot {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let unique = format!(
            "flare-adapter-ref-traversal-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root_path = std::env::temp_dir().join(unique);
        fs::create_dir_all(&root_path).unwrap();
        let tmp = TempRoot(root_path);
        let touch_core = |dir: &Path| {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("model.safetensors"), b"stub").unwrap();
        };

        let managed = tmp.0.join("managed");
        let escape_core = tmp.0.join("escaped");
        touch_core(&escape_core);
        touch_core(&managed.join("style-a/valid-build"));
        fs::create_dir_all(managed.join("refs")).unwrap();

        for unsafe_ref in [
            "../../escaped",
            "../escaped",
            "a/b",
            "a\\b",
            ".",
            "..",
            "/tmp/escaped",
        ] {
            assert!(!is_safe_ref_component(unsafe_ref), "must reject {unsafe_ref:?}");
            fs::write(managed.join("refs/style-a"), format!("{unsafe_ref}\n")).unwrap();
            let mut out = Vec::new();
            collect_candidate_entries_for_root(&managed, &mut out);
            assert_eq!(
                out,
                vec![(Some("style-a".into()), managed.join("style-a/valid-build"))],
                "unsafe ref {unsafe_ref:?} must not resolve outside entry directory"
            );
        }
        assert!(is_safe_ref_component("valid-build"));
    }

    #[test]
    fn resolve_adapter_scale_address_enforces_adapter_allocation_type_and_bounds() {
        use super::super::protobuf::wire;

        let make_binding = |buf: &str| wire::ValueBinding {
            buffer: buf.to_string(),
            source: wire::ValueSource::AdapterScale as i32,
            indexing: wire::InputIndexing::Scalar as i32,
            value_offset: 0,
            padding: 0,
            tensor: String::new(),
            parameter: String::new(),
        };
        let make_graph = |name: &str, inputs: Vec<wire::ValueBinding>| wire::GraphContract {
            graph: name.to_string(),
            kind: wire::GraphOperation::PatchAccumulate as i32,
            inputs,
            ..Default::default()
        };
        let make_buf = |name: &str, dtype: &str, nbytes: u64, shape: Vec<u64>, alloc: &str, off: u64| {
            wire::Buffer {
                name: name.to_string(),
                nbytes,
                dtype: dtype.to_string(),
                shape,
                strides: vec![1],
                reference: Some(wire::Reference {
                    allocation: alloc.to_string(),
                    offset: off,
                }),
            }
        };
        let make_allocs = || {
            vec![
                AdapterAllocationSpec {
                    name: "adapter_state".into(),
                    fixed_va: 0xA00_0000_0000,
                    nbytes: 64,
                    has_payload: false,
                    is_staging: false,
                    is_private: false,
                },
                AdapterAllocationSpec {
                    name: "adapter_staging".into(),
                    fixed_va: 0xA00_1000_0000,
                    nbytes: 4096,
                    has_payload: false,
                    is_staging: true,
                    is_private: false,
                },
            ]
        };

        // 1. Valid multi-graph consistent scalar float32[1] binding inside adapter allocation.
        let graphs = vec![
            make_graph("g1", vec![make_binding("adapter_scale")]),
            make_graph("g2", vec![make_binding("adapter_scale")]),
        ];
        let bufs = vec![make_buf(
            "adapter_scale",
            "float32",
            4,
            vec![1],
            "adapter_state",
            16,
        )];
        let mut allocs = make_allocs();
        let addr = resolve_adapter_scale_address(&graphs, &bufs, &mut allocs).unwrap();
        assert_eq!(addr, Some(0xA00_0000_0010));
        assert!(allocs[0].is_private);

        // 2. Rejects base-core (non-adapter) allocation.
        let base_bufs = vec![make_buf("adapter_scale", "float32", 4, vec![1], "base_weights", 0)];
        let mut allocs = make_allocs();
        assert!(resolve_adapter_scale_address(&graphs, &base_bufs, &mut allocs).is_err());

        // 3. Rejects staging allocation.
        let staging_bufs = vec![make_buf("adapter_scale", "float32", 4, vec![1], "adapter_staging", 0)];
        let mut allocs = make_allocs();
        assert!(resolve_adapter_scale_address(&graphs, &staging_bufs, &mut allocs).is_err());

        // 4. Rejects wrong dtype, wrong nbytes, wrong shape, out-of-bounds offset, and overflow.
        for bad_buf in [
            make_buf("adapter_scale", "float16", 4, vec![1], "adapter_state", 0),
            make_buf("adapter_scale", "float32", 8, vec![1], "adapter_state", 0),
            make_buf("adapter_scale", "float32", 4, vec![2], "adapter_state", 0),
            make_buf("adapter_scale", "float32", 4, vec![1], "adapter_state", 61),
            make_buf("adapter_scale", "float32", 4, vec![1], "adapter_state", u64::MAX),
        ] {
            let mut allocs = make_allocs();
            assert!(resolve_adapter_scale_address(&graphs, &[bad_buf], &mut allocs).is_err());
        }

        // 5. Rejects distinct AdapterScale buffers across graphs.
        let conflict_graphs = vec![
            make_graph("g1", vec![make_binding("scale_a")]),
            make_graph("g2", vec![make_binding("scale_b")]),
        ];
        let mut allocs = make_allocs();
        assert!(resolve_adapter_scale_address(&conflict_graphs, &bufs, &mut allocs).is_err());

        // 6. Rejects non-scalar indexing or non-zero value_offset/padding.
        let mut bad_binding = make_binding("adapter_scale");
        bad_binding.value_offset = 1;
        let bad_graphs = vec![make_graph("g1", vec![bad_binding])];
        let mut allocs = make_allocs();
        assert!(resolve_adapter_scale_address(&bad_graphs, &bufs, &mut allocs).is_err());
    }

    #[test]
    fn loaded_adapter_rank_drop_guards_liveness_and_binds_contexts() {
        use std::ffi::c_int;
        use std::sync::Mutex as StdMutex;

        static EVENTS: StdMutex<Vec<(&'static str, usize, usize)>> = StdMutex::new(Vec::new());
        static CURRENT_CTX: StdMutex<usize> = StdMutex::new(0);

        unsafe extern "C" fn rec_ctx_get(out: *mut Handle) -> c_int {
            unsafe { *out = (*CURRENT_CTX.lock().unwrap()) as Handle };
            0
        }
        unsafe extern "C" fn rec_ctx_set(ctx: Handle) -> c_int {
            *CURRENT_CTX.lock().unwrap() = ctx as usize;
            EVENTS.lock().unwrap().push(("ctx_set", ctx as usize, 0));
            0
        }
        unsafe extern "C" fn rec_exec_destroy(exec: Handle) -> c_int {
            let ctx = *CURRENT_CTX.lock().unwrap();
            EVENTS
                .lock()
                .unwrap()
                .push(("exec_destroy", ctx, exec as usize));
            0
        }
        unsafe extern "C" fn rec_mod_unload(module: Handle) -> c_int {
            let ctx = *CURRENT_CTX.lock().unwrap();
            EVENTS
                .lock()
                .unwrap()
                .push(("mod_unload", ctx, module as usize));
            0
        }

        let mut stub = Driver::test_stub();
        stub.context_get = rec_ctx_get;
        stub.context_set = rec_ctx_set;
        stub.executable_destroy = rec_exec_destroy;
        stub.module_unload = rec_mod_unload;
        let driver = Arc::new(stub);

        let primary_ctx = 0x1000usize as Handle;
        let exec_ctx = 0x2000usize as Handle;
        let make_rank = |weak: Weak<Mutex<RankVmmState>>, undrained: bool| {
            let mut direct = HashMap::new();
            direct.insert(
                PatchPhase::Accumulate,
                PhaseGraphState {
                    graph_header: Graph {
                        name: "g".into(),
                        resource: String::new(),
                        node_count: 0,
                        edge_count: 0,
                        flags: 0,
                        functions: Vec::new(),
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                    graph_bytes: Vec::new(),
                    executable: Some(0x3001usize as Handle),
                },
            );
            LoadedAdapterRank {
                rank_vmm: weak,
                driver: Arc::clone(&driver),
                context: primary_ctx,
                execution_context: exec_ctx,
                device: 0,
                rank: 0,
                host_vmm: false,
                partition_cluster: None,
                source_path: PathBuf::new(),
                base_va_spans: Vec::new(),
                allocations: Vec::new(),
                reference_allocations: HashMap::new(),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                scale_address: None,
                modules: vec![("m".into(), 0x4001usize as Handle)],
                functions: HashMap::new(),
                function_symbols: HashMap::new(),
                direct_phases: direct,
                staged_targets: BTreeMap::new(),
                _retained_files: Vec::new(),
                undrained,
            }
        };

        // 1. Live non-poisoned rank: destroys executables on execution_context, unloads modules on
        //    context, and restores the dropping thread's prior context.
        EVENTS.lock().unwrap().clear();
        *CURRENT_CTX.lock().unwrap() = 0;
        let rank_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            primary_ctx,
            exec_ctx,
            0,
            Vec::new(),
            None,
        )));
        drop(make_rank(Arc::downgrade(&rank_vmm), false));
        let recorded = EVENTS.lock().unwrap().clone();
        assert_eq!(
            recorded,
            vec![
                ("ctx_set", 0x2000, 0),
                ("exec_destroy", 0x2000, 0x3001),
                ("ctx_set", 0x1000, 0),
                ("mod_unload", 0x1000, 0x4001),
                ("ctx_set", 0, 0),
            ]
        );

        // 2. Poisoned rank: zero CUDA calls on drop.
        EVENTS.lock().unwrap().clear();
        rank_vmm.lock().unwrap().test_set_poisoned(true);
        drop(make_rank(Arc::downgrade(&rank_vmm), false));
        assert!(EVENTS.lock().unwrap().is_empty());

        // 3. Dropped rank (after NativeModel::teardown): zero CUDA calls on drop.
        EVENTS.lock().unwrap().clear();
        let weak_dead = Arc::downgrade(&rank_vmm);
        drop(rank_vmm);
        drop(make_rank(weak_dead, false));
        assert!(EVENTS.lock().unwrap().is_empty());

        // 4. Undrained adapter rank: zero CUDA calls on drop.
        EVENTS.lock().unwrap().clear();
        let live_again = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            primary_ctx,
            exec_ctx,
            0,
            Vec::new(),
            None,
        )));
        drop(make_rank(Arc::downgrade(&live_again), true));
        assert!(EVENTS.lock().unwrap().is_empty());
    }

    #[test]
    fn cohort_rank_session_prepare_marks_undrained_on_context_sync_failure() {
        use std::ffi::c_int;
        use std::sync::atomic::{AtomicUsize, Ordering};

        static UNMAP_CALLS: AtomicUsize = AtomicUsize::new(0);
        static RELEASE_CALLS: AtomicUsize = AtomicUsize::new(0);
        static FREE_ADDR_CALLS: AtomicUsize = AtomicUsize::new(0);

        unsafe extern "C" fn stub_gran(
            out: *mut usize,
            _: *const AllocationProperties,
            _: c_int,
        ) -> c_int {
            unsafe { *out = 2 << 20 };
            0
        }
        unsafe extern "C" fn stub_reserve(
            out: *mut u64,
            _: usize,
            _: usize,
            addr: u64,
            _: u64,
        ) -> c_int {
            unsafe { *out = addr };
            0
        }
        unsafe extern "C" fn stub_phys_create(
            out: *mut u64,
            _: usize,
            _: *const AllocationProperties,
            _: u64,
        ) -> c_int {
            unsafe { *out = 0x5555 };
            0
        }
        unsafe extern "C" fn fail_ctx_sync() -> c_int {
            700 // CUDA_ERROR_ILLEGAL_ADDRESS
        }
        unsafe extern "C" fn rec_unmap(_: u64, _: usize) -> c_int {
            UNMAP_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }
        unsafe extern "C" fn rec_release(_: u64) -> c_int {
            RELEASE_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }
        unsafe extern "C" fn rec_free_addr(_: u64, _: usize) -> c_int {
            FREE_ADDR_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }

        let mut stub = Driver::test_stub();
        stub.granularity = stub_gran;
        stub.reserve = stub_reserve;
        stub.physical_create = stub_phys_create;
        stub.context_sync = fail_ctx_sync;
        stub.unmap = rec_unmap;
        stub.physical_release = rec_release;
        stub.release_address = rec_free_addr;
        let driver = Arc::new(stub);

        let rank_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            0x1000usize as Handle,
            0x2000usize as Handle,
            0,
            Vec::new(),
            None,
        )));
        let loaded_rank = LoadedAdapterRank {
            rank_vmm: Arc::downgrade(&rank_vmm),
            driver: Arc::clone(&driver),
            context: 0x1000usize as Handle,
            execution_context: 0x2000usize as Handle,
            device: 0,
            rank: 0,
            host_vmm: false,
            partition_cluster: None,
            source_path: PathBuf::new(),
            base_va_spans: vec![(0x800_0000_0000, 0x800_0000_1000)],
            allocations: vec![AdapterAllocationSpec {
                name: "adapter_private".into(),
                fixed_va: 0xA00_0000_0000,
                nbytes: 4096,
                has_payload: false,
                is_staging: false,
                is_private: true,
            }],
            reference_allocations: HashMap::new(),
            device_plan: DeviceLoadPlan::empty(),
            relocations: Vec::new(),
            scale_address: Some(0xA00_0000_0000),
            modules: Vec::new(),
            functions: HashMap::new(),
            function_symbols: HashMap::new(),
            direct_phases: HashMap::new(),
            staged_targets: BTreeMap::new(),
            _retained_files: Vec::new(),
            undrained: false,
        };

        let before_unmap = UNMAP_CALLS.load(Ordering::SeqCst);
        let before_release = RELEASE_CALLS.load(Ordering::SeqCst);
        let before_free = FREE_ADDR_CALLS.load(Ordering::SeqCst);
        let mut undrained_out = false;
        let res = unsafe {
            CohortRankSession::prepare(&driver, &[&loaded_rank], &[1.0], &mut undrained_out)
        };
        assert!(res.is_err());
        assert!(undrained_out, "context_sync failure must mark undrained");
        assert_eq!(UNMAP_CALLS.load(Ordering::SeqCst), before_unmap);
        assert_eq!(RELEASE_CALLS.load(Ordering::SeqCst), before_release);
        assert_eq!(FREE_ADDR_CALLS.load(Ordering::SeqCst), before_free);
    }

    #[test]
    fn native_adapter_controller_fallback_rollback_poisoning_and_warm_switch() {
        use std::ffi::c_int;
        use std::sync::atomic::{AtomicBool, Ordering};
        use super::super::sleep::DeviceReloadPlan;

        static FAIL_PHYS_CREATE: AtomicBool = AtomicBool::new(false);
        static FAIL_CTX_SYNC: AtomicBool = AtomicBool::new(false);

        unsafe extern "C" fn stub_gran(
            out: *mut usize,
            _: *const AllocationProperties,
            _: c_int,
        ) -> c_int {
            unsafe { *out = 2 << 20 };
            0
        }
        unsafe extern "C" fn stub_reserve(
            out: *mut u64,
            _: usize,
            _: usize,
            addr: u64,
            _: u64,
        ) -> c_int {
            unsafe { *out = addr };
            0
        }
        unsafe extern "C" fn stub_phys_create(
            out: *mut u64,
            _: usize,
            _: *const AllocationProperties,
            _: u64,
        ) -> c_int {
            if FAIL_PHYS_CREATE.load(Ordering::SeqCst) {
                return 2; // CUDA_ERROR_OUT_OF_MEMORY
            }
            unsafe { *out = 0x7777 };
            0
        }
        unsafe extern "C" fn stub_stream_create(
            out: *mut Handle,
            _: std::ffi::c_uint,
        ) -> c_int {
            unsafe { *out = 0x8888usize as Handle };
            0
        }
        unsafe extern "C" fn stub_ctx_sync() -> c_int {
            if FAIL_CTX_SYNC.load(Ordering::SeqCst) {
                return 700;
            }
            0
        }

        let mut stub = Driver::test_stub();
        stub.granularity = stub_gran;
        stub.reserve = stub_reserve;
        stub.physical_create = stub_phys_create;
        stub.stream_create = stub_stream_create;
        stub.context_sync = stub_ctx_sync;
        let driver = Arc::new(stub);

        let make_rank_vmm = |with_reload: bool| {
            Arc::new(Mutex::new(RankVmmState::test_for_adapter(
                Arc::clone(&driver),
                0x1000usize as Handle,
                0x2000usize as Handle,
                0,
                Vec::new(),
                with_reload.then(|| DeviceReloadPlan {
                    source_path: PathBuf::from("/nonexistent"),
                    device_plan: DeviceLoadPlan::empty(),
                    relocations: Vec::new(),
                    capacity_target: None,
                    tuning_output_spans: Vec::new(),
                    cold_wake: None,
                }),
            )))
        };

        let make_loaded_adapter = |rank_vmm: &Arc<Mutex<RankVmmState>>| LoadedAdapter {
            ranks: vec![LoadedAdapterRank {
                rank_vmm: Arc::downgrade(rank_vmm),
                driver: Arc::clone(&driver),
                context: 0x1000usize as Handle,
                execution_context: 0x2000usize as Handle,
                device: 0,
                rank: 0,
                host_vmm: false,
                partition_cluster: None,
                source_path: PathBuf::new(),
                base_va_spans: vec![(0x800_0000_0000, 0x800_0000_1000)],
                allocations: vec![AdapterAllocationSpec {
                    name: "adapter_private".into(),
                    fixed_va: 0xA00_0000_0000,
                    nbytes: 4096,
                    has_payload: false,
                    is_staging: false,
                    is_private: true,
                }],
                reference_allocations: HashMap::new(),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                scale_address: None,
                modules: Vec::new(),
                functions: HashMap::new(),
                function_symbols: HashMap::new(),
                direct_phases: HashMap::new(),
                staged_targets: BTreeMap::new(),
                _retained_files: Vec::new(),
                undrained: false,
            }],
        };

        let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
            id: "a".into(),
            adapter_name: "a".into(),
            core_id: [0x11; 32],
            scale: 1.0,
        }])
        .unwrap();

        // 1. Warm switch skips discovery even when adapter_roots is empty; selective reload failure
        //    on uncovered dirty VA range falls back to full base restore cleanly without poisoning.
        FAIL_PHYS_CREATE.store(false, Ordering::SeqCst);
        FAIL_CTX_SYNC.store(false, Ordering::SeqCst);
        let rank_vmm = make_rank_vmm(true);
        let ctrl = NativeAdapterController::new(
            "test-model".into(),
            [12, 0],
            1,
            vec![0],
            vec![Arc::downgrade(&rank_vmm)],
            vec![HashMap::new()],
            vec![Vec::new()],
            vec![RankSignedInitializers::default()],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();
        ctrl.state
            .lock()
            .unwrap()
            .loaded
            .insert([0x11; 32], make_loaded_adapter(&rank_vmm));

        // Sleeping rank returns Conflict without poisoning.
        rank_vmm
            .lock()
            .unwrap()
            .test_set_sleeping(Some(crate::execution::SleepLevel::Level1));
        let sleep_err = ctrl.apply_cohort(&cohort_a).unwrap_err();
        assert!(matches!(sleep_err, Error::Admission(AdmissionError::Conflict(_))));
        assert!(!ctrl.is_poisoned());
        rank_vmm.lock().unwrap().test_set_sleeping(None);

        // Apply loaded cohort_a (no on-disk roots -> proves warm switch skips discovery).
        let out = ctrl.apply_cohort(&cohort_a).unwrap();
        assert!(out.switched);
        assert_eq!(ctrl.active_cohort(), cohort_a);

        // Switching back to Base triggers selective reload on dirty VA (0x800_0000_0000..0x800_0000_1000)
        // which is uncovered by `DeviceLoadPlan::empty()`, so selective reload fails and MUST fall
        // back to `reload_base_weights_in_place_paused(None)` cleanly without poisoning.
        let back = ctrl.apply_cohort(&AdapterCohort::base()).unwrap();
        assert!(back.switched && back.restored_base);
        assert_eq!(ctrl.active_cohort(), AdapterCohort::base());
        assert!(!ctrl.is_poisoned());
        assert!(!ctrl.has_undrained_work());

        // 2. Patch execution failure (cuMemCreate OOM) rolls back cleanly to Base and stays recoverable.
        FAIL_PHYS_CREATE.store(true, Ordering::SeqCst);
        let oom_err = ctrl.apply_cohort(&cohort_a).unwrap_err();
        assert!(matches!(oom_err, Error::Execution(_)));
        assert_eq!(ctrl.active_cohort(), AdapterCohort::base());
        assert!(!ctrl.is_poisoned());
        assert!(!ctrl.has_undrained_work());
        FAIL_PHYS_CREATE.store(false, Ordering::SeqCst);

        // 3. Patch execution failure with undrained context_sync sets both undrained and poisoned.
        FAIL_CTX_SYNC.store(true, Ordering::SeqCst);
        let undrained_err = ctrl.apply_cohort(&cohort_a).unwrap_err();
        assert!(matches!(undrained_err, Error::Execution(_)));
        assert!(ctrl.has_undrained_work());
        assert!(ctrl.is_poisoned());
        FAIL_CTX_SYNC.store(false, Ordering::SeqCst);

        // 4. Full base restore failure (no reload_plan) poisons the controller permanently.
        let rank_no_reload = make_rank_vmm(false);
        let ctrl_no_reload = NativeAdapterController::new(
            "test-model".into(),
            [12, 0],
            1,
            vec![0],
            vec![Arc::downgrade(&rank_no_reload)],
            vec![HashMap::new()],
            vec![Vec::new()],
            vec![RankSignedInitializers::default()],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();
        {
            let mut st = ctrl_no_reload.state.lock().unwrap();
            st.active = cohort_a.clone();
            st.dirty_va_ranges = vec![Some(vec![(0x800_0000_0000, 0x800_0000_1000)])];
        }
        assert!(ctrl_no_reload.apply_cohort(&AdapterCohort::base()).is_err());
        assert!(ctrl_no_reload.is_poisoned());
        // Poisoned controller rejects subsequent calls immediately.
        let err = ctrl_no_reload.apply_cohort(&AdapterCohort::base()).unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Drain(_))));
    }

    #[test]
    fn discovery_cache_reuses_entries_and_invalidates_on_change() {
        struct TempRoot(PathBuf);
        impl Drop for TempRoot {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let unique = format!(
            "flare-adapter-cache-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root_path = std::env::temp_dir().join(unique);
        fs::create_dir_all(root_path.join("a")).unwrap();
        fs::write(root_path.join("a/model.safetensors"), b"stub").unwrap();
        let tmp = TempRoot(root_path);

        let ctrl = NativeAdapterController::new(
            "test-model".into(),
            [12, 0],
            1,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
            vec![tmp.0.clone()],
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();

        // Seed cache via first scan, then inject a synthetic cached entry under the same fingerprint.
        assert!(ctrl.discover_compatible().is_empty());
        {
            let mut guard = ctrl.discovery_cache.lock().unwrap();
            let cache = guard.as_mut().expect("cache populated");
            cache.discovered.push(DiscoveredAdapter {
                id: "cached-sentinel".into(),
                adapter_name: "cached-sentinel".into(),
                core_id: [0x42; 32],
                base_model_identity: "test-model".into(),
                default_scale: 1.0,
                phases: vec![PatchPhase::Accumulate],
                touched_bytes: 4096,
                weight_bytes: 4096,
                path: tmp.0.join("a"),
            });
        }
        // Unchanged directory returns cached entry without re-inspecting disk.
        let hit = ctrl.discover_compatible();
        assert_eq!(hit.len(), 1);
        assert_eq!(hit[0].id, "cached-sentinel");

        // Adding a new candidate invalidates the fingerprint and refreshes the cache.
        fs::create_dir_all(tmp.0.join("b")).unwrap();
        fs::write(tmp.0.join("b/model.safetensors"), b"stub2").unwrap();
        let refreshed = ctrl.discover_compatible();
        assert!(refreshed.is_empty());
    }

    #[test]
    fn verify_rank_base_spans_matches_by_virtual_address_across_allocation_renames() {
        let payload_id = [0xab; 32];
        // Base rank stores weights at 0x880_0000_0000 under `device-124`, while the adapter's old
        // export-time allocation name `device-109` now belongs to a scratch buffer at another VA.
        let inits = RankSignedInitializers::from_spans(vec![
            crate::core::schema::SignedInitializerSpan {
                allocation: "device-124".into(),
                destination_offset: 0,
                payload_id,
                source_offset: 4096,
                nbytes: 16384,
            },
        ]);
        let ctrl = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            1,
            vec![0],
            vec![Weak::new()],
            vec![HashMap::from([
                ("device-109".to_owned(), (0x802_cb40_0000, 0x20_0000)),
                ("device-124".to_owned(), (0x880_0000_0000, 16384)),
            ])],
            Vec::new(),
            vec![inits.clone()],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();
        let base_allocs: Vec<(&str, u64, usize)> = ctrl.base_allocations[0]
            .iter()
            .map(|(n, a, s)| (n.as_str(), *a, *s))
            .collect();

        let digest = base_span_metadata_commitment(&inits, "device-124", 1024, 4096).unwrap();

        // 1. Renamed allocation (`device-109` -> `device-124`) at exact VA succeeds even when
        //    `device-109` now names a different scratch allocation at another address.
        let renamed_span = super::super::protobuf::wire::AdapterBaseSpan {
            allocation: "device-109".into(),
            fixed_va: 0x880_0000_0000,
            byte_offset: 1024,
            byte_length: 4096,
            base_payload_sha256: digest.to_vec(),
        };
        let va_ranges = ctrl
            .verify_rank_base_spans("style-a", 0, &[renamed_span.clone()], &base_allocs)
            .unwrap();
        assert_eq!(va_ranges, vec![(0x880_0000_0400, 0x880_0000_1400)]);

        // 2. Shifted arena base VA with identical effective GPU VA [va_start, va_end) succeeds.
        let shifted_base_span = super::super::protobuf::wire::AdapterBaseSpan {
            allocation: "old-arena".into(),
            fixed_va: 0x880_0000_0200,
            byte_offset: 512,
            byte_length: 4096,
            base_payload_sha256: digest.to_vec(),
        };
        assert_eq!(
            ctrl.verify_rank_base_spans("style-a", 0, &[shifted_base_span], &base_allocs)
                .unwrap(),
            vec![(0x880_0000_0400, 0x880_0000_1400)]
        );

        // 3. Altered weight commitment at the same VA fails closed.
        let mut bad_digest = renamed_span.clone();
        bad_digest.base_payload_sha256[0] ^= 0xff;
        assert!(
            ctrl.verify_rank_base_spans("style-a", 0, &[bad_digest], &base_allocs)
                .is_err()
        );

        // 4. Span pointing to an unmapped VA, extending past allocation end, or zero length fails.
        let unmapped = super::super::protobuf::wire::AdapterBaseSpan {
            fixed_va: 0x900_0000_0000,
            ..renamed_span.clone()
        };
        assert!(ctrl.verify_rank_base_spans("style-a", 0, &[unmapped], &base_allocs).is_err());

        let overrun = super::super::protobuf::wire::AdapterBaseSpan {
            byte_offset: 14000,
            byte_length: 4096,
            ..renamed_span.clone()
        };
        assert!(ctrl.verify_rank_base_spans("style-a", 0, &[overrun], &base_allocs).is_err());

        let empty = super::super::protobuf::wire::AdapterBaseSpan {
            byte_length: 0,
            ..renamed_span
        };
        assert!(ctrl.verify_rank_base_spans("style-a", 0, &[empty], &base_allocs).is_err());
    }

    #[test]
    fn native_adapter_controller_new_fails_closed_on_invalid_rank_ordinals() {
        let driver = Arc::new(Driver::test_stub());
        let rank_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            driver,
            0x1000usize as Handle,
            0x2000usize as Handle,
            0,
            Vec::new(),
            None,
        )));

        // Length mismatch (2 ordinals for 1 local rank) must fail closed instead of falling back.
        let err = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            2,
            vec![0, 1],
            vec![Arc::downgrade(&rank_vmm)],
            vec![HashMap::new()],
            vec![Vec::new()],
            vec![RankSignedInitializers::default()],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .err()
        .expect("length mismatch must fail");
        assert!(err.to_string().contains("local_rank_ordinals"));

        // Duplicate ordinal fails closed.
        let err = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            2,
            vec![1, 1],
            vec![Arc::downgrade(&rank_vmm), Arc::downgrade(&rank_vmm)],
            vec![HashMap::new(), HashMap::new()],
            vec![Vec::new(), Vec::new()],
            vec![
                RankSignedInitializers::default(),
                RankSignedInitializers::default(),
            ],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .err()
        .expect("duplicate ordinal must fail");
        assert!(err.to_string().contains("duplicate"));

        // Out-of-range ordinal (>= base_tensor_parallel) fails closed.
        let err = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            2,
            vec![2],
            vec![Arc::downgrade(&rank_vmm)],
            vec![HashMap::new()],
            vec![Vec::new()],
            vec![RankSignedInitializers::default()],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .err()
        .expect("out-of-range ordinal must fail");
        assert!(err.to_string().contains("outside base tensor_parallel"));

        // Valid multi-host peer ordinal (rank 1 of TP=2) succeeds and records ordinal [1].
        let peer_ctrl = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            2,
            vec![1],
            vec![Arc::downgrade(&rank_vmm)],
            vec![HashMap::new()],
            vec![Vec::new()],
            vec![RankSignedInitializers::default()],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();
        assert_eq!(peer_ctrl.base_tensor_parallel, 2);
        assert_eq!(peer_ctrl.local_rank_ordinals, vec![1]);
    }

    #[test]
    fn apply_cohort_pauses_resumes_persistent_worker_and_fails_closed_on_pause_drain_error() {
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

        static WORKER_STREAM_STUCK: AtomicBool = AtomicBool::new(false);
        static GRAPH_LAUNCHES: AtomicUsize = AtomicUsize::new(0);
        static CTX_SYNCS: AtomicUsize = AtomicUsize::new(0);
        static STOP_FLAG_PTR: AtomicUsize = AtomicUsize::new(0);
        static SAW_PAUSED_AT_SYNC: AtomicBool = AtomicBool::new(false);

        unsafe extern "C" fn stub_graph_launch(_exec: Handle, _stream: Handle) -> std::ffi::c_int {
            GRAPH_LAUNCHES.fetch_add(1, Ordering::SeqCst);
            0
        }
        unsafe extern "C" fn stub_stream_query(_stream: Handle) -> std::ffi::c_int {
            if WORKER_STREAM_STUCK.load(Ordering::SeqCst) {
                600 // CUDA_ERROR_NOT_READY
            } else {
                0
            }
        }
        unsafe extern "C" fn stub_ctx_sync() -> std::ffi::c_int {
            CTX_SYNCS.fetch_add(1, Ordering::SeqCst);
            let ptr = STOP_FLAG_PTR.load(Ordering::SeqCst) as *const AtomicU32;
            if !ptr.is_null() && unsafe { (&*ptr).load(Ordering::Acquire) } == 1 {
                SAW_PAUSED_AT_SYNC.store(true, Ordering::SeqCst);
            }
            0
        }

        let mut stub = Driver::test_stub();
        stub.graph_launch = stub_graph_launch;
        stub.stream_query = stub_stream_query;
        stub.context_sync = stub_ctx_sync;
        let driver = Arc::new(stub);

        let stop_flag = Box::new(AtomicU32::new(0));
        let stop_flag_addr = (&*stop_flag as *const AtomicU32) as usize;
        STOP_FLAG_PTR.store(stop_flag_addr, Ordering::SeqCst);
        WORKER_STREAM_STUCK.store(false, Ordering::SeqCst);
        GRAPH_LAUNCHES.store(0, Ordering::SeqCst);
        CTX_SYNCS.store(0, Ordering::SeqCst);
        SAW_PAUSED_AT_SYNC.store(false, Ordering::SeqCst);

        let worker = super::super::persistent_worker::PersistentWorkerRuntime::new_with_timeout(
            "test_worker".into(),
            2,
            Arc::clone(&driver),
            0x1000usize as Handle,
            0x3000usize as Handle,
            0x4000usize as Handle,
            stop_flag_addr,
            0,
            0,
            std::time::Duration::from_millis(5),
        );
        worker.start().unwrap();
        assert_eq!(worker.state(), super::super::WorkerState::Running);

        let rank_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            0x1000usize as Handle,
            0x2000usize as Handle,
            0,
            Vec::new(),
            Some(super::super::sleep::DeviceReloadPlan {
                source_path: PathBuf::from("/nonexistent"),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                capacity_target: None,
                tuning_output_spans: Vec::new(),
                cold_wake: None,
            }),
        )));
        rank_vmm
            .lock()
            .unwrap()
            .test_set_persistent_worker(Some(Arc::clone(&worker)));

        let ctrl = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            1,
            vec![0],
            vec![Arc::downgrade(&rank_vmm)],
            vec![HashMap::new()],
            vec![Vec::new()],
            vec![RankSignedInitializers::default()],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();

        let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
            id: "a".into(),
            adapter_name: "a".into(),
            core_id: [0x11; 32],
            scale: 1.0,
        }])
        .unwrap();

        // 1. Healthy switch back to Base pauses persistent worker BEFORE cuCtxSynchronize and
        //    resumes it back to Running on completion.
        {
            let mut st = ctrl.state.lock().unwrap();
            st.active = cohort_a.clone();
            st.dirty_va_ranges = vec![None];
        }
        let outcome = ctrl.apply_cohort(&AdapterCohort::base()).unwrap();
        assert!(outcome.switched && outcome.restored_base);
        assert!(
            SAW_PAUSED_AT_SYNC.load(Ordering::SeqCst),
            "persistent worker must be paused before cuCtxSynchronize runs"
        );
        assert_eq!(worker.state(), super::super::WorkerState::Running);
        assert!(!ctrl.is_poisoned());
        assert!(!ctrl.has_undrained_work());

        // 2. Failed pause_workers() (drain timeout -> ExecutionError::Drain) must fail closed by
        //    setting BOTH poisoned and undrained instead of returning a recoverable error.
        WORKER_STREAM_STUCK.store(true, Ordering::SeqCst);
        {
            let mut st = ctrl.state.lock().unwrap();
            st.active = cohort_a;
            st.dirty_va_ranges = vec![None];
        }
        let err = ctrl.apply_cohort(&AdapterCohort::base()).unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Drain(_))));
        assert!(ctrl.is_poisoned(), "failed pause_workers must poison adapter controller");
        assert!(
            ctrl.has_undrained_work(),
            "drain error in pause_workers must mark adapter controller undrained"
        );
        STOP_FLAG_PTR.store(0, Ordering::SeqCst);
    }

    #[test]
    fn reload_base_weights_driver_failure_marks_controller_poisoned_and_undrained() {
        use super::super::sleep::DeviceReloadPlan;
        use std::ffi::c_int;
        use std::sync::atomic::{AtomicBool, Ordering};

        static FAIL_RELOAD_SYNC: AtomicBool = AtomicBool::new(false);
        static FAIL_PATCH_MEM_CREATE: AtomicBool = AtomicBool::new(false);

        unsafe extern "C" fn stub_gran(
            out: *mut usize,
            _: *const AllocationProperties,
            _: c_int,
        ) -> c_int {
            unsafe { *out = 4096 };
            0
        }
        unsafe extern "C" fn stub_reserve(
            out: *mut u64,
            _: usize,
            _: usize,
            addr: u64,
            _: u64,
        ) -> c_int {
            unsafe { *out = addr };
            0
        }
        unsafe extern "C" fn stub_ctx_sync() -> c_int {
            if FAIL_RELOAD_SYNC.load(Ordering::SeqCst) {
                700 // CUDA_ERROR_ILLEGAL_ADDRESS -> ExecutionError::Driver
            } else {
                0
            }
        }
        unsafe extern "C" fn stub_phys_create(
            out: *mut u64,
            _: usize,
            _: *const AllocationProperties,
            _: u64,
        ) -> c_int {
            if FAIL_PATCH_MEM_CREATE.load(Ordering::SeqCst) {
                2 // CUDA_ERROR_OUT_OF_MEMORY
            } else {
                unsafe { *out = 0x5555 };
                0
            }
        }
        unsafe extern "C" fn stub_stream_create(
            out: *mut Handle,
            _: std::ffi::c_uint,
        ) -> c_int {
            unsafe { *out = 0x8888usize as Handle };
            0
        }

        let mut stub = Driver::test_stub();
        stub.granularity = stub_gran;
        stub.reserve = stub_reserve;
        stub.context_sync = stub_ctx_sync;
        stub.physical_create = stub_phys_create;
        stub.stream_create = stub_stream_create;
        let driver = Arc::new(stub);

        let make_ctrl = || {
            let rank_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
                Arc::clone(&driver),
                0x1000usize as Handle,
                0x2000usize as Handle,
                0,
                Vec::new(),
                Some(DeviceReloadPlan {
                    source_path: PathBuf::from("/nonexistent"),
                    device_plan: DeviceLoadPlan::empty(),
                    relocations: Vec::new(),
                    capacity_target: None,
                    tuning_output_spans: Vec::new(),
                    cold_wake: None,
                }),
            )));
            let ctrl = NativeAdapterController::new(
                "org/model".into(),
                [12, 0],
                1,
                vec![0],
                vec![Arc::downgrade(&rank_vmm)],
                vec![HashMap::new()],
                vec![Vec::new()],
                vec![RankSignedInitializers::default()],
                Vec::new(),
                AdapterTrustPolicy::new(Vec::new(), Vec::new()),
            )
            .unwrap();
            (rank_vmm, ctrl)
        };

        let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
            id: "a".into(),
            adapter_name: "a".into(),
            core_id: [0x11; 32],
            scale: 1.0,
        }])
        .unwrap();

        // 1. Direct base reload failure with `ExecutionError::Driver` sets both poisoned and undrained.
        let (_rank_vmm_1, ctrl_1) = make_ctrl();
        {
            let mut st = ctrl_1.state.lock().unwrap();
            st.active = cohort_a.clone();
            st.dirty_va_ranges = vec![None];
        }
        FAIL_PATCH_MEM_CREATE.store(false, Ordering::SeqCst);
        FAIL_RELOAD_SYNC.store(true, Ordering::SeqCst);
        let err = ctrl_1.apply_cohort(&AdapterCohort::base()).unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Driver(_))));
        assert!(ctrl_1.is_poisoned());
        assert!(ctrl_1.has_undrained_work());

        // 2. Fallback base reload failure with `ExecutionError::Driver` after a patch error sets
        //    both poisoned and undrained.
        let (rank_vmm_2, ctrl_2) = make_ctrl();
        {
            let mut st = ctrl_2.state.lock().unwrap();
            st.loaded.insert(
                [0x11; 32],
                LoadedAdapter {
                    ranks: vec![LoadedAdapterRank {
                        rank_vmm: Arc::downgrade(&rank_vmm_2),
                        driver: Arc::clone(&driver),
                        context: 0x1000usize as Handle,
                        execution_context: 0x2000usize as Handle,
                        device: 0,
                        rank: 0,
                        host_vmm: false,
                        partition_cluster: None,
                        source_path: PathBuf::new(),
                        base_va_spans: vec![(0x800_0000_0000, 0x800_0000_1000)],
                        allocations: vec![AdapterAllocationSpec {
                            name: "adapter_private".into(),
                            fixed_va: 0xA00_0000_0000,
                            nbytes: 4096,
                            has_payload: false,
                            is_staging: false,
                            is_private: true,
                        }],
                        reference_allocations: HashMap::new(),
                        device_plan: DeviceLoadPlan::empty(),
                        relocations: Vec::new(),
                        scale_address: None,
                        modules: Vec::new(),
                        functions: HashMap::new(),
                        function_symbols: HashMap::new(),
                        direct_phases: HashMap::new(),
                        staged_targets: BTreeMap::new(),
                        _retained_files: Vec::new(),
                        undrained: false,
                    }],
                },
            );
        }
        FAIL_PATCH_MEM_CREATE.store(true, Ordering::SeqCst);
        FAIL_RELOAD_SYNC.store(true, Ordering::SeqCst);
        let _err = ctrl_2.apply_cohort(&cohort_a).unwrap_err();
        assert!(ctrl_2.is_poisoned());
        assert!(ctrl_2.has_undrained_work());

        FAIL_PATCH_MEM_CREATE.store(false, Ordering::SeqCst);
        FAIL_RELOAD_SYNC.store(false, Ordering::SeqCst);
    }

    #[test]
    fn apply_cohort_and_drop_preserve_caller_cuda_context_across_tp_and_green_contexts() {
        use super::super::sleep::DeviceReloadPlan;
        use std::cell::Cell;
        use std::ffi::c_int;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        thread_local! {
            static CURRENT_CTX: Cell<usize> = const { Cell::new(0) };
        }
        static FAIL_CTX_GET: AtomicBool = AtomicBool::new(false);
        static FAIL_PHYS_CREATE: AtomicBool = AtomicBool::new(false);
        static HELPER_SAW_CTX0: AtomicBool = AtomicBool::new(false);
        static HELPER_SAW_EXEC0: AtomicBool = AtomicBool::new(false);
        static HELPER_SAW_CTX1: AtomicBool = AtomicBool::new(false);
        static HELPER_SAW_EXEC1: AtomicBool = AtomicBool::new(false);
        static EXEC_DESTROY_CTX: AtomicUsize = AtomicUsize::new(0);
        static MOD_UNLOAD_CTX: AtomicUsize = AtomicUsize::new(0);
        static EXEC_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MOD_UNLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);

        const CTX0: usize = 0x1000;
        const EXEC0: usize = 0x1100;
        const CTX1: usize = 0x2000;
        const EXEC1: usize = 0x2100;

        unsafe extern "C" fn stub_ctx_get(out: *mut Handle) -> c_int {
            if FAIL_CTX_GET.load(Ordering::SeqCst) {
                return 201; // CUDA_ERROR_INVALID_CONTEXT
            }
            CURRENT_CTX.with(|c| unsafe { *out = c.get() as Handle });
            0
        }
        unsafe extern "C" fn stub_ctx_set(ctx: Handle) -> c_int {
            let v = ctx as usize;
            CURRENT_CTX.with(|c| c.set(v));
            match v {
                CTX0 => HELPER_SAW_CTX0.store(true, Ordering::SeqCst),
                EXEC0 => HELPER_SAW_EXEC0.store(true, Ordering::SeqCst),
                CTX1 => HELPER_SAW_CTX1.store(true, Ordering::SeqCst),
                EXEC1 => HELPER_SAW_EXEC1.store(true, Ordering::SeqCst),
                _ => {}
            }
            0
        }
        unsafe extern "C" fn stub_gran(
            out: *mut usize,
            _: *const AllocationProperties,
            _: c_int,
        ) -> c_int {
            unsafe { *out = 4096 };
            0
        }
        unsafe extern "C" fn stub_reserve(
            out: *mut u64,
            _: usize,
            _: usize,
            addr: u64,
            _: u64,
        ) -> c_int {
            unsafe { *out = addr };
            0
        }
        unsafe extern "C" fn stub_phys_create(
            out: *mut u64,
            _: usize,
            _: *const AllocationProperties,
            _: u64,
        ) -> c_int {
            if FAIL_PHYS_CREATE.load(Ordering::SeqCst) {
                return 2; // CUDA_ERROR_OUT_OF_MEMORY
            }
            unsafe { *out = 0x7777 };
            0
        }
        unsafe extern "C" fn stub_stream_create(
            out: *mut Handle,
            _: std::ffi::c_uint,
        ) -> c_int {
            unsafe { *out = 0x8888usize as Handle };
            0
        }
        unsafe extern "C" fn stub_exec_destroy(_exec: Handle) -> c_int {
            EXEC_DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
            CURRENT_CTX.with(|c| EXEC_DESTROY_CTX.store(c.get(), Ordering::SeqCst));
            0
        }
        unsafe extern "C" fn stub_mod_unload(_module: Handle) -> c_int {
            MOD_UNLOAD_CALLS.fetch_add(1, Ordering::SeqCst);
            CURRENT_CTX.with(|c| MOD_UNLOAD_CTX.store(c.get(), Ordering::SeqCst));
            0
        }

        FAIL_CTX_GET.store(false, Ordering::SeqCst);
        FAIL_PHYS_CREATE.store(false, Ordering::SeqCst);
        HELPER_SAW_CTX0.store(false, Ordering::SeqCst);
        HELPER_SAW_EXEC0.store(false, Ordering::SeqCst);
        HELPER_SAW_CTX1.store(false, Ordering::SeqCst);
        HELPER_SAW_EXEC1.store(false, Ordering::SeqCst);
        EXEC_DESTROY_CTX.store(0, Ordering::SeqCst);
        MOD_UNLOAD_CTX.store(0, Ordering::SeqCst);
        EXEC_DESTROY_CALLS.store(0, Ordering::SeqCst);
        MOD_UNLOAD_CALLS.store(0, Ordering::SeqCst);

        let mut stub = Driver::test_stub();
        stub.context_get = stub_ctx_get;
        stub.context_set = stub_ctx_set;
        stub.granularity = stub_gran;
        stub.reserve = stub_reserve;
        stub.physical_create = stub_phys_create;
        stub.stream_create = stub_stream_create;
        stub.executable_destroy = stub_exec_destroy;
        stub.module_unload = stub_mod_unload;
        let driver = Arc::new(stub);

        let make_rank_vmm = |rank: usize, ctx: usize, exec_ctx: usize| {
            Arc::new(Mutex::new(RankVmmState::test_for_adapter(
                Arc::clone(&driver),
                ctx as Handle,
                exec_ctx as Handle,
                rank,
                Vec::new(),
                Some(DeviceReloadPlan {
                    source_path: PathBuf::from("/nonexistent"),
                    device_plan: DeviceLoadPlan::empty(),
                    relocations: Vec::new(),
                    capacity_target: None,
                    tuning_output_spans: Vec::new(),
                    cold_wake: None,
                }),
            )))
        };

        let rank0_vmm = make_rank_vmm(0, CTX0, EXEC0);
        let rank1_vmm = make_rank_vmm(1, CTX1, EXEC1);
        let make_loaded_rank = |rank_vmm: &Arc<Mutex<RankVmmState>>,
                                rank: usize,
                                ctx: usize,
                                exec_ctx: usize,
                                with_handles: bool| {
            let mut direct_phases = HashMap::new();
            if with_handles {
                direct_phases.insert(
                    PatchPhase::Accumulate,
                    PhaseGraphState {
                        graph_header: Graph {
                            name: "patch".into(),
                            flags: 0,
                            resource: String::new(),
                            node_count: 0,
                            edge_count: 0,
                            functions: Vec::new(),
                            min_compute_sms: 0,
                            max_cluster_size: 0,
                        },
                        graph_bytes: Vec::new(),
                        executable: Some(0x9001usize as Handle),
                    },
                );
            }
            LoadedAdapterRank {
                rank_vmm: Arc::downgrade(rank_vmm),
                driver: Arc::clone(&driver),
                context: ctx as Handle,
                execution_context: exec_ctx as Handle,
                device: rank as i32,
                rank,
                host_vmm: false,
                partition_cluster: None,
                source_path: PathBuf::new(),
                base_va_spans: vec![(0x800_0000_0000, 0x800_0000_1000)],
                allocations: vec![AdapterAllocationSpec {
                    name: "adapter_private".into(),
                    fixed_va: 0xA00_0000_0000,
                    nbytes: 4096,
                    has_payload: false,
                    is_staging: false,
                    is_private: true,
                }],
                reference_allocations: HashMap::new(),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                scale_address: None,
                modules: if with_handles {
                    vec![("m0".into(), 0x9002usize as Handle)]
                } else {
                    Vec::new()
                },
                functions: HashMap::new(),
                function_symbols: HashMap::new(),
                direct_phases,
                staged_targets: BTreeMap::new(),
                _retained_files: Vec::new(),
                undrained: false,
            }
        };

        let ctrl = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            2,
            vec![0, 1],
            vec![Arc::downgrade(&rank0_vmm), Arc::downgrade(&rank1_vmm)],
            vec![HashMap::new(), HashMap::new()],
            vec![Vec::new(), Vec::new()],
            vec![
                RankSignedInitializers::default(),
                RankSignedInitializers::default(),
            ],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();
        let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
            id: "a".into(),
            adapter_name: "a".into(),
            core_id: [0x22; 32],
            scale: 1.0,
        }])
        .unwrap();
        ctrl.state.lock().unwrap().loaded.insert(
            [0x22; 32],
            LoadedAdapter {
                ranks: vec![
                    make_loaded_rank(&rank0_vmm, 0, CTX0, EXEC0, false),
                    make_loaded_rank(&rank1_vmm, 1, CTX1, EXEC1, false),
                ],
            },
        );

        // Bind serving thread to rank 0's Green Context (`EXEC0`) before switching cohorts.
        CURRENT_CTX.with(|c| c.set(EXEC0));

        // 1. Apply cohort across both local TP ranks: helper touches all four contexts while
        //    the caller thread stays bound to `EXEC0`.
        assert!(ctrl.apply_cohort(&cohort_a).unwrap().switched);
        assert_eq!(CURRENT_CTX.with(Cell::get), EXEC0);
        assert!(HELPER_SAW_CTX0.load(Ordering::SeqCst));
        assert!(HELPER_SAW_EXEC0.load(Ordering::SeqCst));
        assert!(HELPER_SAW_CTX1.load(Ordering::SeqCst));
        assert!(HELPER_SAW_EXEC1.load(Ordering::SeqCst));

        // 2. Restore back to Base across both ranks: caller thread stays bound to `EXEC0`.
        assert!(ctrl.apply_cohort(&AdapterCohort::base()).unwrap().restored_base);
        assert_eq!(CURRENT_CTX.with(Cell::get), EXEC0);

        // 3. Rolled-back patch execution failure (OOM): caller thread still stays on `EXEC0`.
        FAIL_PHYS_CREATE.store(true, Ordering::SeqCst);
        assert!(ctrl.apply_cohort(&cohort_a).is_err());
        assert_eq!(CURRENT_CTX.with(Cell::get), EXEC0);
        FAIL_PHYS_CREATE.store(false, Ordering::SeqCst);

        // 4. Drop for `LoadedAdapterRank` destroys executables on `execution_context` and unloads
        //    modules on `context`, then restores the dropping thread's prior context (`EXEC0`).
        let drop_rank = make_loaded_rank(&rank1_vmm, 1, CTX1, EXEC1, true);
        drop(drop_rank);
        assert_eq!(EXEC_DESTROY_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(EXEC_DESTROY_CTX.load(Ordering::SeqCst), EXEC1);
        assert_eq!(MOD_UNLOAD_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(MOD_UNLOAD_CTX.load(Ordering::SeqCst), CTX1);
        assert_eq!(CURRENT_CTX.with(Cell::get), EXEC0);

        // 5. Dropping on an unbound thread (`0`) restores back to unbound (`0`).
        CURRENT_CTX.with(|c| c.set(0));
        drop(make_loaded_rank(&rank1_vmm, 1, CTX1, EXEC1, true));
        assert_eq!(CURRENT_CTX.with(Cell::get), 0);

        // 6. If `cuCtxGetCurrent` fails during Drop, fail closed without clobbering context.
        CURRENT_CTX.with(|c| c.set(EXEC0));
        FAIL_CTX_GET.store(true, Ordering::SeqCst);
        let before_destroy = EXEC_DESTROY_CALLS.load(Ordering::SeqCst);
        let before_unload = MOD_UNLOAD_CALLS.load(Ordering::SeqCst);
        drop(make_loaded_rank(&rank1_vmm, 1, CTX1, EXEC1, true));
        assert_eq!(EXEC_DESTROY_CALLS.load(Ordering::SeqCst), before_destroy);
        assert_eq!(MOD_UNLOAD_CALLS.load(Ordering::SeqCst), before_unload);
        assert_eq!(CURRENT_CTX.with(Cell::get), EXEC0);
        FAIL_CTX_GET.store(false, Ordering::SeqCst);
    }

    #[test]
    fn cold_apply_cohort_loads_and_unloads_adapter_modules_only_while_persistent_worker_is_paused() {
        use super::super::sleep::{DeviceReloadPlan, FixedVmmAllocation};
        use crate::core::PayloadId;
        use crate::core::export::{
            self, Destination, PublishDeployment, PublishPayload, PublishRank, PublishRequest,
            PublishResource,
        };
        use crate::core::schema::wire as pw;
        use ring::signature::KeyPair;
        use std::cell::Cell;
        use std::ffi::c_int;
        use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

        struct TempDir(PathBuf);
        impl Drop for TempDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        thread_local! {
            static CALLER_CTX: Cell<usize> = const { Cell::new(0) };
        }
        static STOP_FLAG_PTR: AtomicUsize = AtomicUsize::new(0);
        static STREAM_QUERY_CALLS: AtomicUsize = AtomicUsize::new(0);
        static FAIL_SECOND_MODULE_LOAD: AtomicBool = AtomicBool::new(false);
        static MODULE_LOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MODULE_LOAD_UNPAUSED: AtomicUsize = AtomicUsize::new(0);
        static UPLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
        static UPLOAD_UNPAUSED: AtomicUsize = AtomicUsize::new(0);
        static MODULE_UNLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MODULE_UNLOAD_UNPAUSED: AtomicUsize = AtomicUsize::new(0);
        static CTX_SYNC_CALLS: AtomicUsize = AtomicUsize::new(0);

        fn is_worker_paused() -> bool {
            let ptr = STOP_FLAG_PTR.load(Ordering::SeqCst) as *const AtomicU32;
            !ptr.is_null() && unsafe { (&*ptr).load(Ordering::Acquire) } == 1
        }

        unsafe extern "C" fn stub_ctx_get(out: *mut Handle) -> c_int {
            CALLER_CTX.with(|c| unsafe { *out = c.get() as Handle });
            0
        }
        unsafe extern "C" fn stub_ctx_set(ctx: Handle) -> c_int {
            CALLER_CTX.with(|c| c.set(ctx as usize));
            0
        }
        unsafe extern "C" fn stub_stream_query(_stream: Handle) -> c_int {
            STREAM_QUERY_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }
        unsafe extern "C" fn stub_module_load(out: *mut Handle, _image: *const std::ffi::c_void) -> c_int {
            let n = MODULE_LOAD_CALLS.fetch_add(1, Ordering::SeqCst);
            if !is_worker_paused() {
                MODULE_LOAD_UNPAUSED.fetch_add(1, Ordering::SeqCst);
            }
            if FAIL_SECOND_MODULE_LOAD.load(Ordering::SeqCst) && n % 2 == 1 {
                return 209; // CUDA_ERROR_NO_BINARY_FOR_GPU
            }
            unsafe { *out = (0x5000 + n) as Handle };
            0
        }
        unsafe extern "C" fn stub_module_global(
            addr: *mut u64,
            size: *mut usize,
            _module: Handle,
            _symbol: *const std::ffi::c_char,
        ) -> c_int {
            unsafe {
                *addr = 0xC00_0000_0000;
                *size = 16;
            }
            0
        }
        unsafe extern "C" fn stub_upload(
            _dst: u64,
            _src: *const std::ffi::c_void,
            _nbytes: usize,
        ) -> c_int {
            UPLOAD_CALLS.fetch_add(1, Ordering::SeqCst);
            if !is_worker_paused() {
                UPLOAD_UNPAUSED.fetch_add(1, Ordering::SeqCst);
            }
            0
        }
        unsafe extern "C" fn stub_module_unload(_module: Handle) -> c_int {
            MODULE_UNLOAD_CALLS.fetch_add(1, Ordering::SeqCst);
            if !is_worker_paused() {
                MODULE_UNLOAD_UNPAUSED.fetch_add(1, Ordering::SeqCst);
            }
            0
        }
        unsafe extern "C" fn stub_function(
            out: *mut Handle,
            _module: Handle,
            _symbol: *const std::ffi::c_char,
        ) -> c_int {
            unsafe { *out = 0x6000usize as Handle };
            0
        }
        unsafe extern "C" fn stub_gran(
            out: *mut usize,
            _: *const AllocationProperties,
            _: c_int,
        ) -> c_int {
            unsafe { *out = 4096 };
            0
        }
        unsafe extern "C" fn stub_reserve(
            out: *mut u64,
            _: usize,
            _: usize,
            addr: u64,
            _: u64,
        ) -> c_int {
            unsafe { *out = addr };
            0
        }
        unsafe extern "C" fn stub_phys_create(
            out: *mut u64,
            _: usize,
            _: *const AllocationProperties,
            _: u64,
        ) -> c_int {
            unsafe { *out = 0x7777 };
            0
        }
        unsafe extern "C" fn stub_stream_create(
            out: *mut Handle,
            _: std::ffi::c_uint,
        ) -> c_int {
            unsafe { *out = 0x8888usize as Handle };
            0
        }
        unsafe extern "C" fn stub_graph_create(out: *mut Handle, _: std::ffi::c_uint) -> c_int {
            unsafe { *out = 0x8900usize as Handle };
            0
        }
        unsafe extern "C" fn stub_graph_instantiate(
            out: *mut Handle,
            _: Handle,
            _: u64,
        ) -> c_int {
            unsafe { *out = 0x8910usize as Handle };
            0
        }
        unsafe extern "C" fn stub_device_attr(out: *mut c_int, _: c_int, _: c_int) -> c_int {
            unsafe { *out = 128 };
            0
        }
        unsafe extern "C" fn stub_ctx_sync() -> c_int {
            CTX_SYNC_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }

        // Reset shared test counters.
        STREAM_QUERY_CALLS.store(0, Ordering::SeqCst);
        FAIL_SECOND_MODULE_LOAD.store(false, Ordering::SeqCst);
        MODULE_LOAD_CALLS.store(0, Ordering::SeqCst);
        MODULE_LOAD_UNPAUSED.store(0, Ordering::SeqCst);
        UPLOAD_CALLS.store(0, Ordering::SeqCst);
        UPLOAD_UNPAUSED.store(0, Ordering::SeqCst);
        MODULE_UNLOAD_CALLS.store(0, Ordering::SeqCst);
        MODULE_UNLOAD_UNPAUSED.store(0, Ordering::SeqCst);
        CTX_SYNC_CALLS.store(0, Ordering::SeqCst);

        let base_va: u64 = 0x800_0000_0000;
        let base_payload_id = [0xAB; 32];
        let base_inits = RankSignedInitializers::from_spans(vec![
            crate::core::schema::SignedInitializerSpan {
                allocation: "base-0".into(),
                destination_offset: 0,
                payload_id: base_payload_id,
                source_offset: 0,
                nbytes: 4096,
            },
        ]);
        let base_commitment =
            base_span_metadata_commitment(&base_inits, "base-0", 0, 4096).unwrap();

        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = ring::signature::Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = ring::signature::Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Test".into(),
            namespace: "test-pub".into(),
            public_key,
            development: false,
        };

        let unique = format!(
            "flare-adapter-cold-pause-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        );
        let root_dir = std::env::temp_dir().join(unique);
        fs::create_dir_all(&root_dir).unwrap();
        let _tmp = TempDir(root_dir.clone());

        let publish_adapter = |subdir: &str, name: &str, core_id: [u8; 32], alloc_va: u64| {
            let staging = root_dir.join(format!("staging-{subdir}"));
            fs::create_dir_all(&staging).unwrap();
            let cubin0 = b"\x7fELFstub-cubin-0".to_vec();
            let cubin1 = b"\x7fELFstub-cubin-1".to_vec();
            let global_bytes = [0x5Au8; 16];
            let global_id = PayloadId::of(&global_bytes);
            let cubin0_path = staging.join("m0.cubin");
            let cubin1_path = staging.join("m1.cubin");
            let graph_path = staging.join("g0.graph");
            let global_path = staging.join("g0.bin");
            let empty_node = crate::runtime_core::wire::Node {
                operation: Some(crate::runtime_core::wire::node::Operation::Empty(
                    crate::runtime_core::wire::Empty {},
                )),
            };
            let node_body = prost::Message::encode_to_vec(&empty_node);
            let mut graph_bytes = Vec::with_capacity(4 + node_body.len());
            graph_bytes.extend_from_slice(&(node_body.len() as u32).to_le_bytes());
            graph_bytes.extend_from_slice(&node_body);
            fs::write(&cubin0_path, &cubin0).unwrap();
            fs::write(&cubin1_path, &cubin1).unwrap();
            fs::write(&graph_path, &graph_bytes).unwrap();
            fs::write(&global_path, global_bytes).unwrap();

            let rank_body = pw::RankBody {
                deployment_id: "sm120-tp1".into(),
                rank: 0,
                context: Some(Default::default()),
                allocations: vec![pw::Allocation {
                    name: "adapter-0".into(),
                    memory: crate::runtime_core::wire::Memory::Device as i32,
                    nbytes: 4096,
                    alignment: 4096,
                    address: Some(alloc_va),
                    ..Default::default()
                }],
                modules: vec![
                    pw::Module {
                        name: "m0".into(),
                        cubin: 0,
                        globals: vec![pw::ModuleGlobal {
                            symbol: "g0".into(),
                            nbytes: global_bytes.len() as u64,
                            contents: Some(pw::PayloadUse {
                                slice: Some(pw::PayloadSlice {
                                    payload_id: global_id.as_bytes().to_vec(),
                                    offset: 0,
                                    nbytes: global_bytes.len() as u64,
                                }),
                                role: pw::PayloadRole::InitialState as i32,
                            }),
                            relocations: Vec::new(),
                        }],
                    },
                    pw::Module {
                        name: "m1".into(),
                        cubin: 1,
                        globals: Vec::new(),
                    },
                ],
                functions: vec![pw::Function {
                    module: "m0".into(),
                    symbol: "patch_fn".into(),
                    parameter_sizes: Vec::new(),
                    attributes: Vec::new(),
                }],
                graphs: vec![pw::Graph {
                    name: "patch_acc".into(),
                    flags: 0,
                    resource: 2,
                    node_count: 1,
                    edge_count: 0,
                    functions: Vec::new(),
                    min_compute_sms: 0,
                    max_cluster_size: 0,
                }],
                execution: Some(crate::runtime_core::wire::Execution {
                    abi_version: 2,
                    max_active: 1,
                    graphs: vec![crate::runtime_core::wire::ExecutionGraph {
                        name: "patch_acc".into(),
                        kind: "patch_accumulate".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
                adapter_base_spans: vec![crate::runtime_core::wire::AdapterBaseSpan {
                    allocation: "base-0".into(),
                    fixed_va: base_va,
                    byte_offset: 0,
                    byte_length: 4096,
                    base_payload_sha256: base_commitment.to_vec(),
                }],
                ..Default::default()
            };

            let request = PublishRequest {
                core: pw::CoreBody {
                    format_version: 1,
                    core_id: core_id.to_vec(),
                    model_identity: "org/model".into(),
                    hardware_identity: "sm120".into(),
                    publisher: Some(pw::PublisherMetadata {
                        namespace: "test-pub".into(),
                        official_source: "https://huggingface.co/test-pub/adapter".into(),
                        development: false,
                        license_name: "Apache-2.0".into(),
                        license_link: String::new(),
                        ranks: 0,
                    }),
                    frontend: None,
                    sampling_defaults: None,
                    adapter: Some(crate::runtime_core::wire::AdapterInfo {
                        base_model_identity: "org/model".into(),
                        adapter_name: name.into(),
                        source_base_core_id: Vec::new(),
                        default_scale: 1.0,
                        staging_buffer: String::new(),
                    }),
                    ..Default::default()
                },
                payloads: Vec::new(),
                deployments: vec![PublishDeployment {
                    body: pw::DeploymentBody {
                        deployment_id: "sm120-tp1".into(),
                        architecture: vec![12, 0],
                        tensor_parallel: 1,
                        contract: Some(crate::runtime_core::wire::ServingContract {
                            model_contract: Some(crate::runtime_core::wire::ModelContract {
                                version: 1,
                                graphs: vec![crate::runtime_core::wire::GraphContract {
                                    graph: "patch_acc".into(),
                                    kind: crate::runtime_core::wire::GraphOperation::PatchAccumulate
                                        as i32,
                                    ..Default::default()
                                }],
                                ..Default::default()
                            }),
                            ..Default::default()
                        }),
                        ..Default::default()
                    },
                    payloads: Vec::new(),
                    ranks: vec![PublishRank {
                        body: rank_body,
                        payloads: vec![PublishPayload {
                            role: pw::PayloadRole::InitialState,
                            relative: "weights/global.safetensors".into(),
                            source: export::pin_file(&global_path, global_bytes.len() as u64)
                                .unwrap()
                                .into(),
                            id: global_id,
                            tensor: None,
                        }],
                        resources: vec![
                            PublishResource {
                                kind: pw::ExecutableKind::Cubin,
                                path: cubin0_path,
                                nbytes: cubin0.len() as u64,
                            },
                            PublishResource {
                                kind: pw::ExecutableKind::Cubin,
                                path: cubin1_path,
                                nbytes: cubin1.len() as u64,
                            },
                            PublishResource {
                                kind: pw::ExecutableKind::Graph,
                                path: graph_path,
                                nbytes: graph_bytes.len() as u64,
                            },
                        ],
                    }],
                }],
                core_id,
                public_key,
                accepted: "test-pub".into(),
                no_weights: false,
            };

            let out_dir = root_dir.join("adapters").join(subdir);
            fs::create_dir_all(&out_dir).unwrap();
            export::publish(&request, &key, Destination::Directory(&out_dir)).unwrap();
        };

        // Adapter 1: 1 GiB reservation window overlaps base VA (passes publish and discovery,
        // fails CPU VA-disjointness verification before pausing workers).
        let bad_core_id = [0x31; 32];
        publish_adapter("bad-overlap", "bad-overlap", bad_core_id, base_va + 0x10_0000);
        // Adapter 2: valid disjoint VA (`0xA00_0000_0000`), loads two cubins + one global.
        let good_core_id = [0x32; 32];
        publish_adapter("good-adapter", "good-adapter", good_core_id, 0xA00_0000_0000);

        let mut stub = Driver::test_stub();
        stub.context_get = stub_ctx_get;
        stub.context_set = stub_ctx_set;
        stub.stream_query = stub_stream_query;
        stub.module_load = stub_module_load;
        stub.module_global = stub_module_global;
        stub.upload = stub_upload;
        stub.module_unload = stub_module_unload;
        stub.function = stub_function;
        stub.granularity = stub_gran;
        stub.reserve = stub_reserve;
        stub.physical_create = stub_phys_create;
        stub.stream_create = stub_stream_create;
        stub.graph_create = stub_graph_create;
        stub.graph_instantiate = stub_graph_instantiate;
        stub.device_attribute = stub_device_attr;
        stub.context_sync = stub_ctx_sync;
        let driver = Arc::new(stub);

        let stop_flag = Box::new(AtomicU32::new(0));
        let stop_flag_addr = (&*stop_flag as *const AtomicU32) as usize;
        STOP_FLAG_PTR.store(stop_flag_addr, Ordering::SeqCst);

        let worker = super::super::persistent_worker::PersistentWorkerRuntime::new_with_timeout(
            "cold_adapter_worker".into(),
            2,
            Arc::clone(&driver),
            0x1000usize as Handle,
            0x3000usize as Handle,
            0x4000usize as Handle,
            stop_flag_addr,
            0,
            0,
            std::time::Duration::from_millis(50),
        );
        worker.start().unwrap();
        assert_eq!(worker.state(), super::super::WorkerState::Running);

        let rank_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            0x1000usize as Handle,
            0x2000usize as Handle,
            0,
            vec![FixedVmmAllocation {
                name: "base-0".into(),
                address: base_va,
                nbytes: 4096,
                pinned: false,
                preserve_in_level1: true,
                zero_on_level2_wake: false,
            }],
            Some(DeviceReloadPlan {
                source_path: PathBuf::from("/nonexistent"),
                device_plan: DeviceLoadPlan::empty(),
                relocations: Vec::new(),
                capacity_target: None,
                tuning_output_spans: Vec::new(),
                cold_wake: None,
            }),
        )));
        rank_vmm
            .lock()
            .unwrap()
            .test_set_persistent_worker(Some(Arc::clone(&worker)));

        let ctrl = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            1,
            vec![0],
            vec![Arc::downgrade(&rank_vmm)],
            vec![HashMap::from([("base-0".to_owned(), (base_va, 4096))])],
            vec![Vec::new()],
            vec![base_inits],
            vec![root_dir.join("adapters")],
            AdapterTrustPolicy::new(vec![publisher], vec!["test-pub".into()]),
        )
        .unwrap();

        let bad_cohort = ctrl
            .resolve_cohort(&[AdapterSpec {
                id: "bad-overlap".into(),
                scale: None,
            }])
            .unwrap();
        let good_cohort = ctrl
            .resolve_cohort(&[AdapterSpec {
                id: "good-adapter".into(),
                scale: None,
            }])
            .unwrap();

        const SERVING_EXEC_CTX: usize = 0x2000;
        CALLER_CTX.with(|c| c.set(SERVING_EXEC_CTX));

        // 1. CPU verification failure (VA overlap) rejects BEFORE pause_workers() or any CUDA call.
        let bad_err = ctrl.apply_cohort(&bad_cohort).unwrap_err();
        assert!(matches!(bad_err, Error::Admission(AdmissionError::Invalid(_))));
        assert_eq!(STREAM_QUERY_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(MODULE_LOAD_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(worker.state(), super::super::WorkerState::Running);
        assert!(!ctrl.is_poisoned());
        assert_eq!(CALLER_CTX.with(Cell::get), SERVING_EXEC_CTX);

        // 2. Module load failure on second cubin: m0 load, global upload, m1 failed load, and m0
        //    unload ALL run while persistent worker is paused; worker resumes cleanly without
        //    reloading base weights or poisoning the controller.
        FAIL_SECOND_MODULE_LOAD.store(true, Ordering::SeqCst);
        let load_err = ctrl.apply_cohort(&good_cohort).unwrap_err();
        assert!(matches!(load_err, Error::Execution(ExecutionError::Driver(_))));
        assert_eq!(MODULE_LOAD_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(UPLOAD_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(MODULE_UNLOAD_CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(MODULE_LOAD_UNPAUSED.load(Ordering::SeqCst), 0);
        assert_eq!(UPLOAD_UNPAUSED.load(Ordering::SeqCst), 0);
        assert_eq!(MODULE_UNLOAD_UNPAUSED.load(Ordering::SeqCst), 0);
        assert_eq!(CTX_SYNC_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(worker.state(), super::super::WorkerState::Running);
        assert_eq!(ctrl.active_cohort(), AdapterCohort::base());
        assert!(!ctrl.is_poisoned());
        assert!(!ctrl.has_undrained_work());
        assert_eq!(CALLER_CTX.with(Cell::get), SERVING_EXEC_CTX);

        // 3. Successful cold switch loads both cubins and uploads module globals strictly while
        //    the persistent worker is paused, then resumes the worker and preserves caller ctx.
        FAIL_SECOND_MODULE_LOAD.store(false, Ordering::SeqCst);
        let outcome = ctrl.apply_cohort(&good_cohort).unwrap();
        assert!(outcome.switched);
        assert_eq!(outcome.phases_executed, 1);
        assert_eq!(MODULE_LOAD_CALLS.load(Ordering::SeqCst), 4);
        assert_eq!(UPLOAD_CALLS.load(Ordering::SeqCst), 2);
        assert_eq!(MODULE_LOAD_UNPAUSED.load(Ordering::SeqCst), 0);
        assert_eq!(UPLOAD_UNPAUSED.load(Ordering::SeqCst), 0);
        assert_eq!(worker.state(), super::super::WorkerState::Running);
        assert_eq!(ctrl.active_cohort(), good_cohort);
        assert!(!ctrl.is_poisoned());
        assert_eq!(CALLER_CTX.with(Cell::get), SERVING_EXEC_CTX);

        // Tear down controller and verify Drop also preserves caller context, then clear pointer.
        drop(ctrl);
        assert_eq!(CALLER_CTX.with(Cell::get), SERVING_EXEC_CTX);
        STOP_FLAG_PTR.store(0, Ordering::SeqCst);
    }

    #[test]
    fn apply_cohort_helper_panic_marks_adapters_undrained_and_skips_cuda_cleanup() {
        use std::cell::Cell;
        use std::ffi::c_int;
        use std::sync::atomic::{AtomicUsize, Ordering};

        thread_local! {
            static CALLER_CTX: Cell<usize> = const { Cell::new(0) };
        }
        static EXEC_DESTROY_CALLS: AtomicUsize = AtomicUsize::new(0);
        static MOD_UNLOAD_CALLS: AtomicUsize = AtomicUsize::new(0);

        const CTX0: usize = 0x1000;
        const EXEC0: usize = 0x1100;

        unsafe extern "C" fn stub_ctx_get(out: *mut Handle) -> c_int {
            CALLER_CTX.with(|c| unsafe { *out = c.get() as Handle });
            0
        }
        unsafe extern "C" fn stub_ctx_set(ctx: Handle) -> c_int {
            CALLER_CTX.with(|c| c.set(ctx as usize));
            0
        }
        unsafe extern "C" fn stub_gran(
            out: *mut usize,
            _: *const AllocationProperties,
            _: c_int,
        ) -> c_int {
            unsafe { *out = 4096 };
            0
        }
        unsafe extern "C" fn stub_reserve(
            out: *mut u64,
            _: usize,
            _: usize,
            addr: u64,
            _: u64,
        ) -> c_int {
            unsafe { *out = addr };
            0
        }
        unsafe extern "C" fn stub_phys_create(
            out: *mut u64,
            _: usize,
            _: *const AllocationProperties,
            _: u64,
        ) -> c_int {
            unsafe { *out = 0x7777 };
            0
        }
        unsafe extern "C" fn stub_stream_create(
            out: *mut Handle,
            _: std::ffi::c_uint,
        ) -> c_int {
            unsafe { *out = 0x8888usize as Handle };
            0
        }
        unsafe extern "C" fn stub_exec_destroy(_exec: Handle) -> c_int {
            EXEC_DESTROY_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }
        unsafe extern "C" fn stub_mod_unload(_module: Handle) -> c_int {
            MOD_UNLOAD_CALLS.fetch_add(1, Ordering::SeqCst);
            0
        }

        EXEC_DESTROY_CALLS.store(0, Ordering::SeqCst);
        MOD_UNLOAD_CALLS.store(0, Ordering::SeqCst);

        let mut stub = Driver::test_stub();
        stub.context_get = stub_ctx_get;
        stub.context_set = stub_ctx_set;
        stub.granularity = stub_gran;
        stub.reserve = stub_reserve;
        stub.physical_create = stub_phys_create;
        stub.stream_create = stub_stream_create;
        stub.executable_destroy = stub_exec_destroy;
        stub.module_unload = stub_mod_unload;
        let driver = Arc::new(stub);

        let rank0_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            CTX0 as Handle,
            EXEC0 as Handle,
            0,
            Vec::new(),
            None,
        )));
        let rank1_vmm = Arc::new(Mutex::new(RankVmmState::test_for_adapter(
            Arc::clone(&driver),
            0x2000usize as Handle,
            0x2100usize as Handle,
            1,
            Vec::new(),
            None,
        )));
        let make_loaded = |exec_handle: usize, mod_handle: usize| {
            let mut direct_phases = HashMap::new();
            direct_phases.insert(
                PatchPhase::Accumulate,
                PhaseGraphState {
                    graph_header: Graph {
                        name: "patch".into(),
                        flags: 0,
                        resource: String::new(),
                        node_count: 0,
                        edge_count: 0,
                        functions: Vec::new(),
                        min_compute_sms: 0,
                        max_cluster_size: 0,
                    },
                    graph_bytes: Vec::new(),
                    executable: Some(exec_handle as Handle),
                },
            );
            LoadedAdapter {
                ranks: vec![LoadedAdapterRank {
                    rank_vmm: Arc::downgrade(&rank0_vmm),
                    driver: Arc::clone(&driver),
                    context: CTX0 as Handle,
                    execution_context: EXEC0 as Handle,
                    device: 0,
                    rank: 0,
                    host_vmm: false,
                    partition_cluster: None,
                    source_path: PathBuf::new(),
                    base_va_spans: vec![(0x800_0000_0000, 0x800_0000_1000)],
                    allocations: vec![AdapterAllocationSpec {
                        name: "adapter_private".into(),
                        fixed_va: 0xA00_0000_0000,
                        nbytes: 4096,
                        has_payload: false,
                        is_staging: false,
                        is_private: true,
                    }],
                    reference_allocations: HashMap::new(),
                    device_plan: DeviceLoadPlan::empty(),
                    relocations: Vec::new(),
                    scale_address: None,
                    modules: vec![("m0".into(), mod_handle as Handle)],
                    functions: HashMap::new(),
                    function_symbols: HashMap::new(),
                    direct_phases,
                    staged_targets: BTreeMap::new(),
                    _retained_files: Vec::new(),
                    undrained: false,
                }],
            }
        };

        // Two local ranks on the controller while loaded adapters carry only rank 0 so the helper
        // thread executes rank 0 and then unwinds with a Rust panic indexing rank 1 while adapter A
        // is in `taken` and adapter B remains in `state.loaded`.
        let ctrl = NativeAdapterController::new(
            "org/model".into(),
            [12, 0],
            2,
            vec![0, 1],
            vec![Arc::downgrade(&rank0_vmm), Arc::downgrade(&rank1_vmm)],
            vec![HashMap::new(), HashMap::new()],
            vec![Vec::new(), Vec::new()],
            vec![
                RankSignedInitializers::default(),
                RankSignedInitializers::default(),
            ],
            Vec::new(),
            AdapterTrustPolicy::new(Vec::new(), Vec::new()),
        )
        .unwrap();
        let cohort_a = AdapterCohort::from_resolved(vec![ResolvedAdapter {
            id: "a".into(),
            adapter_name: "a".into(),
            core_id: [0x41; 32],
            scale: 1.0,
        }])
        .unwrap();
        {
            let mut st = ctrl.state.lock().unwrap();
            // Adapter A is moved into `taken` during execution; adapter B remains in `state.loaded`.
            st.loaded.insert([0x41; 32], make_loaded(0x9101, 0x9201));
            st.loaded.insert([0x42; 32], make_loaded(0x9102, 0x9202));
        }

        CALLER_CTX.with(|c| c.set(EXEC0));
        let err = ctrl.apply_cohort(&cohort_a).unwrap_err();
        assert!(matches!(err, Error::Execution(ExecutionError::Worker(_))));
        assert!(ctrl.is_poisoned());
        assert!(ctrl.has_undrained_work());
        assert_eq!(CALLER_CTX.with(Cell::get), EXEC0);
        // Unwinding `taken` (adapter A) must not destroy executables or unload modules.
        assert_eq!(EXEC_DESTROY_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(MOD_UNLOAD_CALLS.load(Ordering::SeqCst), 0);

        // Dropping the controller (adapter B in `state.loaded`) must also skip CUDA cleanup.
        drop(ctrl);
        assert_eq!(EXEC_DESTROY_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(MOD_UNLOAD_CALLS.load(Ordering::SeqCst), 0);
        assert_eq!(CALLER_CTX.with(Cell::get), EXEC0);
    }
}
