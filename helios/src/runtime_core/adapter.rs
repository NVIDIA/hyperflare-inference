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
    path::{Path, PathBuf},
    ptr::null_mut,
    sync::{Arc, Mutex, Weak},
    time::Instant,
};

use super::{
    ResolvedAllocation,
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
            ContractMode, SignedInitializerSpan, base_span_metadata_commitment,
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
    driver: Arc<Driver>,
    context: Handle,
    execution_context: Handle,
    device: i32,
    rank: usize,
    host_vmm: bool,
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
// with `cuCtxSetCurrent` issued before every driver call.
unsafe impl Send for LoadedAdapterRank {}

impl Drop for LoadedAdapterRank {
    fn drop(&mut self) {
        if self.undrained {
            // Unconfirmed GPU work may still reference modules or graphs; leak until process exit.
            return;
        }
        unsafe {
            if (self.driver.context_set)(self.context) != 0 {
                return;
            }
            for phase in self.direct_phases.values_mut() {
                if let Some(exec) = phase.executable.take() {
                    let _ = (self.driver.executable_destroy)(exec);
                }
            }
            for target in self.staged_targets.values_mut() {
                for phase in [&mut target.begin, &mut target.accumulate, &mut target.commit] {
                    if let Some(exec) = phase.executable.take() {
                        let _ = (self.driver.executable_destroy)(exec);
                    }
                }
            }
            for (_, module) in self.modules.drain(..) {
                let _ = (self.driver.module_unload)(module);
            }
        }
    }
}

struct LoadedAdapter {
    ranks: Vec<LoadedAdapterRank>,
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
    undrained: bool,
}

impl<'a> CohortRankSession<'a> {
    unsafe fn prepare(
        driver: &'a Driver,
        ranks: &[&LoadedAdapterRank],
        scales: &[f32],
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
                    for &(va, mapped_len, _, has_payload) in &private_to_load {
                        if !has_payload {
                            driver.check(
                                "cuMemsetD8_v2(adapter_private_zero)",
                                (driver.zero)(va, 0, mapped_len),
                            )?;
                        }
                    }
                    payload::load_device_plan_direct(driver, &rank.source_path, &rank.device_plan)?;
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
                    driver.check(
                        "cuCtxSynchronize(adapter_load)",
                        (driver.context_sync)(),
                    )?;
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

struct AdapterControllerState {
    active: AdapterCohort,
    loaded: HashMap<[u8; 32], LoadedAdapter>,
    /// Merged half-open dirty base VA intervals per rank modified since clean base weights.
    /// `None` forces a full base-weight reload on that rank.
    dirty_va_ranges: Vec<Option<Vec<(u64, u64)>>>,
    poisoned: bool,
    undrained: bool,
}

/// Native Helios adapter controller executing signed weight-patching adapter cores against a
/// loaded base model's fixed-VA GPU weight allocations.
pub struct NativeAdapterController {
    base_model_identity: String,
    base_architecture: [i32; 2],
    base_tensor_parallel: u32,
    ranks: Vec<Weak<Mutex<RankVmmState>>>,
    base_allocations: Vec<HashMap<String, (u64, usize)>>,
    base_reservations: Vec<Vec<(u64, u64)>>,
    base_initializers: Vec<Vec<SignedInitializerSpan>>,
    adapter_roots: Vec<PathBuf>,
    trust: AdapterTrustPolicy,
    state: Mutex<AdapterControllerState>,
}

impl NativeAdapterController {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        base_model_identity: String,
        base_architecture: [i32; 2],
        base_tensor_parallel: u32,
        ranks: Vec<Weak<Mutex<RankVmmState>>>,
        base_allocations: Vec<HashMap<String, (u64, usize)>>,
        base_reservations: Vec<Vec<(u64, u64)>>,
        base_initializers: Vec<Vec<SignedInitializerSpan>>,
        adapter_roots: Vec<PathBuf>,
        trust: AdapterTrustPolicy,
    ) -> Arc<Self> {
        let rank_count = ranks.len();
        Arc::new(Self {
            base_model_identity,
            base_architecture,
            base_tensor_parallel,
            ranks,
            base_allocations,
            base_reservations,
            base_initializers,
            adapter_roots: deduplicate_adapter_roots(adapter_roots),
            trust,
            state: Mutex::new(AdapterControllerState {
                active: AdapterCohort::base(),
                loaded: HashMap::new(),
                dirty_va_ranges: vec![Some(Vec::new()); rank_count],
                poisoned: false,
                undrained: false,
            }),
        })
    }

    /// Verify every `AdapterBaseSpan` for one rank against its fixed allocations and signed
    /// initializer metadata commitments, returning merged touched base VA intervals.
    fn verify_rank_base_spans(
        &self,
        adapter_id: &str,
        rank_idx: usize,
        base_spans: &[super::protobuf::wire::AdapterBaseSpan],
        base_allocs: &HashMap<&str, (u64, usize)>,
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
            let &(base_va, base_nbytes) =
                base_allocs.get(span.allocation.as_str()).ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!(
                            "adapter '{adapter_id}' references missing base allocation {:?} on rank {rank_idx}",
                            span.allocation
                        ),
                    )
                })?;
            if base_va != span.fixed_va {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "adapter '{adapter_id}' base allocation {:?} fixed VA mismatch: expected 0x{:x}, base has 0x{:x}",
                        span.allocation, span.fixed_va, base_va
                    ),
                ));
            }
            let span_end_off = span
                .byte_offset
                .checked_add(span.byte_length)
                .ok_or_else(|| invalid("adapter base span offset overflow"))?;
            if span_end_off > base_nbytes as u64 {
                return Err(Error::admission(
                    AdmissionError::Invalid,
                    format!(
                        "adapter '{adapter_id}' base span exceeds allocation {:?} bounds ({span_end_off} > {base_nbytes})",
                        span.allocation
                    ),
                ));
            }
            let expected = base_span_metadata_commitment(
                rank_inits,
                &span.allocation,
                span.byte_offset,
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
                        "adapter '{adapter_id}' base weight metadata commitment mismatch on {:?}+0x{:x} ({} bytes)",
                        span.allocation, span.byte_offset, span.byte_length
                    ),
                ));
            }
            let va_start = base_va
                .checked_add(span.byte_offset)
                .ok_or_else(|| invalid("adapter base span VA overflow"))?;
            let va_end = va_start
                .checked_add(span.byte_length)
                .ok_or_else(|| invalid("adapter base span VA end overflow"))?;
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
        if ranks.len() != self.ranks.len() {
            return None;
        }
        // Verify base weight spans against this loaded base core's signed metadata so
        // incompatible builds (e.g. BF16 vs MXFP8 sharing base_model_identity) are filtered out.
        for (rank_idx, rank_body) in ranks.iter().enumerate() {
            let base_alloc_owned = self.base_allocations.get(rank_idx)?;
            let base_allocs: HashMap<&str, (u64, usize)> = base_alloc_owned
                .iter()
                .map(|(name, &spec)| (name.as_str(), spec))
                .collect();
            self.verify_rank_base_spans(&id, rank_idx, &rank_body.adapter_base_spans, &base_allocs)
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
        let mut seen_cores = HashSet::new();
        let mut seen_ids = HashSet::new();
        let mut out = Vec::new();
        for (hint_id, path) in self.candidate_entries() {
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
        out
    }

    /// Open, fully verify (signature + stored adapter payloads + base VA disjointness + signed
    /// base-span metadata commitment), and load persistent CUDA modules & functions (keeping VMM
    /// weights unmapped).
    fn load_and_verify_adapter(
        &self,
        info: &DiscoveredAdapter,
        rank_locks: &[Arc<Mutex<RankVmmState>>],
    ) -> Result<LoadedAdapter> {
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
        if rank_bodies.len() != rank_locks.len() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "adapter '{}' rank count {} does not match base rank count {}",
                    info.id,
                    rank_bodies.len(),
                    rank_locks.len()
                ),
            ));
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
        let rank_base_spans: Vec<Vec<super::protobuf::wire::AdapterBaseSpan>> = rank_bodies
            .iter()
            .map(|r| r.adapter_base_spans.clone())
            .collect();
        let model_graphs = model_contract.graphs.clone();

        let (source, rank_cores) = payload_core.into_parts();
        let retained_files = source.retained_files()?;

        let mut loaded_ranks = Vec::with_capacity(rank_cores.len());
        for (rank_idx, (rank_core, base_spans)) in
            rank_cores.into_iter().zip(rank_base_spans).enumerate()
        {
            let vmm = rank_locks[rank_idx].lock().unwrap_or_else(|e| e.into_inner());
            if vmm.is_poisoned() {
                return Err(Error::execution(
                    ExecutionError::Drain,
                    "cannot load adapter on a poisoned base rank",
                ));
            }
            // 1. Build base fixed-allocation map & forbidden VA intervals for this rank.
            let base_allocs: HashMap<&str, (u64, usize)> = vmm
                .fixed_allocations()
                .iter()
                .map(|a| (a.name.as_str(), (a.address, a.nbytes)))
                .collect();
            let mut forbidden_va: Vec<(u64, u64)> = vmm
                .fixed_allocations()
                .iter()
                .filter_map(|a| a.address.checked_add(a.nbytes as u64).map(|e| (a.address, e)))
                .collect();
            if let Some(res_list) = self.base_reservations.get(rank_idx) {
                forbidden_va.extend(res_list.iter().copied());
            }

            // 2. Verify every AdapterBaseSpan matches the loaded base rank's exact allocation,
            // fixed VA, bounds, and signed initializer metadata commitment (zero disk I/O).
            let base_va_spans =
                self.verify_rank_base_spans(&info.id, rank_idx, &base_spans, &base_allocs)?;

            // 3. Validate adapter allocations are fixed-VA Device allocations strictly disjoint
            // from every base-core fixed allocation and reservation.
            let mut adapter_allocs = Vec::with_capacity(rank_core.allocations.len());
            let mut alloc_bases: HashMap<String, u64> = HashMap::new();
            let mut ref_allocs: HashMap<String, ResolvedAllocation> = HashMap::new();
            // Include base fixed allocations in `ref_allocs` so graph relocations referencing
            // base weight allocations (if any) resolve cleanly.
            for base_alloc in vmm.fixed_allocations() {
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
                vmm.is_unified(),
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

            // 5. Resolve optional `adapter_scale` scalar f32[1] input buffer address and mark
            // its owning allocation private so its uploaded scalar stays resident across remaps.
            let scale_buffer_name = model_graphs.iter().find_map(|g| {
                g.inputs.iter().find_map(|b| {
                    (b.source == super::protobuf::wire::ValueSource::AdapterScale as i32)
                        .then(|| b.buffer.clone())
                })
            });
            let mut scale_alloc_name: Option<String> = None;
            let scale_address = if let Some(buf_name) = scale_buffer_name {
                let buf = exec
                    .buffers
                    .iter()
                    .find(|b| b.name == buf_name)
                    .ok_or_else(|| invalid(format!("adapter missing buffer {buf_name:?}")))?;
                let reference = buf
                    .reference
                    .as_ref()
                    .ok_or_else(|| invalid("adapter_scale buffer lacks allocation reference"))?;
                let alloc = ref_allocs
                    .get(&reference.allocation)
                    .ok_or_else(|| invalid("adapter_scale references unknown allocation"))?;
                scale_alloc_name = Some(reference.allocation.clone());
                Some(
                    alloc
                        .address
                        .checked_add(reference.offset)
                        .ok_or_else(|| invalid("adapter_scale address overflow"))?,
                )
            } else {
                None
            };
            if let Some(ref alloc_name) = scale_alloc_name
                && let Some(spec) = adapter_allocs.iter_mut().find(|a| &a.name == alloc_name)
            {
                spec.is_private = true;
            }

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

            // 7. Load cubins, module globals, and functions persistently into the base rank's
            // CUDA context (adapter device VMM weights remain unmapped until execution).
            let driver = vmm.driver();
            let context = vmm.context();
            let execution_context = vmm.execution_context();
            let device = vmm.device();
            let rank = vmm.rank();
            let (modules, functions, function_symbols) = unsafe {
                super::load_adapter_rank_modules(
                    &driver,
                    context,
                    &source,
                    &rank_core,
                    &ref_allocs,
                )?
            };
            drop(vmm);

            loaded_ranks.push(LoadedAdapterRank {
                driver,
                context,
                execution_context,
                device,
                rank,
                host_vmm: false,
                source_path: info.path.clone(),
                base_va_spans,
                allocations: adapter_allocs,
                reference_allocations: ref_allocs,
                device_plan,
                relocations,
                scale_address,
                modules,
                functions,
                function_symbols,
                direct_phases,
                staged_targets,
                _retained_files: retained_files.clone(),
                undrained: false,
            });
        }

        Ok(LoadedAdapter {
            ranks: loaded_ranks,
        })
    }
}

impl LoadedAdapterRank {
    /// Lazily instantiate one cached `PhaseGraphState` on `execution_context` while this rank's
    /// VMM allocations are mapped, returning its `CUgraphExec` handle.
    unsafe fn ensure_executable(
        driver: &Driver,
        execution_context: Handle,
        device: i32,
        rank: usize,
        functions: &HashMap<usize, Handle>,
        function_symbols: &HashMap<usize, String>,
        reference_allocations: &HashMap<String, ResolvedAllocation>,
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
    let mut session = unsafe { CohortRankSession::prepare(&driver, &rank_refs, scales)? };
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

        let rank_locks = self.upgrade_ranks()?;
        for rank in &rank_locks {
            let vmm = rank.lock().unwrap_or_else(|e| e.into_inner());
            if vmm.is_sleeping() {
                return Err(Error::admission(
                    AdmissionError::Conflict,
                    "cannot switch adapters while the model is sleeping",
                ));
            }
        }

        // Pre-load and verify every target adapter BEFORE mutating base weights so invalid
        // adapters reject cleanly without leaving base weights dirty or paying a reload cost.
        if !target.is_base() {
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
                let loaded = self.load_and_verify_adapter(info, &rank_locks)?;
                state.loaded.insert(entry.core_id, loaded);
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
                match vmm.reload_base_weights_in_place(dirty_slice) {
                    Ok(bytes) => {
                        reloaded_bytes = reloaded_bytes.saturating_add(bytes);
                        if let Some(slot) = state.dirty_va_ranges.get_mut(rank_idx) {
                            *slot = Some(Vec::new());
                        }
                    }
                    Err(err) => {
                        state.poisoned = true;
                        return Err(err);
                    }
                }
            }
            restored_base = true;
            state.active = AdapterCohort::base();
        }

        if target.is_base() {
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
        {
            let state = &mut *state;
            for entry in target.entries() {
                let adapter = state.loaded.get(&entry.core_id).ok_or_else(|| {
                    invalid(format!("loaded adapter '{}' missing from cache", entry.id))
                })?;
                for (rank_idx, rank) in adapter.ranks.iter().enumerate() {
                    if let Some(Some(dirty)) = state.dirty_va_ranges.get_mut(rank_idx) {
                        union_va_ranges(dirty, &rank.base_va_spans);
                    }
                }
            }
        }

        let mut phases_executed = 0usize;
        let apply_result: Result<()> = (|| {
            // Pull cohort adapters temporarily out of `state.loaded` so we can mutably borrow
            // all cohort adapters simultaneously on each rank, then unconditionally re-insert.
            let core_ids: Vec<[u8; 32]> = target.entries().iter().map(|e| e.core_id).collect();
            let scales: Vec<f32> = target.entries().iter().map(|e| e.scale).collect();
            let mut taken: Vec<([u8; 32], LoadedAdapter)> = Vec::with_capacity(core_ids.len());
            for (entry, &core_id) in target.entries().iter().zip(core_ids.iter()) {
                let adapter = state.loaded.remove(&core_id).ok_or_else(|| {
                    invalid(format!("loaded adapter '{}' missing from cache", entry.id))
                })?;
                taken.push((core_id, adapter));
            }
            let exec_res: Result<()> = (|| {
                let rank_count = rank_locks.len();
                for rank_idx in 0..rank_count {
                    let mut rank_muts: Vec<&mut LoadedAdapterRank> = taken
                        .iter_mut()
                        .map(|(_, adapter)| &mut adapter.ranks[rank_idx])
                        .collect();
                    phases_executed += execute_cohort_rank(&mut rank_muts, &scales)?;
                }
                Ok(())
            })();
            for (core_id, adapter) in taken {
                state.loaded.insert(core_id, adapter);
            }
            exec_res
        })();

        match apply_result {
            Ok(()) => {
                state.active = target.clone();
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
                    if vmm.reload_base_weights_in_place(None).is_err() {
                        state.poisoned = true;
                        return Err(err);
                    }
                    if let Some(slot) = state.dirty_va_ranges.get_mut(rank_idx) {
                        *slot = Some(Vec::new());
                    }
                }
                state.active = AdapterCohort::base();
                Err(err)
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
                .filter(|s| !s.is_empty())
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
}
