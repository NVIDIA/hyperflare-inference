/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Authenticated reader for prepared-weight catalogs and payload bytes in signed cores.
//!
//! Reads signed payload cores (packed `.safetensors`, payload directories, or shared
//! cache entries) without CUDA initialization. Importers can validate the catalog
//! and materialize prepared tensor bytes without reopening files by path.

mod intervals;

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::{Component, Path};

use base64::{Engine, engine::general_purpose::STANDARD};
use helios_core::core::{
    container, conversion, prepared_weights, protection, reader,
    schema::{self, wire as pwire},
};
use helios_core::runtime_core::{
    self,
    wire::{PreparationManifest, PreparationParameterScope, preparation_value},
};
use pyo3::{
    exceptions::PyValueError,
    prelude::*,
    types::{PyByteArray, PyBytes},
};

use super::{ExportResult as Result, invalid};

/// Maximum single view or Engram plane byte buffer materialized into Python host memory (4 GiB).
const MAX_MATERIALIZE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Maximum single authenticated frontend asset size extracted or read into Python memory (64 MiB).
const MAX_ASSET_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum chunk size batched per `pread` when scattering strided initializer records (4 MiB).
const STRIDED_CHUNK_BYTES: u64 = 4 * 1024 * 1024;
/// Maximum whole-record read amplification allowed before switching strided reads to direct slices.
const STRIDED_MAX_READ_AMPLIFICATION: u64 = 8;

trait SliceRead {
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> helios_core::Result<()>;
}

struct BorrowedPayload<'a> {
    payload: &'a container::Slice,
    offset: u64,
    nbytes: u64,
}

impl<'a> BorrowedPayload<'a> {
    fn get(
        files: &'a reader::PayloadFiles,
        source: &pwire::PayloadSlice,
    ) -> helios_core::Result<Self> {
        let payload = files.get(&source.payload_id)?;
        Self::new(payload, source.offset, source.nbytes)
    }

    fn new(payload: &'a container::Slice, offset: u64, nbytes: u64) -> helios_core::Result<Self> {
        if offset.checked_add(nbytes).is_none_or(|end| end > payload.len()) {
            return Err("source slice exceeds payload tensor".into());
        }
        Ok(Self {
            payload,
            offset,
            nbytes,
        })
    }
}

impl SliceRead for BorrowedPayload<'_> {
    fn read_at(&self, offset: u64, dst: &mut [u8]) -> helios_core::Result<()> {
        if offset
            .checked_add(dst.len() as u64)
            .is_none_or(|end| end > self.nbytes)
        {
            return Err("read exceeds source payload slice".into());
        }
        self.payload.read_at(self.offset + offset, dst)
    }
}

struct IndexedInitializer {
    destination_offset: u64,
    destination_end: u64,
    slice: pwire::PayloadSlice,
}

struct IndexedStridedField {
    source: pwire::PayloadSlice,
    record_stride: u64,
    record_count: u64,
    destination_offset: u64,
    destination_stride: u64,
    source_offset: u64,
    nbytes: u64,
    inner_count: u64,
    inner_source_stride: u64,
    inner_destination_stride: u64,
    inner_dst_span: u64,
}

struct AllocationIndex {
    nbytes: u64,
    /// Sorted by `destination_offset`; validated disjoint by `schema::validate_rank`.
    initializers: Vec<IndexedInitializer>,
    strided_fields: Vec<intervals::Interval<IndexedStridedField>>,
}

struct LoadedRank {
    body: pwire::RankBody,
    catalog: pwire::PreparedWeightCatalog,
    views_by_name: BTreeMap<String, usize>,
    alloc_indices: Vec<AllocationIndex>,
}

struct PreparedCoreState {
    verified: protection::VerifiedCore,
    payloads: reader::PayloadFiles,
    deployment_index: usize,
    effective_tp: u32,
    preparation: PreparationManifest,
    ranks: BTreeMap<u32, LoadedRank>,
}

#[pyclass(module = "flare_heliopause")]
pub(crate) struct NativePreparedCore {
    state: PreparedCoreState,
}

#[pymethods]
impl NativePreparedCore {
    fn metadata(&self) -> PyResult<String> {
        build_metadata_json(&self.state)
            .map(|value| value.to_string())
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    fn read_view_bytes<'py>(
        &self,
        py: Python<'py>,
        rank: u32,
        name: String,
    ) -> PyResult<Bound<'py, PyByteArray>> {
        let len = view_byte_len(&self.state, rank, &name)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        PyByteArray::new_with(py, len, |dst| {
            py.detach(|| read_rank_view_into(&self.state, rank, &name, dst))
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
    }

    fn read_asset_bytes<'py>(
        &self,
        py: Python<'py>,
        name: String,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let len = frontend_asset_byte_len(&self.state, &name)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        PyBytes::new_with(py, len, |dst| {
            py.detach(|| read_frontend_asset_into(&self.state, &name, dst))
                .map_err(|error| PyValueError::new_err(error.to_string()))
        })
    }

    #[pyo3(signature = (table_index, plane, shard_index=None))]
    fn read_engram_plane<'py>(
        &self,
        py: Python<'py>,
        table_index: usize,
        plane: String,
        shard_index: Option<usize>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let slice = engram_plane_slice(&self.state, table_index, &plane, shard_index)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        let len = usize::try_from(slice.nbytes)
            .map_err(|_| PyValueError::new_err("Engram plane exceeds addressable host memory"))?;
        PyBytes::new_with(py, len, |dst| {
            py.detach(|| {
                let opened = BorrowedPayload::get(&self.state.payloads, slice)?;
                opened.read_at(0, dst)
            })
            .map_err(|error| PyValueError::new_err(error.to_string()))
        })
    }

    fn extract_assets(&self, py: Python<'_>, destination: String) -> PyResult<Vec<String>> {
        py.detach(|| extract_frontend_assets(&self.state, Path::new(&destination)))
            .map_err(|error| PyValueError::new_err(error.to_string()))
    }

    /// Delegate weight-reuse compatibility directly to `helios_core::runtime_core::compatible_for_weight_reuse`.
    fn weight_reuse_mismatch(&self, expected_manifest_json: String) -> PyResult<Option<String>> {
        let expected = parse_validated_preparation_manifest(&expected_manifest_json)
            .map_err(|error| PyValueError::new_err(error.to_string()))?;
        Ok(weight_reuse_mismatch_reason(
            &self.state.preparation,
            &expected,
        ))
    }

    fn check_weight_reuse_compatibility(&self, expected_manifest_json: String) -> PyResult<bool> {
        Ok(self
            .weight_reuse_mismatch(expected_manifest_json)?
            .is_none())
    }
}

#[pyfunction]
fn export_weight_reuse_mismatch(
    previous_manifest_json: String,
    expected_manifest_json: String,
) -> PyResult<Option<String>> {
    let previous = parse_validated_preparation_manifest(&previous_manifest_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let expected = parse_validated_preparation_manifest(&expected_manifest_json)
        .map_err(|error| PyValueError::new_err(error.to_string()))?;
    Ok(weight_reuse_mismatch_reason(&previous, &expected))
}

#[pyfunction]
#[pyo3(signature = (source, profiles, tensor_parallel=None, architecture=None, deployment=None))]
fn export_open_prepared_weights(
    py: Python<'_>,
    source: String,
    profiles: String,
    tensor_parallel: Option<u32>,
    architecture: Option<(i32, i32)>,
    deployment: Option<String>,
) -> PyResult<NativePreparedCore> {
    let arch = architecture.map(|(major, minor)| [major, minor]);
    py.detach(|| {
        open_prepared_core(
            Path::new(&source),
            &profiles,
            tensor_parallel,
            arch,
            deployment.as_deref(),
        )
    })
    .map(|state| NativePreparedCore { state })
    .map_err(|error| PyValueError::new_err(error.to_string()))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<NativePreparedCore>()?;
    module.add_function(wrap_pyfunction!(export_open_prepared_weights, module)?)?;
    module.add_function(wrap_pyfunction!(export_weight_reuse_mismatch, module)?)?;
    Ok(())
}

fn parse_validated_preparation_manifest(json: &str) -> Result<PreparationManifest> {
    let value: serde_json::Value = serde_json::from_str(json)?;
    let manifest: PreparationManifest = super::binding::message("PreparationManifest", &value)?;
    runtime_core::validate_preparation_manifest(&manifest)?;
    Ok(manifest)
}

fn weight_reuse_mismatch_reason(
    previous: &PreparationManifest,
    expected: &PreparationManifest,
) -> Option<String> {
    if runtime_core::compatible_for_weight_reuse(previous, expected) {
        return None;
    }
    if previous.recipe != expected.recipe
        || previous.checkpoint_repository != expected.checkpoint_repository
        || previous.checkpoint_revision != expected.checkpoint_revision
        || previous.local_checkpoint != expected.local_checkpoint
    {
        return Some("source core provenance differs from the requested rebuild manifest".into());
    }
    let target_scope = PreparationParameterScope::TargetWeight as i32;
    let prev_target: Vec<_> = previous
        .parameters
        .iter()
        .filter(|param| param.scope == target_scope)
        .collect();
    let exp_target: Vec<_> = expected
        .parameters
        .iter()
        .filter(|param| param.scope == target_scope)
        .collect();
    if prev_target != exp_target {
        return Some(
            "target weight conversion/packing parameters differ from the source core's prepared weights; re-export from checkpoint instead"
                .into(),
        );
    }
    Some(
        "draft weight parameters differ from the source core's prepared weights; re-export from checkpoint or disable incompatible draft options"
            .into(),
    )
}

fn normalized_tensor_parallel(body: &pwire::DeploymentBody) -> Result<u32> {
    schema::effective_tensor_parallel(body)
        .ok_or_else(|| invalid("deployment declares zero ranks or rank count exceeds u32"))
}

fn build_allocation_indices(rank: &pwire::RankBody) -> Result<Vec<AllocationIndex>> {
    let mut name_to_index = BTreeMap::new();
    let mut indices = Vec::with_capacity(rank.allocations.len());
    for (idx, alloc) in rank.allocations.iter().enumerate() {
        name_to_index.insert(alloc.name.as_str(), idx);
        indices.push(AllocationIndex {
            nbytes: alloc.nbytes,
            initializers: Vec::new(),
            strided_fields: Vec::new(),
        });
    }

    for init in &rank.initializers {
        let Some(&alloc_idx) = name_to_index.get(init.allocation.as_str()) else {
            continue;
        };
        let Some(slice) = init.source.as_ref().and_then(|u| u.slice.as_ref()) else {
            return Err(invalid("initializer has no source payload slice"));
        };
        let destination_end = init
            .destination_offset
            .checked_add(slice.nbytes)
            .ok_or_else(|| invalid("initializer destination range overflow"))?;
        indices[alloc_idx].initializers.push(IndexedInitializer {
            destination_offset: init.destination_offset,
            destination_end,
            slice: slice.clone(),
        });
    }
    for entry in &mut indices {
        entry
            .initializers
            .sort_unstable_by_key(|init| init.destination_offset);
    }

    for strided in &rank.strided_initializers {
        let Some(slice) = strided.source.as_ref().and_then(|u| u.slice.as_ref()) else {
            return Err(invalid("strided initializer has no source payload slice"));
        };
        if strided.record_count == 0 || strided.record_stride == 0 {
            return Err(invalid(
                "strided initializer must declare positive record_count and record_stride",
            ));
        }
        if schema::validate_strided_source(
            strided.record_stride,
            strided.record_count,
            slice.nbytes,
        )
        .is_none()
        {
            return Err(invalid(
                "strided initializer exceeds its source payload slice",
            ));
        }
        for field in &strided.fields {
            let Some(&alloc_idx) = name_to_index.get(field.allocation.as_str()) else {
                continue;
            };
            let alloc_extent = indices[alloc_idx].nbytes;
            let Some(validated) = schema::validate_strided_field_3d(
                strided.record_stride,
                strided.record_count,
                field.destination_offset,
                field.destination_stride,
                field.source_offset,
                field.nbytes,
                field.inner_count,
                field.inner_source_stride,
                field.inner_destination_stride,
                alloc_extent,
            ) else {
                return Err(invalid(
                    "strided initializer field geometry is invalid or exceeds allocation bounds",
                ));
            };
            let inner_dst_span = validated
                .inner_count
                .checked_sub(1)
                .and_then(|n| n.checked_mul(validated.inner_destination_stride))
                .and_then(|v| v.checked_add(field.nbytes))
                .ok_or_else(|| invalid("strided initializer inner destination span overflow"))?;
            let indexed = IndexedStridedField {
                source: slice.clone(),
                record_stride: strided.record_stride,
                record_count: strided.record_count,
                destination_offset: field.destination_offset,
                destination_stride: field.destination_stride,
                source_offset: field.source_offset,
                nbytes: field.nbytes,
                inner_count: validated.inner_count,
                inner_source_stride: validated.inner_source_stride,
                inner_destination_stride: validated.inner_destination_stride,
                inner_dst_span,
            };
            indices[alloc_idx].strided_fields.push(intervals::Interval::new(
                validated.destination_start,
                validated.destination_end,
                indexed,
            ));
        }
    }
    for entry in &mut indices {
        intervals::index(&mut entry.strided_fields);
    }

    Ok(indices)
}

fn parse_deployment_index(raw: &str) -> Option<usize> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    raw.parse::<usize>().ok()
}

fn select_deployments_by_selector(
    candidates: Vec<(usize, String, u32, Vec<i32>)>,
    deployment_selector: Option<&str>,
) -> Vec<(usize, String, u32, Vec<i32>)> {
    let Some(selector) = deployment_selector else {
        return candidates;
    };
    if let Some(raw_index) = selector.strip_prefix('#') {
        return parse_deployment_index(raw_index)
            .map(|parsed| {
                candidates
                    .into_iter()
                    .filter(|(index, _, _, _)| *index == parsed)
                    .collect()
            })
            .unwrap_or_default();
    }
    let by_id: Vec<_> = candidates
        .iter()
        .filter(|(_, dep_id, _, _)| !dep_id.is_empty() && dep_id == selector)
        .cloned()
        .collect();
    if !by_id.is_empty() {
        return by_id;
    }
    parse_deployment_index(selector)
        .map(|parsed| {
            candidates
                .into_iter()
                .filter(|(index, _, _, _)| *index == parsed)
                .collect()
        })
        .unwrap_or_default()
}

fn validate_import_format(version: u32) -> Result<()> {
    // Uncovered bytes are zero only if the index accounts for every initializer encoding.
    if version != 2 {
        return Err(invalid(format!(
            "prepared-weight import does not support payload core format {version}; expected format 2"
        )));
    }
    Ok(())
}

fn open_prepared_core(
    source: &Path,
    profiles: &str,
    tensor_parallel: Option<u32>,
    architecture: Option<[i32; 2]>,
    deployment_selector: Option<&str>,
) -> Result<PreparedCoreState> {
    if conversion::form(source)?.is_none() {
        return Err(invalid(
            "legacy core format is unsupported; re-export the model with Ignition",
        ));
    }
    let metadata = reader::Metadata::open(source)?;
    let publishers = super::conversion::payload_publishers(profiles)?;
    let catalog =
        protection::verify_metadata(&metadata, &publishers, protection::Selection::Catalog)?;
    validate_import_format(catalog.core().format_version)?;

    let mut all_deployments = Vec::new();
    for index in 0..catalog.deployment_count() {
        let body = catalog.deployment_body(index)?;
        let eff_tp = normalized_tensor_parallel(&body)?;
        all_deployments.push((
            index,
            body.deployment_id.clone(),
            eff_tp,
            body.architecture.clone(),
        ));
    }
    let mut matching: Vec<_> = select_deployments_by_selector(all_deployments, deployment_selector)
        .into_iter()
        .filter(|(_, _, eff_tp, arch_vec)| {
            tensor_parallel.is_none_or(|tp| *eff_tp == tp)
                && architecture.is_none_or(|arch| arch_vec.as_slice() == arch.as_slice())
        })
        .collect();
    if matching.is_empty() {
        return Err(invalid(
            "source core has no deployment matching the requested selector, tensor-parallel size, and architecture",
        ));
    }
    if matching.len() > 1 {
        let choices: Vec<String> = matching
            .iter()
            .map(|(idx, dep_id, tp, arch)| {
                let id_part = if dep_id.is_empty() {
                    format!("#{idx}")
                } else {
                    format!("{dep_id} (#{idx})")
                };
                if arch.len() == 2 {
                    format!("{id_part} tp={tp} sm{}.{}", arch[0], arch[1])
                } else {
                    format!("{id_part} tp={tp}")
                }
            })
            .collect();
        return Err(invalid(format!(
            "source core contains multiple deployments ({}); specify deployment, tensor_parallel, or architecture",
            choices.join(", ")
        )));
    }
    let (deployment_index, _, effective_tp, _) = matching.remove(0);

    // Promote the already-verified catalog without re-hashing or re-verifying the root envelope.
    let verified = catalog.into_deployment(deployment_index, None)?;
    let deployment = verified
        .deployment()
        .ok_or_else(|| invalid("verified core lacks selected deployment body"))?;

    #[allow(deprecated)]
    let preparation = runtime_core::resolve_preparation(
        deployment.preparation.as_ref(),
        deployment.rebuild.as_ref(),
    )?
    .ok_or_else(|| {
        invalid("selected deployment has no preparation or rebuild metadata for weight import")
    })?
    .into_owned();
    runtime_core::validate_preparation_manifest(&preparation)?;

    if verified.ranks().len() != effective_tp as usize {
        return Err(invalid(format!(
            "selected deployment declared {effective_tp} ranks, found {}",
            verified.ranks().len()
        )));
    }

    let mut ranks = BTreeMap::new();
    for rank_body in verified.ranks() {
        let rank_catalog = prepared_weights::catalog(rank_body)?
            .ok_or_else(|| {
                invalid(format!(
                    "rank {} lacks a prepared-weight catalog; re-export from checkpoint",
                    rank_body.rank
                ))
            })?
            .into_owned();
        schema::validate_rank_prepared_weights(rank_body, &rank_catalog)?;
        let mut views_by_name = BTreeMap::new();
        for (idx, view) in rank_catalog.views.iter().enumerate() {
            views_by_name.insert(view.name.clone(), idx);
        }
        let alloc_indices = build_allocation_indices(rank_body)?;
        if ranks
            .insert(
                rank_body.rank,
                LoadedRank {
                    body: rank_body.clone(),
                    catalog: rank_catalog,
                    views_by_name,
                    alloc_indices,
                },
            )
            .is_some()
        {
            return Err(invalid(format!(
                "duplicate rank {} in deployment",
                rank_body.rank
            )));
        }
    }
    for expected in 0..effective_tp {
        if !ranks.contains_key(&expected) {
            return Err(invalid(format!(
                "selected deployment is missing rank {expected}"
            )));
        }
    }

    let required = reader::required_payloads(&verified)?;
    let payloads = metadata.payloads(verified.catalog(), required.iter().map(Vec::as_slice))?;
    payloads.verify()?;

    Ok(PreparedCoreState {
        verified,
        payloads,
        deployment_index,
        effective_tp,
        preparation,
        ranks,
    })
}

fn scope_name(scope: i32) -> &'static str {
    match PreparationParameterScope::try_from(scope) {
        Ok(PreparationParameterScope::Deployment) => "deployment",
        Ok(PreparationParameterScope::Combine) => "combine",
        Ok(PreparationParameterScope::TargetWeight) => "target_weight",
        Ok(PreparationParameterScope::DraftWeight) => "draft_weight",
        _ => "unspecified",
    }
}

fn preparation_value_to_json(
    value: &runtime_core::wire::PreparationValue,
) -> Result<(&'static str, serde_json::Value, serde_json::Value)> {
    match value.value.as_ref() {
        Some(preparation_value::Value::BoolValue(v)) => Ok((
            "bool",
            serde_json::Value::Bool(*v),
            serde_json::json!({ "bool_value": *v }),
        )),
        Some(preparation_value::Value::IntValue(v)) => Ok((
            "int",
            serde_json::json!(*v),
            serde_json::json!({ "int_value": *v }),
        )),
        Some(preparation_value::Value::UintValue(v)) => Ok((
            "uint",
            serde_json::json!(*v),
            serde_json::json!({ "uint_value": *v }),
        )),
        Some(preparation_value::Value::FloatValue(v)) => {
            let num = serde_json::Number::from_f64(*v)
                .map(serde_json::Value::Number)
                .ok_or_else(|| invalid("non-finite float in preparation manifest"))?;
            Ok((
                "float",
                num.clone(),
                serde_json::json!({ "float_value": num }),
            ))
        }
        Some(preparation_value::Value::StringValue(v)) => Ok((
            "string",
            serde_json::Value::String(v.clone()),
            serde_json::json!({ "string_value": v }),
        )),
        Some(preparation_value::Value::ListValue(list)) => {
            let mut items = Vec::with_capacity(list.values.len());
            let mut proto_items = Vec::with_capacity(list.values.len());
            for item in &list.values {
                let (_, v, pv) = preparation_value_to_json(item)?;
                items.push(v);
                proto_items.push(pv);
            }
            Ok((
                "list",
                serde_json::Value::Array(items),
                serde_json::json!({ "list_value": { "values": proto_items } }),
            ))
        }
        None => Err(invalid("preparation parameter value is unset")),
    }
}

fn memory_name(memory: i32) -> &'static str {
    match runtime_core::wire::Memory::try_from(memory) {
        Ok(runtime_core::wire::Memory::Device) => "device",
        Ok(runtime_core::wire::Memory::MappedHost) => "mapped_host",
        Ok(runtime_core::wire::Memory::Peer) => "peer",
        _ => "unspecified",
    }
}

fn build_metadata_json(state: &PreparedCoreState) -> Result<serde_json::Value> {
    let core = state.verified.core();
    let deployment = state
        .verified
        .deployment()
        .ok_or_else(|| invalid("missing verified deployment"))?;

    let mut parameters = Vec::with_capacity(state.preparation.parameters.len());
    for param in &state.preparation.parameters {
        let value = param.value.as_ref().ok_or_else(|| {
            invalid(format!(
                "preparation parameter {:?} has no value",
                param.key
            ))
        })?;
        let (kind, json_val, proto_val) = preparation_value_to_json(value)?;
        parameters.push(serde_json::json!({
            "key": param.key,
            "scope": scope_name(param.scope),
            "kind": kind,
            "value": json_val,
            "proto_value": proto_val,
        }));
    }

    let publisher = core.publisher.as_ref().map(|pub_meta| {
        serde_json::json!({
            "namespace": pub_meta.namespace,
            "official_source": pub_meta.official_source,
            "development": pub_meta.development,
            "license_name": pub_meta.license_name,
            "license_link": pub_meta.license_link,
        })
    });

    let assets: Vec<serde_json::Value> = core
        .assets
        .iter()
        .map(|asset| {
            let nbytes = asset
                .payload
                .as_ref()
                .and_then(|u| u.slice.as_ref())
                .map_or(0, |s| s.nbytes);
            serde_json::json!({
                "name": asset.name,
                "nbytes": nbytes,
            })
        })
        .collect();

    let engram = deployment.engram.as_ref().map(|engram| {
        let tables: Vec<serde_json::Value> = engram
            .tables
            .iter()
            .map(|table| {
                let shards: Vec<serde_json::Value> = table
                    .shards
                    .iter()
                    .map(|shard| {
                        serde_json::json!({
                            "rank": shard.rank,
                            "first_row": shard.first_row,
                            "rows": shard.rows,
                            "weights_nbytes": shard.weights.as_ref().and_then(|u| u.slice.as_ref()).map(|s| s.nbytes),
                            "scales_nbytes": shard.scales.as_ref().and_then(|u| u.slice.as_ref()).map(|s| s.nbytes),
                        })
                    })
                    .collect();
                let hash = table.hash.as_ref().map(|h| {
                    serde_json::json!({
                        "method": h.method,
                        "orders": h.orders,
                        "multipliers": h.multipliers,
                        "primes": h.primes,
                        "offsets": h.offsets,
                    })
                });
                serde_json::json!({
                    "layer": table.layer,
                    "rows": table.rows,
                    "embedding_width": table.embedding_width,
                    "scale_block": table.scale_block,
                    "encoding": table.encoding,
                    "global_scale": table.global_scale,
                    "hash": hash,
                    "weights_nbytes": table.weights.as_ref().and_then(|u| u.slice.as_ref()).map(|s| s.nbytes),
                    "scales_nbytes": table.scales.as_ref().and_then(|u| u.slice.as_ref()).map(|s| s.nbytes),
                    "shards": shards,
                })
            })
            .collect();
        serde_json::json!({
            "token_map": engram.token_map,
            "pad_token_id": engram.pad_token_id,
            "compressed_vocabulary": engram.compressed_vocabulary,
            "tables": tables,
        })
    });

    let mut ranks = Vec::with_capacity(state.ranks.len());
    for (rank_id, loaded) in &state.ranks {
        let allocations: Vec<serde_json::Value> = loaded
            .body
            .allocations
            .iter()
            .enumerate()
            .map(|(index, alloc)| {
                serde_json::json!({
                    "index": index,
                    "name": alloc.name,
                    "nbytes": alloc.nbytes,
                    "alignment": alloc.alignment,
                    "memory": memory_name(alloc.memory),
                    "runtime_sized": alloc.sizing.is_some(),
                })
            })
            .collect();
        let views: Vec<serde_json::Value> = loaded
            .catalog
            .views
            .iter()
            .map(|view| {
                let alloc_name = loaded
                    .body
                    .allocations
                    .get(view.allocation as usize)
                    .map(|a| a.name.as_str())
                    .unwrap_or("");
                let packing = view.packing.as_ref().map(|p| {
                    serde_json::json!({
                        "format": p.format,
                        "block_size": p.block_size,
                        "group_size": p.group_size,
                        "scale_atom_rows": p.scale_atom_rows,
                        "tile_order": p.tile_order,
                        "row_rotation": p.row_rotation,
                        "locality_tile": p.locality_tile,
                    })
                });
                let sources: Vec<serde_json::Value> = view
                    .sources
                    .iter()
                    .map(|src| {
                        let ranges: Vec<[u64; 2]> =
                            src.ranges.iter().map(|r| [r.begin, r.end]).collect();
                        let pieces: Vec<serde_json::Value> = src
                            .pieces
                            .iter()
                            .map(|piece| {
                                serde_json::json!({
                                    "source_offset": piece.source_offset,
                                    "destination_offset": piece.destination_offset,
                                    "contiguous_bytes": piece.contiguous_bytes,
                                    "extents": piece.extents,
                                    "source_strides": piece.source_strides,
                                    "destination_strides": piece.destination_strides,
                                })
                            })
                            .collect();
                        serde_json::json!({
                            "tensor": src.tensor,
                            "ranges": ranges,
                            "concatenation_axis": src.concatenation_axis,
                            "pieces": pieces,
                            "piece_encoding": src.piece_encoding,
                        })
                    })
                    .collect();
                let padding: Vec<serde_json::Value> = view
                    .padding
                    .iter()
                    .map(|pad| {
                        serde_json::json!({
                            "offset": pad.offset,
                            "nbytes": pad.nbytes,
                            "fill_base64": STANDARD.encode(&pad.fill),
                        })
                    })
                    .collect();
                serde_json::json!({
                    "name": view.name,
                    "group": view.group,
                    "dtype": view.dtype,
                    "element_bytes": view.element_bytes,
                    "shape": view.shape,
                    "stride": view.stride,
                    "layout_type": view.layout_type,
                    "allocation": view.allocation,
                    "allocation_name": alloc_name,
                    "offset": view.offset,
                    "nbytes": view.nbytes,
                    "packing": packing,
                    "sources": sources,
                    "padding": padding,
                    "statistics_domain": view.statistics_domain,
                })
            })
            .collect();
        ranks.push(serde_json::json!({
            "rank": rank_id,
            "allocations": allocations,
            "prepared_weights": {
                "version": loaded.catalog.version,
                "views": views,
                "unavailable": loaded.catalog.unavailable,
            },
        }));
    }

    let served_names = deployment
        .contract
        .as_ref()
        .map(|contract| contract.served_names.clone())
        .unwrap_or_default();

    Ok(serde_json::json!({
        "model_identity": core.model_identity,
        "deployment_index": state.deployment_index,
        "deployment_id": deployment.deployment_id,
        "tensor_parallel": state.effective_tp,
        "architecture": deployment.architecture,
        "served_names": served_names,
        "publisher": publisher,
        "preparation": {
            "version": state.preparation.version,
            "recipe": state.preparation.recipe,
            "source_identity": state.preparation.source_identity,
            "checkpoint_repository": state.preparation.checkpoint_repository,
            "checkpoint_revision": state.preparation.checkpoint_revision,
            "local_checkpoint": state.preparation.local_checkpoint,
            "reproduction_args": state.preparation.reproduction_args,
            "parameters": parameters,
        },
        "assets": assets,
        "engram": engram,
        "ranks": ranks,
    }))
}

fn lookup_view<'a>(
    state: &'a PreparedCoreState,
    rank: u32,
    name: &str,
) -> Result<(&'a LoadedRank, &'a pwire::PreparedWeightView)> {
    let loaded = state
        .ranks
        .get(&rank)
        .ok_or_else(|| invalid(format!("deployment has no rank {rank}")))?;
    let &view_index = loaded.views_by_name.get(name).ok_or_else(|| {
        invalid(format!(
            "rank {rank} prepared-weight catalog has no view {name:?}"
        ))
    })?;
    Ok((loaded, &loaded.catalog.views[view_index]))
}

fn view_byte_len(state: &PreparedCoreState, rank: u32, name: &str) -> Result<usize> {
    let (_, view) = lookup_view(state, rank, name)?;
    if view.nbytes == 0 || view.nbytes > MAX_MATERIALIZE_BYTES {
        return Err(invalid(format!(
            "prepared weight view byte length {} is outside 1..={MAX_MATERIALIZE_BYTES}",
            view.nbytes
        )));
    }
    usize::try_from(view.nbytes)
        .map_err(|_| invalid("prepared weight view exceeds addressable host memory"))
}

fn read_rank_view_into(
    state: &PreparedCoreState,
    rank: u32,
    name: &str,
    dst: &mut [u8],
) -> Result<()> {
    let (loaded, view) = lookup_view(state, rank, name)?;
    let alloc_idx = loaded
        .alloc_indices
        .get(view.allocation as usize)
        .ok_or_else(|| invalid("prepared weight view references an absent allocation"))?;
    reconstruct_view_into(alloc_idx, view.offset, dst, |slice| {
        BorrowedPayload::get(&state.payloads, slice)
    })
}

/// Compute the inclusive `[first_inner, last_inner]` range of 3D inner runs within one record
/// starting at `dst_rec_start` that can overlap `[view_offset, view_end)`.
fn overlapping_inner_range(
    field: &IndexedStridedField,
    dst_rec_start: u64,
    view_offset: u64,
    view_end: u64,
) -> Option<(u64, u64)> {
    let dst_rec_end = dst_rec_start.checked_add(field.inner_dst_span)?;
    if dst_rec_end <= view_offset || dst_rec_start >= view_end {
        return None;
    }
    if field.inner_count == 1 {
        return Some((0, 0));
    }
    let first_inner = if view_offset <= dst_rec_start {
        0
    } else {
        (view_offset - dst_rec_start) / field.inner_destination_stride
    };
    let last_inner = ((view_end - 1 - dst_rec_start) / field.inner_destination_stride)
        .min(field.inner_count - 1);
    (first_inner <= last_inner).then_some((first_inner, last_inner))
}

/// Reconstruct exact bytes for `[view_offset .. view_offset + dst.len())` into `dst`.
///
/// Uncovered gaps remain zero-filled to match Helios runtime replay (`runtime_core::mod` /
/// `payload.rs`) and donor synthesis (`core::synthesis`). Uses the pre-indexed, offset-sorted
/// initializer list for `O(log N + k)` lookup, resolves each overlapping payload `Slice` once
/// outside strided record loops (avoiding per-record `BTreeMap` lookups and `fstat` syscalls),
/// and batches whole-record strided reads only when `records_per_chunk >= 2` (or multi-run 3D
/// records) and read amplification is bounded (`<= STRIDED_MAX_READ_AMPLIFICATION`).
fn reconstruct_view_into<R, F>(
    alloc: &AllocationIndex,
    view_offset: u64,
    dst: &mut [u8],
    mut open_slice: F,
) -> Result<()>
where
    R: SliceRead,
    F: FnMut(&pwire::PayloadSlice) -> helios_core::Result<R>,
{
    let view_nbytes = dst.len() as u64;
    if view_nbytes == 0 || view_nbytes > MAX_MATERIALIZE_BYTES {
        return Err(invalid(format!(
            "prepared weight view byte length {view_nbytes} is outside 1..={MAX_MATERIALIZE_BYTES}"
        )));
    }
    let view_end = view_offset
        .checked_add(view_nbytes)
        .ok_or_else(|| invalid("prepared weight view range overflow"))?;
    if view_end > alloc.nbytes {
        return Err(invalid(format!(
            "prepared weight view [{view_offset}..{view_end}) exceeds allocation ({} bytes)",
            alloc.nbytes
        )));
    }

    dst.fill(0);

    // Binary search for the first initializer whose `destination_end > view_offset`.
    let first_init = alloc
        .initializers
        .partition_point(|init| init.destination_end <= view_offset);
    for init in &alloc.initializers[first_init..] {
        if init.destination_offset >= view_end {
            break;
        }
        let overlap_start = init.destination_offset.max(view_offset);
        let overlap_end = init.destination_end.min(view_end);
        if overlap_start >= overlap_end {
            continue;
        }
        let copy_len = usize::try_from(overlap_end - overlap_start)
            .map_err(|_| invalid("initializer overlap exceeds usize"))?;
        let src_offset = overlap_start - init.destination_offset;
        let dst_offset = usize::try_from(overlap_start - view_offset)
            .map_err(|_| invalid("view destination offset exceeds usize"))?;
        let opened = open_slice(&init.slice)?;
        opened.read_at(src_offset, &mut dst[dst_offset..dst_offset + copy_len])?;
    }

    let mut chunk_buf: Vec<u8> = Vec::new();
    let mut scatter = |field: &IndexedStridedField| -> Result<()> {
        let first_rec = if view_offset <= field.destination_offset {
            0
        } else {
            (view_offset - field.destination_offset) / field.destination_stride
        };
        let last_rec = ((view_end - 1 - field.destination_offset) / field.destination_stride)
            .min(field.record_count - 1);
        if first_rec > last_rec {
            return Ok(());
        }

        // Bind the signed subrange once for both direct and batched reads.
        let opened = open_slice(&field.source)?;

        let useful_bytes_per_record = field.nbytes.saturating_mul(field.inner_count);
        let record_span = last_rec - first_rec + 1;
        let total_runs = record_span.saturating_mul(field.inner_count);
        let total_batch_read_bytes = record_span.saturating_mul(field.record_stride);
        let can_batch = total_runs > 1
            && field.record_stride <= STRIDED_CHUNK_BYTES / 2
            && field.record_stride
                <= useful_bytes_per_record.saturating_mul(STRIDED_MAX_READ_AMPLIFICATION)
            && total_batch_read_bytes <= view_nbytes.saturating_mul(STRIDED_MAX_READ_AMPLIFICATION);

        if !can_batch {
            // Stream overlapping field runs directly from the pre-opened slice with zero staging
            // allocation and zero whole-record read amplification.
            for rec in first_rec..=last_rec {
                let dst_rec_start = field
                    .destination_offset
                    .checked_add(
                        rec.checked_mul(field.destination_stride)
                            .ok_or_else(|| invalid("strided destination offset overflow"))?,
                    )
                    .ok_or_else(|| invalid("strided destination offset overflow"))?;
                let Some((first_inner, last_inner)) =
                    overlapping_inner_range(field, dst_rec_start, view_offset, view_end)
                else {
                    continue;
                };
                let src_rec_base = rec
                    .checked_mul(field.record_stride)
                    .and_then(|v| v.checked_add(field.source_offset))
                    .ok_or_else(|| invalid("strided source offset overflow"))?;
                for inner in first_inner..=last_inner {
                    let dst_run_start = dst_rec_start
                        .checked_add(
                            inner
                                .checked_mul(field.inner_destination_stride)
                                .ok_or_else(|| invalid("strided inner destination overflow"))?,
                        )
                        .ok_or_else(|| invalid("strided inner destination overflow"))?;
                    let dst_run_end = dst_run_start
                        .checked_add(field.nbytes)
                        .ok_or_else(|| invalid("strided destination end overflow"))?;
                    let overlap_start = dst_run_start.max(view_offset);
                    let overlap_end = dst_run_end.min(view_end);
                    if overlap_start >= overlap_end {
                        continue;
                    }
                    let copy_len = usize::try_from(overlap_end - overlap_start)
                        .map_err(|_| invalid("strided field overlap exceeds usize"))?;
                    let src_offset = src_rec_base
                        .checked_add(
                            inner
                                .checked_mul(field.inner_source_stride)
                                .ok_or_else(|| invalid("strided inner source overflow"))?,
                        )
                        .and_then(|v| v.checked_add(overlap_start - dst_run_start))
                        .ok_or_else(|| invalid("strided source offset overflow"))?;
                    let dst_offset = usize::try_from(overlap_start - view_offset)
                        .map_err(|_| invalid("strided destination offset exceeds usize"))?;
                    opened.read_at(src_offset, &mut dst[dst_offset..dst_offset + copy_len])?;
                }
            }
            return Ok(());
        }

        // Batch whole records into chunked reads (strictly <= STRIDED_CHUNK_BYTES, with
        // records_per_chunk >= 2 and bounded read amplification).
        let records_per_chunk = STRIDED_CHUNK_BYTES / field.record_stride;
        let mut cursor = first_rec;
        while cursor <= last_rec {
            let batch_end = cursor.saturating_add(records_per_chunk - 1).min(last_rec);
            let batch_records = batch_end - cursor + 1;
            let batch_bytes = batch_records
                .checked_mul(field.record_stride)
                .ok_or_else(|| invalid("strided batch byte length overflow"))?;
            let batch_len =
                usize::try_from(batch_bytes).map_err(|_| invalid("strided batch exceeds usize"))?;
            let batch_src_offset = cursor
                .checked_mul(field.record_stride)
                .ok_or_else(|| invalid("strided batch source offset overflow"))?;
            if chunk_buf.len() < batch_len {
                chunk_buf.resize(batch_len, 0);
            }
            opened.read_at(batch_src_offset, &mut chunk_buf[..batch_len])?;

            for rec in cursor..=batch_end {
                let dst_rec_start = field
                    .destination_offset
                    .checked_add(
                        rec.checked_mul(field.destination_stride)
                            .ok_or_else(|| invalid("strided destination offset overflow"))?,
                    )
                    .ok_or_else(|| invalid("strided destination offset overflow"))?;
                let Some((first_inner, last_inner)) =
                    overlapping_inner_range(field, dst_rec_start, view_offset, view_end)
                else {
                    continue;
                };
                let local_rec_base = (rec - cursor)
                    .checked_mul(field.record_stride)
                    .and_then(|v| v.checked_add(field.source_offset))
                    .ok_or_else(|| invalid("strided chunk offset overflow"))?;
                for inner in first_inner..=last_inner {
                    let dst_run_start = dst_rec_start
                        .checked_add(
                            inner
                                .checked_mul(field.inner_destination_stride)
                                .ok_or_else(|| invalid("strided inner destination overflow"))?,
                        )
                        .ok_or_else(|| invalid("strided inner destination overflow"))?;
                    let dst_run_end = dst_run_start
                        .checked_add(field.nbytes)
                        .ok_or_else(|| invalid("strided destination end overflow"))?;
                    let overlap_start = dst_run_start.max(view_offset);
                    let overlap_end = dst_run_end.min(view_end);
                    if overlap_start >= overlap_end {
                        continue;
                    }
                    let copy_len = usize::try_from(overlap_end - overlap_start)
                        .map_err(|_| invalid("strided field overlap exceeds usize"))?;
                    let local_src =
                        usize::try_from(
                            local_rec_base
                                .checked_add(
                                    inner.checked_mul(field.inner_source_stride).ok_or_else(
                                        || invalid("strided inner chunk offset overflow"),
                                    )?,
                                )
                                .and_then(|v| v.checked_add(overlap_start - dst_run_start))
                                .ok_or_else(|| invalid("strided chunk offset overflow"))?,
                        )
                        .map_err(|_| invalid("strided chunk offset exceeds usize"))?;
                    let dst_offset = usize::try_from(overlap_start - view_offset)
                        .map_err(|_| invalid("strided destination offset exceeds usize"))?;
                    dst[dst_offset..dst_offset + copy_len]
                        .copy_from_slice(&chunk_buf[local_src..local_src + copy_len]);
                }
            }
            cursor = match batch_end.checked_add(1) {
                Some(next) => next,
                None => break,
            };
        }
        Ok(())
    };
    intervals::visit(&alloc.strided_fields, view_offset, view_end, &mut scatter)
}

fn frontend_asset_slice<'a>(
    state: &'a PreparedCoreState,
    name: &str,
) -> Result<&'a pwire::PayloadSlice> {
    let asset = state
        .verified
        .core()
        .assets
        .iter()
        .find(|asset| asset.name == name)
        .ok_or_else(|| invalid(format!("core has no frontend asset {name:?}")))?;
    let slice = asset
        .payload
        .as_ref()
        .and_then(|u| u.slice.as_ref())
        .ok_or_else(|| invalid(format!("frontend asset {name:?} has no payload slice")))?;
    if slice.nbytes > MAX_ASSET_BYTES {
        return Err(invalid(format!(
            "frontend asset {name:?} size {} exceeds limit {MAX_ASSET_BYTES}",
            slice.nbytes
        )));
    }
    Ok(slice)
}

fn frontend_asset_byte_len(state: &PreparedCoreState, name: &str) -> Result<usize> {
    let slice = frontend_asset_slice(state, name)?;
    usize::try_from(slice.nbytes)
        .map_err(|_| invalid("frontend asset exceeds addressable host memory"))
}

fn read_frontend_asset_into(state: &PreparedCoreState, name: &str, dst: &mut [u8]) -> Result<()> {
    let slice = frontend_asset_slice(state, name)?;
    let opened = BorrowedPayload::get(&state.payloads, slice)?;
    opened.read_at(0, dst)?;
    Ok(())
}

fn engram_plane_slice<'a>(
    state: &'a PreparedCoreState,
    table_index: usize,
    plane: &str,
    shard_index: Option<usize>,
) -> Result<&'a pwire::PayloadSlice> {
    let deployment = state
        .verified
        .deployment()
        .ok_or_else(|| invalid("missing verified deployment"))?;
    let engram = deployment
        .engram
        .as_ref()
        .ok_or_else(|| invalid("selected deployment has no Engram embedding catalog"))?;
    let table = engram
        .tables
        .get(table_index)
        .ok_or_else(|| invalid(format!("Engram table index {table_index} is out of range")))?;
    let payload_use = match shard_index {
        None => match plane {
            "weights" => table.weights.as_ref(),
            "scales" => table.scales.as_ref(),
            other => {
                return Err(invalid(format!(
                    "unknown Engram plane {other:?}; expected 'weights' or 'scales'"
                )));
            }
        },
        Some(idx) => {
            let shard = table
                .shards
                .get(idx)
                .ok_or_else(|| invalid(format!("Engram shard index {idx} is out of range")))?;
            match plane {
                "weights" => shard.weights.as_ref(),
                "scales" => shard.scales.as_ref(),
                other => {
                    return Err(invalid(format!(
                        "unknown Engram plane {other:?}; expected 'weights' or 'scales'"
                    )));
                }
            }
        }
    }
    .ok_or_else(|| invalid(format!("Engram table {table_index} lacks plane {plane:?}")))?;
    let slice = payload_use
        .slice
        .as_ref()
        .ok_or_else(|| invalid("Engram plane has no payload slice"))?;
    if slice.nbytes > MAX_MATERIALIZE_BYTES {
        return Err(invalid(format!(
            "Engram plane size {} exceeds limit {MAX_MATERIALIZE_BYTES}",
            slice.nbytes
        )));
    }
    Ok(slice)
}

fn validate_asset_relative_path(name: &str) -> Result<&Path> {
    if name.is_empty() || name.contains('\\') || name.contains('\0') {
        return Err(invalid(format!("invalid frontend asset name {name:?}")));
    }
    let path = Path::new(name);
    if path.is_absolute() {
        return Err(invalid(format!(
            "frontend asset name must be relative: {name:?}"
        )));
    }
    let mut has_normal = false;
    for component in path.components() {
        match component {
            Component::Normal(_) => has_normal = true,
            _ => {
                return Err(invalid(format!(
                    "frontend asset name contains disallowed path component: {name:?}"
                )));
            }
        }
    }
    if !has_normal {
        return Err(invalid(format!("invalid frontend asset name {name:?}")));
    }
    Ok(path)
}

fn reject_symlink_path(path: &Path, message: &str) -> Result<bool> {
    match std::fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(invalid(message.to_string()));
            }
            Ok(true)
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(false),
        Err(err) => Err(err.into()),
    }
}

fn extract_frontend_assets(state: &PreparedCoreState, destination: &Path) -> Result<Vec<String>> {
    use std::io::Write as _;
    // Use symlink_metadata directly so dangling symlinks are also rejected with the symlink error.
    reject_symlink_path(
        destination,
        "asset extraction destination must not be a symlink",
    )?;
    std::fs::create_dir_all(destination)?;
    let mut written = Vec::with_capacity(state.verified.core().assets.len());
    for asset in &state.verified.core().assets {
        let rel = validate_asset_relative_path(&asset.name)?;
        let mut cursor = destination.to_path_buf();
        if let Some(parent) = rel.parent() {
            for part in parent.components() {
                cursor.push(part);
                let exists = reject_symlink_path(
                    &cursor,
                    &format!(
                        "refusing to traverse symlink directory while extracting {:?}",
                        asset.name
                    ),
                )?;
                if !exists {
                    std::fs::create_dir(&cursor)?;
                }
            }
        }
        let target = destination.join(rel);
        let len = frontend_asset_byte_len(state, &asset.name)?;
        let mut bytes = vec![0u8; len];
        read_frontend_asset_into(state, &asset.name, &mut bytes)?;
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)?;
        file.write_all(&bytes)?;
        written.push(asset.name.clone());
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn borrowed_reads_respect_payload_and_signed_subrange_bounds() {
        use std::io::Write;
        use std::sync::Arc;

        let mut file = tempfile::tempfile().unwrap();
        file.write_all(b"abcdefghij").unwrap();
        let payload = container::Slice::new(Arc::new(file), 2, 6).unwrap();
        let view = BorrowedPayload::new(&payload, 1, 3).unwrap();
        let mut bytes = [0; 2];
        view.read_at(1, &mut bytes).unwrap();
        assert_eq!(&bytes, b"ef");
        assert!(view.read_at(2, &mut bytes).is_err());
        assert!(view.read_at(u64::MAX, &mut bytes).is_err());
        assert!(BorrowedPayload::new(&payload, 5, 2).is_err());
        assert!(BorrowedPayload::new(&payload, u64::MAX, 2).is_err());
    }

    #[test]
    fn prepared_weight_import_accepts_only_payload_format_two() {
        validate_import_format(2).unwrap();
        for version in [0, 1, 3, u32::MAX] {
            let error = validate_import_format(version).unwrap_err().to_string();
            assert!(error.contains(&format!("payload core format {version}")));
        }
    }

    fn make_payload_use(id: u8, offset: u64, nbytes: u64) -> pwire::PayloadUse {
        pwire::PayloadUse {
            role: pwire::PayloadRole::Weights as i32,
            slice: Some(pwire::PayloadSlice {
                payload_id: vec![id; 32],
                offset,
                nbytes,
            }),
        }
    }

    struct TestSliceReader<'a, F> {
        slice: pwire::PayloadSlice,
        read_fn: &'a std::cell::RefCell<F>,
    }

    impl<F> SliceRead for TestSliceReader<'_, F>
    where
        F: FnMut(&pwire::PayloadSlice, u64, &mut [u8]) -> helios_core::Result<()>,
    {
        fn read_at(&self, offset: u64, dst: &mut [u8]) -> helios_core::Result<()> {
            (self.read_fn.borrow_mut())(&self.slice, offset, dst)
        }
    }

    fn reconstruct_for_test_counting<F>(
        rank: &pwire::RankBody,
        allocation: &str,
        view_offset: u64,
        view_nbytes: u64,
        read_slice: F,
    ) -> Result<(Vec<u8>, usize)>
    where
        F: FnMut(&pwire::PayloadSlice, u64, &mut [u8]) -> helios_core::Result<()>,
    {
        let indices = build_allocation_indices(rank)?;
        let alloc_idx = rank
            .allocations
            .iter()
            .position(|a| a.name == allocation)
            .ok_or_else(|| invalid(format!("allocation {allocation:?} is absent from rank")))?;
        let mut out = vec![0u8; view_nbytes as usize];
        let read_cell = std::cell::RefCell::new(read_slice);
        let mut open_calls = 0usize;
        reconstruct_view_into(&indices[alloc_idx], view_offset, &mut out, |slice| {
            open_calls += 1;
            Ok(TestSliceReader {
                slice: slice.clone(),
                read_fn: &read_cell,
            })
        })?;
        Ok((out, open_calls))
    }

    fn reconstruct_for_test<F>(
        rank: &pwire::RankBody,
        allocation: &str,
        view_offset: u64,
        view_nbytes: u64,
        read_slice: F,
    ) -> Result<Vec<u8>>
    where
        F: FnMut(&pwire::PayloadSlice, u64, &mut [u8]) -> helios_core::Result<()>,
    {
        reconstruct_for_test_counting(rank, allocation, view_offset, view_nbytes, read_slice)
            .map(|(out, _)| out)
    }

    #[test]
    fn reconstruct_view_bytes_handles_multiple_initializers_padding_and_zero_elided_gaps() {
        let payload_a: Vec<u8> = (0u8..16).collect();
        let payload_b: Vec<u8> = (100u8..116).collect();
        let store: HashMap<Vec<u8>, Vec<u8>> =
            [(vec![1u8; 32], payload_a), (vec![2u8; 32], payload_b)]
                .into_iter()
                .collect();

        let rank = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: 64,
                alignment: 256,
                ..Default::default()
            }],
            initializers: vec![
                // Intentionally unsorted to verify offset-sorted indexing.
                pwire::Initializer {
                    allocation: "w".into(),
                    destination_offset: 16,
                    source: Some(make_payload_use(2, 0, 12)),
                },
                pwire::Initializer {
                    allocation: "w".into(),
                    destination_offset: 4,
                    source: Some(make_payload_use(1, 2, 8)),
                },
            ],
            ..Default::default()
        };

        // Uncovered gaps remain zero-filled (matching Helios runtime replay and synthesis, which
        // treat `WeightPadding` as provenance metadata and zero-fill uncovered allocation gaps).
        let (bytes, open_calls) =
            reconstruct_for_test_counting(&rank, "w", 8, 12, |slice, offset, dst| {
                let src = &store[&slice.payload_id];
                let start = (slice.offset + offset) as usize;
                dst.copy_from_slice(&src[start..start + dst.len()]);
                Ok(())
            })
            .unwrap();
        assert_eq!(open_calls, 2);
        assert_eq!(bytes, vec![6, 7, 8, 9, 0, 0, 0, 0, 100, 101, 102, 103]);
    }

    #[test]
    fn reconstruct_view_bytes_scatters_strided_initializers_in_one_batched_read() {
        let payload: Vec<u8> = (0u8..3)
            .flat_map(|r| (0u8..6).map(move |c| r * 10 + c))
            .collect();
        let rank = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: 64,
                alignment: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(make_payload_use(3, 0, payload.len() as u64)),
                record_stride: 6,
                record_count: 3,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 4,
                    destination_stride: 8,
                    source_offset: 1,
                    nbytes: 4,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        };
        let mut read_calls = 0usize;
        let bytes = reconstruct_for_test(&rank, "w", 6, 16, |slice, offset, dst| {
            read_calls += 1;
            let start = (slice.offset + offset) as usize;
            dst.copy_from_slice(&payload[start..start + dst.len()]);
            Ok(())
        })
        .unwrap();
        assert_eq!(
            read_calls, 1,
            "all 3 records must batch into one chunked read"
        );
        assert_eq!(
            bytes,
            vec![3, 4, 0, 0, 0, 0, 11, 12, 13, 14, 0, 0, 0, 0, 21, 22]
        );
    }

    #[test]
    fn reconstruct_view_bytes_rejects_out_of_bounds_zero_length_and_zero_strided_params() {
        let rank = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: 16,
                alignment: 256,
                ..Default::default()
            }],
            ..Default::default()
        };
        assert!(reconstruct_for_test(&rank, "w", 0, 0, |_, _, _| Ok(())).is_err());
        assert!(reconstruct_for_test(&rank, "w", 12, 8, |_, _, _| Ok(())).is_err());
        assert!(reconstruct_for_test(&rank, "missing", 0, 4, |_, _, _| Ok(())).is_err());

        let mut zero_count = rank.clone();
        zero_count
            .strided_initializers
            .push(pwire::StridedInitializer {
                source: Some(make_payload_use(4, 0, 16)),
                record_stride: 4,
                record_count: 0,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 0,
                    destination_stride: 4,
                    source_offset: 0,
                    nbytes: 4,
                    ..Default::default()
                }],
            });
        assert!(reconstruct_for_test(&zero_count, "w", 0, 8, |_, _, _| Ok(())).is_err());

        let mut zero_stride = rank;
        zero_stride
            .strided_initializers
            .push(pwire::StridedInitializer {
                source: Some(make_payload_use(5, 0, 16)),
                record_stride: 4,
                record_count: 1,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 0,
                    destination_stride: 0,
                    source_offset: 0,
                    nbytes: 4,
                    ..Default::default()
                }],
            });
        assert!(reconstruct_for_test(&zero_stride, "w", 0, 8, |_, _, _| Ok(())).is_err());
    }

    #[test]
    fn normalized_tensor_parallel_maps_zero_to_rank_count() {
        let mut body = pwire::DeploymentBody {
            tensor_parallel: 0,
            ranks: vec![
                pwire::RankCommitment::default(),
                pwire::RankCommitment::default(),
            ],
            ..Default::default()
        };
        assert_eq!(normalized_tensor_parallel(&body).unwrap(), 2);
        body.tensor_parallel = 4;
        assert_eq!(normalized_tensor_parallel(&body).unwrap(), 4);
        body.tensor_parallel = 0;
        body.ranks.clear();
        assert!(normalized_tensor_parallel(&body).is_err());
    }

    #[test]
    fn validate_asset_relative_path_rejects_traversal_and_absolute_paths() {
        assert!(validate_asset_relative_path("tokenizer").is_ok());
        assert!(validate_asset_relative_path("sub/tokenizer.json").is_ok());
        assert!(validate_asset_relative_path("").is_err());
        assert!(validate_asset_relative_path("/etc/passwd").is_err());
        assert!(validate_asset_relative_path("../escape").is_err());
        assert!(validate_asset_relative_path("a/../b").is_err());
        assert!(validate_asset_relative_path("a\\b").is_err());
    }

    #[test]
    fn reconstruct_view_bytes_streams_oversized_strided_records_without_chunk_allocation() {
        let huge_stride = STRIDED_CHUNK_BYTES + 1024;
        let rank = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: 32,
                alignment: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(make_payload_use(6, 0, huge_stride * 2)),
                record_stride: huge_stride,
                record_count: 2,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 0,
                    destination_stride: 8,
                    source_offset: 128,
                    nbytes: 4,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        };
        let mut max_read_len = 0usize;
        let bytes = reconstruct_for_test(&rank, "w", 0, 16, |_slice, offset, dst| {
            max_read_len = max_read_len.max(dst.len());
            if offset == 128 {
                dst.copy_from_slice(&[1, 2, 3, 4]);
            } else if offset == huge_stride + 128 {
                dst.copy_from_slice(&[5, 6, 7, 8]);
            } else {
                panic!("unexpected source offset {offset}");
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(
            max_read_len, 4,
            "must read only the 4-byte field, never the full record"
        );
        assert_eq!(bytes, vec![1, 2, 3, 4, 0, 0, 0, 0, 5, 6, 7, 8, 0, 0, 0, 0]);
    }

    #[test]
    fn reconstruct_view_bytes_handles_3d_strided_fields_and_avoids_sparse_read_amplification() {
        // 1. 3D StridedField: 2 outer records, each containing 3 inner runs of 2 bytes with
        //    inner_source_stride=4 and inner_destination_stride=3, record_stride=16,
        //    destination_stride=12.
        let mut payload_3d = vec![0u8; 32];
        // Record 0 (src base 2): inner 0 @ [2..4], inner 1 @ [6..8], inner 2 @ [10..12]
        payload_3d[2..4].copy_from_slice(&[10, 11]);
        payload_3d[6..8].copy_from_slice(&[12, 13]);
        payload_3d[10..12].copy_from_slice(&[14, 15]);
        // Record 1 (src base 18): inner 0 @ [18..20], inner 1 @ [22..24], inner 2 @ [26..28]
        payload_3d[18..20].copy_from_slice(&[20, 21]);
        payload_3d[22..24].copy_from_slice(&[22, 23]);
        payload_3d[26..28].copy_from_slice(&[24, 25]);
        let rank_3d = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: 32,
                alignment: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(make_payload_use(7, 0, payload_3d.len() as u64)),
                record_stride: 16,
                record_count: 2,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 2,
                    destination_stride: 12,
                    source_offset: 2,
                    nbytes: 2,
                    inner_count: 3,
                    inner_source_stride: 4,
                    inner_destination_stride: 3,
                }],
            }],
            ..Default::default()
        };
        let mut read_calls_3d = 0usize;
        // View [3..22) starts mid-inner-run-0 of rec 0 and ends inside rec 1 inner-run-2.
        let (bytes_3d, open_calls_3d) =
            reconstruct_for_test_counting(&rank_3d, "w", 3, 19, |slice, offset, dst| {
                read_calls_3d += 1;
                let start = (slice.offset + offset) as usize;
                dst.copy_from_slice(&payload_3d[start..start + dst.len()]);
                Ok(())
            })
            .unwrap();
        assert_eq!(open_calls_3d, 1);
        assert_eq!(read_calls_3d, 1, "dense 3D records batch into one read");
        // Full allocation bytes:
        // [0..2]=0, [2..4]=[10,11], [4]=0, [5..7]=[12,13], [7]=0, [8..10]=[14,15], [10..14]=0,
        // [14..16]=[20,21], [16]=0, [17..19]=[22,23], [19]=0, [20..22]=[24,25]
        assert_eq!(
            bytes_3d,
            vec![
                11, 0, 12, 13, 0, 14, 15, 0, 0, 0, 0, 20, 21, 0, 22, 23, 0, 24, 25
            ]
        );

        // 2. Sparse strided field (record_stride = 1 MiB, nbytes = 4 KiB, record_count = 8):
        //    must open the slice once (zero per-record fstat) and read only 8 * 4 KiB directly
        //    rather than 8 MiB of whole records.
        let sparse_stride = 1024 * 1024u64;
        let field_bytes = 4096u64;
        let record_count = 8u64;
        let rank_sparse = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: record_count * field_bytes,
                alignment: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(make_payload_use(8, 0, sparse_stride * record_count)),
                record_stride: sparse_stride,
                record_count,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 0,
                    destination_stride: field_bytes,
                    source_offset: 512,
                    nbytes: field_bytes,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        };
        let mut total_read = 0usize;
        let mut max_read = 0usize;
        let mut read_calls = 0usize;
        let (sparse_out, open_calls) = reconstruct_for_test_counting(
            &rank_sparse,
            "w",
            0,
            record_count * field_bytes,
            |_slice, offset, dst| {
                read_calls += 1;
                total_read += dst.len();
                max_read = max_read.max(dst.len());
                let rec = ((offset - 512) / sparse_stride) as u8;
                dst.fill(rec + 1);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(
            open_calls, 1,
            "slice must be resolved once outside record loop"
        );
        assert_eq!(read_calls, record_count as usize);
        assert_eq!(max_read, field_bytes as usize);
        assert_eq!(total_read, (record_count * field_bytes) as usize);
        for rec in 0..record_count as usize {
            assert!(
                sparse_out[rec * 4096..(rec + 1) * 4096]
                    .iter()
                    .all(|&b| b == rec as u8 + 1)
            );
        }

        // 3. Record stride > STRIDED_CHUNK_BYTES / 2 (3 MiB, 2 records) must also take the direct
        //    path without allocating a whole-record staging buffer (records_per_chunk would be 1).
        let mid_stride = 3 * 1024 * 1024u64;
        let mid_field = 2 * 1024 * 1024u64;
        let rank_mid = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: 2 * mid_field,
                alignment: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(make_payload_use(9, 0, mid_stride * 2)),
                record_stride: mid_stride,
                record_count: 2,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 0,
                    destination_stride: mid_field,
                    source_offset: 64,
                    nbytes: mid_field,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        };
        let mut mid_max_read = 0usize;
        let (_, mid_open_calls) = reconstruct_for_test_counting(
            &rank_mid,
            "w",
            0,
            2 * mid_field,
            |_slice, _offset, dst| {
                mid_max_read = mid_max_read.max(dst.len());
                dst.fill(0x55);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(mid_open_calls, 1);
        assert_eq!(mid_max_read, mid_field as usize);

        // 4. Tiny partial view (8 bytes) straddling two dense 1 MiB records must take the direct
        //    path (reading 8 bytes total, never 2 MiB) while still opening the slice once.
        let dense_stride = 1024 * 1024u64;
        let rank_partial = pwire::RankBody {
            allocations: vec![pwire::Allocation {
                name: "w".into(),
                nbytes: dense_stride * 2,
                alignment: 256,
                ..Default::default()
            }],
            strided_initializers: vec![pwire::StridedInitializer {
                source: Some(make_payload_use(10, 0, dense_stride * 2)),
                record_stride: dense_stride,
                record_count: 2,
                fields: vec![pwire::StridedField {
                    allocation: "w".into(),
                    destination_offset: 0,
                    destination_stride: dense_stride,
                    source_offset: 0,
                    nbytes: dense_stride,
                    ..Default::default()
                }],
            }],
            ..Default::default()
        };
        let mut partial_total_read = 0usize;
        let (partial_bytes, partial_open_calls) = reconstruct_for_test_counting(
            &rank_partial,
            "w",
            dense_stride - 4,
            8,
            |_slice, offset, dst| {
                partial_total_read += dst.len();
                if offset == dense_stride - 4 {
                    dst.copy_from_slice(&[1, 2, 3, 4]);
                } else if offset == dense_stride {
                    dst.copy_from_slice(&[5, 6, 7, 8]);
                } else {
                    panic!("unexpected partial source offset {offset}");
                }
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(partial_open_calls, 1);
        assert_eq!(partial_total_read, 8);
        assert_eq!(partial_bytes, vec![1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn select_deployments_prefers_exact_id_and_supports_hash_index_syntax() {
        let candidates = vec![
            (0usize, "1".to_string(), 1u32, vec![12, 0]),
            (1usize, "decode".to_string(), 1u32, vec![12, 0]),
            (2usize, "".to_string(), 2u32, vec![12, 0]),
        ];
        // Exact deployment_id "1" wins unambiguously over index #1.
        let by_id = select_deployments_by_selector(candidates.clone(), Some("1"));
        assert_eq!(by_id.len(), 1);
        assert_eq!(by_id[0].0, 0);

        // Explicit #1 selects index #1 even when index #0 has deployment_id == "1".
        let by_hash = select_deployments_by_selector(candidates.clone(), Some("#1"));
        assert_eq!(by_hash.len(), 1);
        assert_eq!(by_hash[0].0, 1);

        // Plain numeric index still works when no deployment_id matches.
        let by_plain_idx = select_deployments_by_selector(candidates.clone(), Some("2"));
        assert_eq!(by_plain_idx.len(), 1);
        assert_eq!(by_plain_idx[0].0, 2);

        // Filtering by tp AFTER selector ensures --deployment 1 + --tp 2 rejects rather than
        // falling back to index #1 when deployment #0 owns id "1" on tp=1.
        let filtered_after: Vec<_> = select_deployments_by_selector(candidates.clone(), Some("1"))
            .into_iter()
            .filter(|(_, _, tp, _)| *tp == 2)
            .collect();
        assert!(filtered_after.is_empty());

        // Non-digit prefixes and empty hash are rejected cleanly.
        assert!(select_deployments_by_selector(candidates.clone(), Some("+1")).is_empty());
        assert!(select_deployments_by_selector(candidates, Some("#")).is_empty());
    }

    #[test]
    fn weight_reuse_mismatch_reason_matches_canonical_rules_and_reports_scope() {
        use runtime_core::wire::{
            PreparationParameter, PreparationParameterScope, PreparationValue,
            PreparationValueList, preparation_value::Value,
        };

        let make_manifest = |recipe: &str, params: Vec<PreparationParameter>| PreparationManifest {
            version: 1,
            recipe: recipe.into(),
            source_identity: "test".into(),
            checkpoint_repository: "demo/model".into(),
            checkpoint_revision: "rev123".into(),
            local_checkpoint: false,
            reproduction_args: vec![],
            parameters: params,
        };
        let p_uint = |key: &str, scope: PreparationParameterScope, v: u64| PreparationParameter {
            key: key.into(),
            scope: scope as i32,
            value: Some(PreparationValue {
                value: Some(Value::UintValue(v)),
            }),
        };
        let p_float = |key: &str, scope: PreparationParameterScope, v: f64| PreparationParameter {
            key: key.into(),
            scope: scope as i32,
            value: Some(PreparationValue {
                value: Some(Value::FloatValue(v)),
            }),
        };
        let p_list =
            |key: &str, scope: PreparationParameterScope, vs: Vec<Value>| PreparationParameter {
                key: key.into(),
                scope: scope as i32,
                value: Some(PreparationValue {
                    value: Some(Value::ListValue(PreparationValueList {
                        values: vs
                            .into_iter()
                            .map(|value| PreparationValue { value: Some(value) })
                            .collect(),
                    })),
                }),
            };

        let big_a: u64 = 1u64 << 53;
        let big_b: u64 = (1u64 << 53) + 1;
        let prev = make_manifest(
            "demo",
            vec![
                p_list(
                    "a.list",
                    PreparationParameterScope::TargetWeight,
                    vec![Value::IntValue(-1), Value::UintValue(big_a)],
                ),
                p_uint("b.scale", PreparationParameterScope::TargetWeight, 1),
                p_uint("c.draft", PreparationParameterScope::DraftWeight, 2),
            ],
        );

        // Target-only rebuild omitting draft_weight is compatible.
        let target_only = make_manifest(
            "demo",
            vec![
                p_list(
                    "a.list",
                    PreparationParameterScope::TargetWeight,
                    vec![Value::IntValue(-1), Value::UintValue(big_a)],
                ),
                p_uint("b.scale", PreparationParameterScope::TargetWeight, 1),
            ],
        );
        assert_eq!(weight_reuse_mismatch_reason(&prev, &target_only), None);

        // Provenance mismatch.
        let wrong_recipe = make_manifest("other", target_only.parameters.clone());
        assert!(
            weight_reuse_mismatch_reason(&prev, &wrong_recipe)
                .unwrap()
                .contains("provenance")
        );

        // 64-bit integer precision in list -> target weight mismatch.
        let wrong_u64 = make_manifest(
            "demo",
            vec![
                p_list(
                    "a.list",
                    PreparationParameterScope::TargetWeight,
                    vec![Value::IntValue(-1), Value::UintValue(big_b)],
                ),
                p_uint("b.scale", PreparationParameterScope::TargetWeight, 1),
            ],
        );
        assert!(
            weight_reuse_mismatch_reason(&prev, &wrong_u64)
                .unwrap()
                .contains("target weight")
        );

        // Float 1.0 != uint 1 -> target weight mismatch.
        let wrong_kind = make_manifest(
            "demo",
            vec![
                p_list(
                    "a.list",
                    PreparationParameterScope::TargetWeight,
                    vec![Value::IntValue(-1), Value::UintValue(big_a)],
                ),
                p_float("b.scale", PreparationParameterScope::TargetWeight, 1.0),
            ],
        );
        assert!(
            weight_reuse_mismatch_reason(&prev, &wrong_kind)
                .unwrap()
                .contains("target weight")
        );

        // Draft weight mismatch.
        let wrong_draft = make_manifest(
            "demo",
            vec![
                p_list(
                    "a.list",
                    PreparationParameterScope::TargetWeight,
                    vec![Value::IntValue(-1), Value::UintValue(big_a)],
                ),
                p_uint("b.scale", PreparationParameterScope::TargetWeight, 1),
                p_uint("c.draft", PreparationParameterScope::DraftWeight, 4),
            ],
        );
        assert!(
            weight_reuse_mismatch_reason(&prev, &wrong_draft)
                .unwrap()
                .contains("draft weight")
        );
    }
}
