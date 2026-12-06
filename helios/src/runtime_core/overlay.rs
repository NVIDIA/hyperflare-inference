/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Domain-agnostic safetensors loader and upload planner for runtime overlay slots.
//!
//! Helios treats overlay tensors as opaque byte slices placed into core-declared device
//! allocations. Structural bounds, compatibility tags, dtype/shape byte lengths, optional
//! FP32 finiteness, per-TP-rank tensor keys, aggregate host memory limits, and content
//! SHA-256 digests are verified here without encoding architecture-specific layouts or site names.

use super::format::{Core, Memory, invalid};
use crate::{
    Result,
    model::contract::{OverlayBufferContract, OverlayContract},
};
use ring::digest::{Context, SHA256};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, HashSet},
    fs::OpenOptions,
    io::Read,
    path::{Path, PathBuf},
    sync::Arc,
};

/// Maximum accepted safetensors JSON header length for an overlay file (1 MiB).
pub const MAX_OVERLAY_HEADER_BYTES: u64 = 1 << 20;
/// Maximum accepted size of a single overlay file (256 MiB).
pub const MAX_OVERLAY_FILE_BYTES: u64 = 256 << 20;
/// Maximum aggregate host bytes retained across all loaded overlay buffers (1 GiB).
pub const MAX_TOTAL_OVERLAY_BYTES: u64 = 1 << 30;
/// Metadata key checked verbatim against `OverlayContract::compatibility_tag`.
pub const OVERLAY_COMPATIBILITY_METADATA_KEY: &str = "flare_overlay_compatibility";

/// CLI `--overlay NAME=PATH` binding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlaySpec {
    pub name: String,
    pub path: PathBuf,
}

impl OverlaySpec {
    /// Parses a repeatable `--overlay NAME=PATH` flag value.
    pub fn parse(raw: &str) -> Result<Self> {
        let (name, path) = raw
            .split_once('=')
            .ok_or_else(|| invalid("overlay specification must have the form NAME=PATH"))?;
        if name.is_empty()
            || name.trim() != name
            || name.starts_with('/')
            || name.chars().any(char::is_control)
        {
            return Err(invalid(
                "overlay name must be nonempty without leading '/', surrounding whitespace, or control characters",
            ));
        }
        if path.is_empty() || path.contains('\0') {
            return Err(invalid("overlay path must be nonempty without NUL bytes"));
        }
        Ok(Self {
            name: name.to_owned(),
            path: PathBuf::from(path),
        })
    }
}

/// Returns the safetensors tensor key expected for `buffer` on `global_rank`.
pub fn tensor_key_for_rank(buffer: &OverlayBufferContract, global_rank: usize) -> String {
    if buffer.replicated {
        buffer.tensor.clone()
    } else {
        format!("{}.tp{global_rank}", buffer.tensor)
    }
}

/// Validates that a loaded rank `Core` declares safe, fixed-size zero-initialized device
/// allocations matching `contract` with exact `max_slots * slot_bytes` capacity and zero
/// overlap with any execution buffer, async transfer, or persistent worker storage.
pub(super) fn validate_rank_overlay_allocations(
    contract: &OverlayContract,
    core: &Core,
) -> Result<()> {
    contract
        .validate_geometry()
        .map_err(|error| invalid(error.to_string()))?;
    let mut protected_allocations = HashSet::new();
    if let Some(execution) = &core.execution {
        // Protect every allocation backing any Execution.buffers entry (graph inputs/outputs,
        // cache regions, page tables, state views, tuning outputs/status, and future views).
        for buffer in &execution.buffers {
            if let Some(reference) = &buffer.reference {
                protected_allocations.insert(reference.allocation.as_str());
            }
        }
        for transfer in &execution.async_transfers {
            protected_allocations.insert(transfer.device_pool.as_str());
            if let Some(reference) = &transfer.control {
                protected_allocations.insert(reference.allocation.as_str());
            }
            if let Some(reference) = &transfer.device_completions {
                protected_allocations.insert(reference.allocation.as_str());
            }
        }
        for worker in &execution.persistent_workers {
            if let Some(reference) = &worker.stop_flag {
                protected_allocations.insert(reference.allocation.as_str());
            }
            if let Some(reference) = &worker.metrics {
                protected_allocations.insert(reference.allocation.as_str());
            }
        }
    }

    for spec in &contract.buffers {
        if protected_allocations.contains(spec.allocation.as_str()) {
            return Err(invalid(format!(
                "overlay allocation {:?} overlaps protected execution, cache, worker, or transfer storage",
                spec.allocation
            )));
        }
        let allocation = core
            .allocations
            .iter()
            .find(|a| a.name == spec.allocation)
            .ok_or_else(|| {
                invalid(format!(
                    "model core rank is missing declared overlay allocation {:?}",
                    spec.allocation
                ))
            })?;
        if !matches!(allocation.memory, Memory::Device) {
            return Err(invalid(format!(
                "overlay allocation {:?} must be device memory",
                spec.allocation
            )));
        }
        if allocation.sizing.is_some() {
            return Err(invalid(format!(
                "overlay allocation {:?} must be fixed-size, not runtime-sized",
                spec.allocation
            )));
        }
        if allocation.stored_bytes() != 0
            || core.strided_destination_bytes(&allocation.name) != 0
            || !allocation.relocations.is_empty()
        {
            return Err(invalid(format!(
                "overlay allocation {:?} must be zero-initialized with no stored payload or relocations",
                spec.allocation
            )));
        }
        if (allocation.alignment as u64) < spec.align_bytes {
            return Err(invalid(format!(
                "overlay allocation {:?} alignment {} is smaller than required align_bytes {}",
                spec.allocation, allocation.alignment, spec.align_bytes
            )));
        }
        if allocation
            .address
            .is_some_and(|addr| !addr.is_multiple_of(spec.align_bytes))
        {
            return Err(invalid(format!(
                "overlay allocation {:?} fixed address is not aligned to {} bytes",
                spec.allocation, spec.align_bytes
            )));
        }
        let expected_bytes = spec
            .slot_bytes
            .checked_mul(u64::from(contract.max_slots))
            .ok_or_else(|| invalid("overlay allocation total size overflows u64"))?;
        if allocation.nbytes as u64 != expected_bytes {
            return Err(invalid(format!(
                "overlay allocation {:?} size {} bytes differs from required max_slots * slot_bytes ({expected_bytes} bytes)",
                spec.allocation, allocation.nbytes
            )));
        }
    }
    Ok(())
}

/// One validated host-to-device copy planned for a rank allocation.
///
/// `bytes` stores only the validated tensor payload (at most `slot_bytes`); trailing slot
/// padding and unloaded slots are zeroed on device by `NativeResources::apply_overlays`.
/// Replicated buffers share one `Arc<[u8]>` across ranks without copying.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverlayUpload {
    pub allocation: String,
    pub destination_offset: u64,
    pub slot_bytes: u64,
    pub bytes: Arc<[u8]>,
}

/// Validated runtime overlay ready to upload into rank device buffers and register on HTTP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedOverlay {
    pub name: String,
    pub slot: u32,
    pub sha256: [u8; 32],
    pub sha256_hex: String,
    /// Per-local-rank upload plans, parallel to the `global_ranks` slice passed to the loader.
    pub rank_uploads: Vec<Vec<OverlayUpload>>,
}

impl LoadedOverlay {
    /// Returns the upload plan for local rank index `local_rank`.
    pub fn uploads_for_rank(&self, local_rank: usize) -> &[OverlayUpload] {
        self.rank_uploads
            .get(local_rank)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

#[derive(Deserialize)]
struct SafetensorsEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

fn safetensors_dtype_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "U16" | "I16" | "F16" | "BF16" => Some(2),
        "U32" | "I32" | "F32" => Some(4),
        "U64" | "I64" | "F64" | "C64" => Some(8),
        _ => None,
    }
}

/// Validates and loads all operator-configured `--overlay` files against `contract` for the given
/// global TP ranks (for example `&[0, 1, 2, 3]` on a local TP4 host).
///
/// Each overlay is assigned 1-based slot index `1..=specs.len()` (slot `0` is unmodified base),
/// bounded both per file (`MAX_OVERLAY_FILE_BYTES`) and cumulatively (`MAX_TOTAL_OVERLAY_BYTES`),
/// and hashed over its full raw file bytes so prefix-cache salting stays invariant across
/// `--overlay` reorderings.
pub fn load_overlays_for_ranks(
    contract: &OverlayContract,
    specs: &[OverlaySpec],
    reserved_base_names: &[&str],
    global_ranks: &[usize],
) -> Result<Vec<LoadedOverlay>> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    if global_ranks.is_empty() {
        return Err(invalid("overlay loading requires at least one rank"));
    }
    contract
        .validate_geometry()
        .map_err(|error| invalid(error.to_string()))?;
    if specs.len() > contract.max_slots as usize {
        return Err(invalid(format!(
            "configured {} overlays, but model core supports at most {}",
            specs.len(),
            contract.max_slots
        )));
    }
    let reserved: HashSet<&str> = reserved_base_names.iter().copied().collect();
    let mut seen_names = HashSet::with_capacity(specs.len());
    let mut loaded = Vec::with_capacity(specs.len());
    let mut aggregate_bytes = 0u64;

    for (index, spec) in specs.iter().enumerate() {
        if reserved.contains(spec.name.as_str()) {
            return Err(invalid(format!(
                "overlay name {:?} collides with a base served model name",
                spec.name
            )));
        }
        if !seen_names.insert(spec.name.as_str()) {
            return Err(invalid(format!("duplicate overlay name {:?}", spec.name)));
        }
        let slot =
            u32::try_from(index + 1).map_err(|_| invalid("overlay slot index exceeds u32"))?;
        loaded.push(load_single_overlay(
            contract,
            spec,
            slot,
            global_ranks,
            &mut aggregate_bytes,
        )?);
    }
    Ok(loaded)
}

fn extract_validated_tensor_bytes(
    spec_name: &str,
    buffer: &OverlayBufferContract,
    tensor_key: &str,
    tensors: &BTreeMap<&str, SafetensorsEntry>,
    raw: &[u8],
    data_start: usize,
    aggregate_bytes: &mut u64,
) -> Result<Arc<[u8]>> {
    let entry = tensors.get(tensor_key).ok_or_else(|| {
        invalid(format!(
            "overlay {:?} is missing required tensor {:?}",
            spec_name, tensor_key
        ))
    })?;
    let elem_bytes = safetensors_dtype_bytes(&entry.dtype).ok_or_else(|| {
        invalid(format!(
            "overlay {:?} tensor {:?} has unsupported safetensors dtype {:?}",
            spec_name, tensor_key, entry.dtype
        ))
    })?;
    let mut expected_bytes = elem_bytes;
    for &dim in &entry.shape {
        expected_bytes = expected_bytes.checked_mul(dim).ok_or_else(|| {
            invalid(format!(
                "overlay {:?} tensor {:?} shape overflows u64 byte length",
                spec_name, tensor_key
            ))
        })?;
    }
    let [start, end] = entry.data_offsets;
    let byte_len = end - start;
    if byte_len != expected_bytes {
        return Err(invalid(format!(
            "overlay {:?} tensor {:?} byte length ({byte_len}) does not match dtype {:?} and shape {:?} ({expected_bytes} bytes)",
            spec_name, tensor_key, entry.dtype, entry.shape
        )));
    }
    if byte_len > buffer.slot_bytes {
        return Err(invalid(format!(
            "overlay {:?} tensor {:?} ({byte_len} bytes) exceeds slot capacity ({} bytes)",
            spec_name, tensor_key, buffer.slot_bytes
        )));
    }
    if !byte_len.is_multiple_of(buffer.align_bytes) {
        return Err(invalid(format!(
            "overlay {:?} tensor {:?} ({byte_len} bytes) is not aligned to {} bytes",
            spec_name, tensor_key, buffer.align_bytes
        )));
    }
    let next_total = aggregate_bytes
        .checked_add(byte_len)
        .ok_or_else(|| invalid("aggregate overlay upload bytes overflow u64"))?;
    if next_total > MAX_TOTAL_OVERLAY_BYTES {
        return Err(invalid(format!(
            "aggregate overlay tensor bytes ({next_total}) exceed maximum host budget ({MAX_TOTAL_OVERLAY_BYTES} bytes)"
        )));
    }
    *aggregate_bytes = next_total;

    let slice_start = data_start
        .checked_add(usize::try_from(start).map_err(|_| invalid("tensor start exceeds usize"))?)
        .ok_or_else(|| invalid("tensor slice start overflows usize"))?;
    let slice_end = data_start
        .checked_add(usize::try_from(end).map_err(|_| invalid("tensor end exceeds usize"))?)
        .ok_or_else(|| invalid("tensor slice end overflows usize"))?;
    let tensor_bytes = &raw[slice_start..slice_end];

    if buffer.require_finite_f32 {
        if entry.dtype != "F32" {
            return Err(invalid(format!(
                "overlay {:?} tensor {:?} must have dtype F32, got {:?}",
                spec_name, tensor_key, entry.dtype
            )));
        }
        let (chunks, remainder) = tensor_bytes.as_chunks::<4>();
        if !remainder.is_empty() {
            return Err(invalid(format!(
                "overlay {:?} F32 tensor {:?} byte length {} is not a multiple of 4",
                spec_name,
                tensor_key,
                tensor_bytes.len()
            )));
        }
        for &chunk in chunks {
            let value = f32::from_le_bytes(chunk);
            if !value.is_finite() {
                return Err(invalid(format!(
                    "overlay {:?} tensor {:?} contains non-finite FP32 value",
                    spec_name, tensor_key
                )));
            }
        }
    }

    Ok(Arc::from(tensor_bytes))
}

fn load_single_overlay(
    contract: &OverlayContract,
    spec: &OverlaySpec,
    slot: u32,
    global_ranks: &[usize],
    aggregate_bytes: &mut u64,
) -> Result<LoadedOverlay> {
    let raw = read_bounded_regular_file(&spec.path, MAX_OVERLAY_FILE_BYTES)?;
    let mut hasher = Context::new(&SHA256);
    hasher.update(&raw);
    let digest = hasher.finish();
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(digest.as_ref());
    let sha256_hex = hex_lower(&sha256);

    if raw.len() < 8 {
        return Err(invalid(format!(
            "overlay {:?} is truncated (missing safetensors header length)",
            spec.name
        )));
    }
    let header_len = u64::from_le_bytes(raw[..8].try_into().unwrap());
    if header_len == 0 || header_len > MAX_OVERLAY_HEADER_BYTES {
        return Err(invalid(format!(
            "overlay {:?} has invalid safetensors header length {header_len}",
            spec.name
        )));
    }
    let data_start = header_len
        .checked_add(8)
        .and_then(|end| usize::try_from(end).ok())
        .filter(|&end| end <= raw.len())
        .ok_or_else(|| {
            invalid(format!(
                "overlay {:?} safetensors header exceeds file length",
                spec.name
            ))
        })?;
    let header_bytes = &raw[8..data_start];
    if header_bytes[0] != b'{' || header_bytes.contains(&0) {
        return Err(invalid(format!(
            "overlay {:?} has malformed safetensors header",
            spec.name
        )));
    }
    let header_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(header_bytes)
        .map_err(|err| {
            invalid(format!(
                "overlay {:?} invalid JSON header: {err}",
                spec.name
            ))
        })?;

    let metadata: BTreeMap<String, String> = match header_map.get("__metadata__") {
        None => BTreeMap::new(),
        Some(value) => serde_json::from_value(value.clone()).map_err(|err| {
            invalid(format!(
                "overlay {:?} invalid __metadata__ map: {err}",
                spec.name
            ))
        })?,
    };
    let actual = metadata
        .get(OVERLAY_COMPATIBILITY_METADATA_KEY)
        .map(String::as_str);
    if actual != Some(contract.compatibility_tag.as_str()) {
        return Err(invalid(format!(
            "overlay {:?} compatibility tag mismatch: expected {:?}, got {:?}",
            spec.name, contract.compatibility_tag, actual
        )));
    }

    let data_len = (raw.len() - data_start) as u64;
    let mut tensors = BTreeMap::new();
    let mut spans = Vec::new();
    for (key, value) in &header_map {
        if key == "__metadata__" {
            continue;
        }
        let entry: SafetensorsEntry = serde_json::from_value(value.clone()).map_err(|err| {
            invalid(format!(
                "overlay {:?} invalid tensor entry {key:?}: {err}",
                spec.name
            ))
        })?;
        let [start, end] = entry.data_offsets;
        if start > end || end > data_len {
            return Err(invalid(format!(
                "overlay {:?} tensor {key:?} offsets [{start}, {end}] exceed data section ({data_len} bytes)",
                spec.name
            )));
        }
        spans.push((start, end, key.as_str()));
        tensors.insert(key.as_str(), entry);
    }
    spans.sort_unstable_by_key(|&(start, end, _)| (start, end));
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(invalid(format!(
                "overlay {:?} tensors {:?} and {:?} overlap in safetensors data section",
                spec.name, pair[0].2, pair[1].2
            )));
        }
    }

    let slot_index = u64::from(slot - 1);
    let mut rank_uploads: Vec<Vec<OverlayUpload>> = global_ranks
        .iter()
        .map(|_| Vec::with_capacity(contract.buffers.len()))
        .collect();
    for buffer in &contract.buffers {
        let destination_offset = slot_index
            .checked_mul(buffer.slot_bytes)
            .ok_or_else(|| invalid("overlay slot destination offset overflows u64"))?;
        if buffer.replicated {
            let shared = extract_validated_tensor_bytes(
                &spec.name,
                buffer,
                &buffer.tensor,
                &tensors,
                &raw,
                data_start,
                aggregate_bytes,
            )?;
            for uploads in &mut rank_uploads {
                uploads.push(OverlayUpload {
                    allocation: buffer.allocation.clone(),
                    destination_offset,
                    slot_bytes: buffer.slot_bytes,
                    bytes: Arc::clone(&shared),
                });
            }
        } else {
            for (local_idx, &global_rank) in global_ranks.iter().enumerate() {
                let tensor_key = tensor_key_for_rank(buffer, global_rank);
                let bytes = extract_validated_tensor_bytes(
                    &spec.name,
                    buffer,
                    &tensor_key,
                    &tensors,
                    &raw,
                    data_start,
                    aggregate_bytes,
                )?;
                rank_uploads[local_idx].push(OverlayUpload {
                    allocation: buffer.allocation.clone(),
                    destination_offset,
                    slot_bytes: buffer.slot_bytes,
                    bytes,
                });
            }
        }
    }

    Ok(LoadedOverlay {
        name: spec.name.clone(),
        slot,
        sha256,
        sha256_hex,
        rank_uploads,
    })
}

fn read_bounded_regular_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let mut options = OpenOptions::new();
    options.read(true);
    // Open with O_NONBLOCK on Unix so a FIFO or named pipe cannot block startup before
    // `metadata().is_file()` rejects non-regular descriptors.
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NONBLOCK);
    }
    let mut file = options
        .open(path)
        .map_err(|err| invalid(format!("cannot open overlay {}: {err}", path.display())))?;
    let meta = file
        .metadata()
        .map_err(|err| invalid(format!("cannot stat overlay {}: {err}", path.display())))?;
    if !meta.is_file() {
        return Err(invalid(format!(
            "overlay {} must be a regular file",
            path.display()
        )));
    }
    if meta.len() > max_bytes {
        return Err(invalid(format!(
            "overlay {} ({} bytes) exceeds maximum size ({max_bytes} bytes)",
            path.display(),
            meta.len()
        )));
    }
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.by_ref()
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .map_err(|err| invalid(format!("cannot read overlay {}: {err}", path.display())))?;
    if buf.len() as u64 > max_bytes {
        return Err(invalid(format!(
            "overlay {} exceeds maximum size ({max_bytes} bytes)",
            path.display()
        )));
    }
    Ok(buf)
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::runtime_core::format::Allocation;
    use std::fs::File;
    use std::io::Write;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_safetensors(
        name: &str,
        metadata: Option<(&str, &str)>,
        tensors: &[(&str, &str, &[u64], &[u8])],
    ) -> PathBuf {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("flare-overlay-test-{}-{seq}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);

        let mut header = serde_json::Map::new();
        if let Some((k, v)) = metadata {
            header.insert("__metadata__".into(), serde_json::json!({ k: v }));
        }
        let mut data = Vec::new();
        for &(key, dtype, shape, bytes) in tensors {
            let start = data.len() as u64;
            data.extend_from_slice(bytes);
            let end = data.len() as u64;
            header.insert(
                key.into(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&data).unwrap();
        path
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(values.len() * 4);
        for &v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn sample_contract() -> OverlayContract {
        OverlayContract {
            selector_parameter: "overlay_slot".into(),
            max_slots: 2,
            compatibility_tag: "compat-v1-abcd".into(),
            buffers: vec![
                OverlayBufferContract {
                    allocation: "overlay_meta".into(),
                    tensor: "meta".into(),
                    slot_bytes: 16,
                    align_bytes: 4,
                    require_finite_f32: false,
                    replicated: true,
                },
                OverlayBufferContract {
                    allocation: "overlay_weights".into(),
                    tensor: "weights".into(),
                    slot_bytes: 32,
                    align_bytes: 4,
                    require_finite_f32: true,
                    replicated: true,
                },
            ],
        }
    }

    #[test]
    fn parse_overlay_arg_validates_syntax() {
        let spec = OverlaySpec::parse("org/my-variant=/path/to/a=b.safetensors").unwrap();
        assert_eq!(spec.name, "org/my-variant");
        assert_eq!(spec.path, PathBuf::from("/path/to/a=b.safetensors"));

        for bad in [
            "missing-equals",
            "=path.safetensors",
            "name=",
            " lead=/p",
            "/leading-slash=/p",
            "a\nb=/p",
            "ok=/p\0q",
        ] {
            assert!(OverlaySpec::parse(bad).is_err(), "should reject {bad:?}");
        }
    }

    #[test]
    fn loads_multiple_overlays_with_slot_offsets_shared_replicated_arcs_and_reorder_invariant_digests()
     {
        let contract = sample_contract();
        let meta_a = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let weights_a = f32_bytes(&[0.25, -0.5, 1.0, 2.0]);
        let path_a = temp_safetensors(
            "a.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-v1-abcd")),
            &[
                ("meta", "I32", &[2], &meta_a),
                ("weights", "F32", &[4], &weights_a),
            ],
        );

        let meta_b = [9u8; 16];
        let weights_b = f32_bytes(&[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]);
        let path_b = temp_safetensors(
            "b.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-v1-abcd")),
            &[
                ("meta", "I32", &[4], &meta_b),
                ("weights", "F32", &[8], &weights_b),
            ],
        );

        let specs_ab = vec![
            OverlaySpec {
                name: "variant-a".into(),
                path: path_a.clone(),
            },
            OverlaySpec {
                name: "variant-b".into(),
                path: path_b.clone(),
            },
        ];
        let loaded_ab =
            load_overlays_for_ranks(&contract, &specs_ab, &["base-model"], &[0, 1]).unwrap();
        assert_eq!(loaded_ab.len(), 2);
        assert_eq!(loaded_ab[0].slot, 1);
        assert_eq!(loaded_ab[1].slot, 2);
        assert_ne!(loaded_ab[0].sha256, loaded_ab[1].sha256);

        // Slot 1 writes exact validated tensor bytes at offset 0; replicated ranks share one Arc.
        let r0 = loaded_ab[0].uploads_for_rank(0);
        let r1 = loaded_ab[0].uploads_for_rank(1);
        assert_eq!(r0[0].destination_offset, 0);
        assert_eq!(r0[0].slot_bytes, 16);
        assert_eq!(r0[0].bytes.as_ref(), &meta_a);
        assert!(Arc::ptr_eq(&r0[0].bytes, &r1[0].bytes));
        // Slot 2 writes at offset == slot_bytes.
        assert_eq!(loaded_ab[1].uploads_for_rank(0)[0].destination_offset, 16);
        assert_eq!(loaded_ab[1].uploads_for_rank(0)[1].destination_offset, 32);

        // Reordering --overlay swaps slots while preserving each overlay content SHA-256.
        let specs_ba = vec![
            OverlaySpec {
                name: "variant-b".into(),
                path: path_b,
            },
            OverlaySpec {
                name: "variant-a".into(),
                path: path_a,
            },
        ];
        let loaded_ba =
            load_overlays_for_ranks(&contract, &specs_ba, &["base-model"], &[0, 1]).unwrap();
        assert_eq!(loaded_ba[0].name, "variant-b");
        assert_eq!(loaded_ba[0].slot, 1);
        assert_eq!(loaded_ba[0].sha256, loaded_ab[1].sha256);
        assert_eq!(loaded_ba[1].name, "variant-a");
        assert_eq!(loaded_ba[1].slot, 2);
        assert_eq!(loaded_ba[1].sha256, loaded_ab[0].sha256);
    }

    #[test]
    fn loads_per_tp_rank_sharded_and_replicated_buffers_and_rejects_missing_rank_tensor() {
        let contract = OverlayContract {
            selector_parameter: "overlay_slot".into(),
            max_slots: 2,
            compatibility_tag: "compat-tp2".into(),
            buffers: vec![
                OverlayBufferContract {
                    allocation: "overlay_meta".into(),
                    tensor: "meta".into(),
                    slot_bytes: 8,
                    align_bytes: 4,
                    require_finite_f32: false,
                    replicated: true,
                },
                OverlayBufferContract {
                    allocation: "overlay_shard".into(),
                    tensor: "shard".into(),
                    slot_bytes: 16,
                    align_bytes: 4,
                    require_finite_f32: true,
                    replicated: false,
                },
            ],
        };
        let meta = [1u8, 0, 0, 0];
        let tp0 = f32_bytes(&[1.0, 2.0]);
        let tp1 = f32_bytes(&[3.0, 4.0]);
        let path = temp_safetensors(
            "tp2.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-tp2")),
            &[
                ("meta", "I32", &[1], &meta),
                ("shard.tp0", "F32", &[2], &tp0),
                ("shard.tp1", "F32", &[2], &tp1),
            ],
        );
        let spec = [OverlaySpec {
            name: "tp-variant".into(),
            path,
        }];
        let loaded = load_overlays_for_ranks(&contract, &spec, &[], &[0, 1]).unwrap();
        assert_eq!(loaded[0].rank_uploads.len(), 2);
        assert_eq!(loaded[0].uploads_for_rank(0)[0].bytes.as_ref(), &meta);
        assert_eq!(loaded[0].uploads_for_rank(1)[0].bytes.as_ref(), &meta);
        assert_eq!(loaded[0].uploads_for_rank(0)[1].bytes.as_ref(), &tp0);
        assert_eq!(loaded[0].uploads_for_rank(1)[1].bytes.as_ref(), &tp1);
        assert!(load_overlays_for_ranks(&contract, &spec, &[], &[0, 1, 2]).is_err());
    }

    #[test]
    fn rejects_incompatible_non_finite_shape_mismatch_oversized_colliding_and_excess_overlays() {
        let contract = sample_contract();
        let good = temp_safetensors(
            "good.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-v1-abcd")),
            &[
                ("meta", "I32", &[4], &[0u8; 16]),
                ("weights", "F32", &[4], &f32_bytes(&[1.0, 2.0, 3.0, 4.0])),
            ],
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[OverlaySpec {
                    name: "base-model".into(),
                    path: good.clone()
                }],
                &["base-model"],
                &[0],
            )
            .is_err()
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[
                    OverlaySpec {
                        name: "dup".into(),
                        path: good.clone()
                    },
                    OverlaySpec {
                        name: "dup".into(),
                        path: good.clone()
                    },
                ],
                &["base-model"],
                &[0],
            )
            .is_err()
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[
                    OverlaySpec {
                        name: "v1".into(),
                        path: good.clone()
                    },
                    OverlaySpec {
                        name: "v2".into(),
                        path: good.clone()
                    },
                    OverlaySpec {
                        name: "v3".into(),
                        path: good
                    },
                ],
                &["base-model"],
                &[0],
            )
            .is_err()
        );

        let bad_tag = temp_safetensors(
            "bad-tag.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "wrong-tag")),
            &[
                ("meta", "I32", &[4], &[0u8; 16]),
                ("weights", "F32", &[4], &f32_bytes(&[1.0, 2.0, 3.0, 4.0])),
            ],
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[OverlaySpec {
                    name: "v".into(),
                    path: bad_tag
                }],
                &[],
                &[0],
            )
            .is_err()
        );

        let bad_shape = temp_safetensors(
            "bad-shape.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-v1-abcd")),
            &[
                ("meta", "I32", &[3], &[0u8; 16]),
                ("weights", "F32", &[4], &f32_bytes(&[1.0, 2.0, 3.0, 4.0])),
            ],
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[OverlaySpec {
                    name: "v".into(),
                    path: bad_shape
                }],
                &[],
                &[0],
            )
            .is_err()
        );

        let bad_nan = temp_safetensors(
            "bad-nan.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-v1-abcd")),
            &[
                ("meta", "I32", &[4], &[0u8; 16]),
                ("weights", "F32", &[2], &f32_bytes(&[1.0, f32::NAN])),
            ],
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[OverlaySpec {
                    name: "v".into(),
                    path: bad_nan
                }],
                &[],
                &[0],
            )
            .is_err()
        );

        let bad_dtype = temp_safetensors(
            "bad-dtype.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-v1-abcd")),
            &[
                ("meta", "I32", &[4], &[0u8; 16]),
                ("weights", "BF16", &[4], &[0u8; 8]),
            ],
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[OverlaySpec {
                    name: "v".into(),
                    path: bad_dtype
                }],
                &[],
                &[0],
            )
            .is_err()
        );

        let oversized = temp_safetensors(
            "oversized.safetensors",
            Some((OVERLAY_COMPATIBILITY_METADATA_KEY, "compat-v1-abcd")),
            &[
                ("meta", "I32", &[5], &[0u8; 20]),
                ("weights", "F32", &[4], &f32_bytes(&[1.0, 2.0, 3.0, 4.0])),
            ],
        );
        assert!(
            load_overlays_for_ranks(
                &contract,
                &[OverlaySpec {
                    name: "v".into(),
                    path: oversized
                }],
                &[],
                &[0],
            )
            .is_err()
        );
    }

    #[test]
    fn validates_rank_overlay_allocations_fail_closed_including_execution_buffer_aliasing() {
        let contract = sample_contract();
        let make_alloc = |name: &str, nbytes: usize, memory: Memory| Allocation {
            name: name.into(),
            nbytes,
            alignment: 256,
            file: None,
            data_spans: vec![],
            sources: vec![],
            relocations: vec![],
            address: Some(0x10000),
            memory,
            sizing: None,
        };
        let mut core = Core {
            resources: Default::default(),
            architecture: [12, 0],
            allocations: vec![
                make_alloc("overlay_meta", 32, Memory::Device),
                make_alloc("overlay_weights", 64, Memory::Device),
            ],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: None,
            context: Default::default(),
            events: vec![],
            external_extents: vec![],
            strided_initializers: vec![],
        };
        validate_rank_overlay_allocations(&contract, &core).unwrap();

        // Aliasing ANY Execution.buffers entry (e.g. a graph output buffer) fails closed.
        core.execution = Some(crate::runtime_core::wire::Execution {
            buffers: vec![crate::runtime_core::wire::Buffer {
                name: "graph_output_logits".into(),
                nbytes: 32,
                dtype: "float32".into(),
                shape: vec![8],
                strides: vec![1],
                reference: Some(crate::runtime_core::wire::Reference {
                    allocation: "overlay_meta".into(),
                    offset: 0,
                }),
            }],
            ..Default::default()
        });
        assert!(validate_rank_overlay_allocations(&contract, &core).is_err());
        core.execution = None;

        // Wrong size fails closed.
        core.allocations[0].nbytes = 16;
        assert!(validate_rank_overlay_allocations(&contract, &core).is_err());
        core.allocations[0].nbytes = 32;

        // Non-device memory fails closed.
        core.allocations[0].memory = Memory::MappedHost;
        assert!(validate_rank_overlay_allocations(&contract, &core).is_err());
        core.allocations[0].memory = Memory::Device;

        // Stored payload bytes fail closed.
        core.allocations[0].data_spans = vec![[0, 16]];
        assert!(validate_rank_overlay_allocations(&contract, &core).is_err());
        core.allocations[0].data_spans.clear();

        // Runtime-sized allocation fails closed.
        core.allocations[0].sizing = Some(crate::runtime_core::wire::Sizing {
            capacity: 0,
            unit_bytes: 16,
            minimum: 1,
            maximum: 2,
        });
        assert!(validate_rank_overlay_allocations(&contract, &core).is_err());
        core.allocations[0].sizing = None;

        // Under-aligned allocation fails closed.
        let required_align = contract.buffers[0].align_bytes as usize;
        core.allocations[0].alignment = required_align / 2;
        assert!(
            validate_rank_overlay_allocations(&contract, &core)
                .unwrap_err()
                .to_string()
                .contains("alignment")
        );
        core.allocations[0].alignment = required_align;

        // Unaligned fixed address fails closed.
        core.allocations[0].address = Some(0x10000 + (required_align as u64 / 2));
        assert!(
            validate_rank_overlay_allocations(&contract, &core)
                .unwrap_err()
                .to_string()
                .contains("fixed address")
        );
        core.allocations[0].address = Some(0x10000);
        validate_rank_overlay_allocations(&contract, &core).unwrap();
    }
}
