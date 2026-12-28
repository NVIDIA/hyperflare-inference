/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Hardened startup loader for operator-supplied safetensors runtime buffer overlays.

use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::Arc,
};

use ring::digest::{SHA256, digest as sha256_digest};
use serde::de::{self, Deserializer, MapAccess, Visitor};

use crate::{
    Result,
    model::contract::{CoreOverlay, OverlayDtype, OverlayTensor},
};

use super::invalid;

/// Maximum safetensors JSON header length accepted for a runtime overlay (16 MiB).
const MAX_HEADER_BYTES: u64 = 16 * 1024 * 1024;
/// Hard ceiling on any single runtime overlay file (512 MiB).
const MAX_FILE_LIMIT_BYTES: u64 = 512 * 1024 * 1024;

/// Validated, materialized overlay bytes ready for H2D upload into a declared buffer span.
///
/// Constructed exclusively by [`materialize_overlay`] and [`load_overlays`] so `sha256`
/// always matches `bytes` without redundant re-hashing across validation and GPU load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MaterializedOverlay {
    name: String,
    buffer: String,
    offset: usize,
    bytes: Arc<[u8]>,
    sha256: [u8; 32],
}

impl MaterializedOverlay {
    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn buffer(&self) -> &str {
        &self.buffer
    }

    pub fn offset(&self) -> usize {
        self.offset
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    pub(crate) fn bytes_arc(&self) -> Arc<[u8]> {
        Arc::clone(&self.bytes)
    }

    pub fn sha256(&self) -> [u8; 32] {
        self.sha256
    }

    pub fn sha256_hex(&self) -> String {
        let mut out = String::with_capacity(64);
        for byte in self.sha256 {
            use std::fmt::Write;
            let _ = write!(&mut out, "{byte:02x}");
        }
        out
    }

    #[cfg(test)]
    pub(crate) fn for_test(name: &str, buffer: &str, offset: usize, bytes: Vec<u8>) -> Self {
        let digest = sha256_digest(&SHA256, &bytes);
        let mut sha256 = [0u8; 32];
        sha256.copy_from_slice(digest.as_ref());
        Self {
            name: name.to_owned(),
            buffer: buffer.to_owned(),
            offset,
            bytes: Arc::from(bytes),
            sha256,
        }
    }
}

/// Canonical `(name -> lowercase hex SHA-256)` digest map for active materialized overlays.
pub fn overlay_digest_map(overlays: &[MaterializedOverlay]) -> BTreeMap<String, String> {
    overlays
        .iter()
        .map(|overlay| (overlay.name.clone(), overlay.sha256_hex()))
        .collect()
}

#[derive(Debug)]
struct ParsedHeader {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, RawTensorEntry>,
}

#[derive(Debug, Clone)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

struct MetadataSeed;

impl<'de> de::DeserializeSeed<'de> for MetadataSeed {
    type Value = BTreeMap<String, String>;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct MetadataVisitor;

        impl<'de> Visitor<'de> for MetadataVisitor {
            type Value = BTreeMap<String, String>;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a JSON object or null for safetensors __metadata__")
            }

            fn visit_unit<E>(self) -> std::result::Result<Self::Value, E>
            where
                E: de::Error,
            {
                Ok(BTreeMap::new())
            }

            fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                struct StringValueSeed<'a>(&'a str);

                impl<'de> de::DeserializeSeed<'de> for StringValueSeed<'_> {
                    type Value = String;

                    fn deserialize<D>(
                        self,
                        deserializer: D,
                    ) -> std::result::Result<Self::Value, D::Error>
                    where
                        D: Deserializer<'de>,
                    {
                        struct StringVisitor<'a>(&'a str);

                        impl<'de> Visitor<'de> for StringVisitor<'_> {
                            type Value = String;

                            fn expecting(
                                &self,
                                formatter: &mut std::fmt::Formatter<'_>,
                            ) -> std::fmt::Result {
                                write!(formatter, "safetensors __metadata__.{} to be a string", self.0)
                            }

                            fn visit_str<E>(self, v: &str) -> std::result::Result<Self::Value, E>
                            where
                                E: de::Error,
                            {
                                Ok(v.to_owned())
                            }

                            fn visit_string<E>(
                                self,
                                v: String,
                            ) -> std::result::Result<Self::Value, E>
                            where
                                E: de::Error,
                            {
                                Ok(v)
                            }
                        }

                        deserializer.deserialize_string(StringVisitor(self.0))
                    }
                }

                let mut parsed = BTreeMap::new();
                while let Some(mk) = map.next_key::<String>()? {
                    let mv = map.next_value_seed(StringValueSeed(&mk))?;
                    if parsed.insert(mk.clone(), mv).is_some() {
                        return Err(de::Error::custom(format!(
                            "duplicate __metadata__ key '{mk}' in safetensors header"
                        )));
                    }
                }
                Ok(parsed)
            }
        }

        deserializer.deserialize_any(MetadataVisitor)
    }
}

struct HeaderVisitor;

impl<'de> Visitor<'de> for HeaderVisitor {
    type Value = ParsedHeader;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a safetensors JSON header object")
    }

    fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
    where
        M: MapAccess<'de>,
    {
        let mut metadata: Option<BTreeMap<String, String>> = None;
        let mut tensors: BTreeMap<String, RawTensorEntry> = BTreeMap::new();
        while let Some(key) = map.next_key::<String>()? {
            if key == "__metadata__" {
                if metadata.is_some() {
                    return Err(de::Error::custom("duplicate __metadata__ key in safetensors header"));
                }
                let parsed = map.next_value_seed(MetadataSeed)?;
                metadata = Some(parsed);
            } else {
                let entry: RawTensorEntry = map.next_value_seed(TensorEntrySeed)?;
                if tensors.insert(key.clone(), entry).is_some() {
                    return Err(de::Error::custom(format!(
                        "duplicate tensor key '{key}' in safetensors header"
                    )));
                }
            }
        }
        Ok(ParsedHeader {
            metadata: metadata.unwrap_or_default(),
            tensors,
        })
    }
}

struct TensorEntrySeed;

impl<'de> de::DeserializeSeed<'de> for TensorEntrySeed {
    type Value = RawTensorEntry;

    fn deserialize<D>(self, deserializer: D) -> std::result::Result<Self::Value, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct EntryVisitor;

        impl<'de> Visitor<'de> for EntryVisitor {
            type Value = RawTensorEntry;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a safetensors tensor descriptor object")
            }

            fn visit_map<M>(self, mut map: M) -> std::result::Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut dtype: Option<String> = None;
                let mut shape: Option<Vec<usize>> = None;
                let mut offsets: Option<[u64; 2]> = None;
                while let Some(field) = map.next_key::<String>()? {
                    match field.as_str() {
                        "dtype" => {
                            if dtype.is_some() {
                                return Err(de::Error::custom("duplicate dtype field"));
                            }
                            dtype = Some(map.next_value()?);
                        }
                        "shape" => {
                            if shape.is_some() {
                                return Err(de::Error::custom("duplicate shape field"));
                            }
                            let raw_shape: Vec<u64> = map.next_value()?;
                            let mut dims = Vec::with_capacity(raw_shape.len());
                            for d in raw_shape {
                                let dim = usize::try_from(d)
                                    .map_err(|_| de::Error::custom("shape dimension overflow"))?;
                                dims.push(dim);
                            }
                            shape = Some(dims);
                        }
                        "data_offsets" => {
                            if offsets.is_some() {
                                return Err(de::Error::custom("duplicate data_offsets field"));
                            }
                            offsets = Some(map.next_value()?);
                        }
                        other => {
                            return Err(de::Error::custom(format!(
                                "unexpected field '{other}' in safetensors tensor descriptor"
                            )));
                        }
                    }
                }
                let dtype = dtype.ok_or_else(|| de::Error::missing_field("dtype"))?;
                let shape = shape.ok_or_else(|| de::Error::missing_field("shape"))?;
                let [start, end] =
                    offsets.ok_or_else(|| de::Error::missing_field("data_offsets"))?;
                Ok(RawTensorEntry {
                    dtype,
                    shape,
                    start,
                    end,
                })
            }
        }

        deserializer.deserialize_map(EntryVisitor)
    }
}

fn parse_safetensors_header(bytes: &[u8]) -> Result<ParsedHeader> {
    let mut deserializer = serde_json::Deserializer::from_slice(bytes);
    let header = deserializer
        .deserialize_map(HeaderVisitor)
        .map_err(|error| invalid(format!("invalid safetensors header: {error}")))?;
    deserializer
        .end()
        .map_err(|error| invalid(format!("trailing bytes in safetensors header: {error}")))?;
    Ok(header)
}

fn check_finite_elements(dtype: OverlayDtype, bytes: &[u8], overlay: &str, key: &str) -> Result<()> {
    match dtype {
        OverlayDtype::F32 => {
            for chunk in bytes.chunks_exact(4) {
                let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if !value.is_finite() {
                    return Err(invalid(format!(
                        "core overlay '{overlay}' tensor '{key}' contains non-finite F32 value"
                    )));
                }
            }
        }
        OverlayDtype::BF16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if (bits & 0x7F80) == 0x7F80 {
                    return Err(invalid(format!(
                        "core overlay '{overlay}' tensor '{key}' contains non-finite BF16 value"
                    )));
                }
            }
        }
        OverlayDtype::F16 => {
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                if (bits & 0x7C00) == 0x7C00 {
                    return Err(invalid(format!(
                        "core overlay '{overlay}' tensor '{key}' contains non-finite F16 value"
                    )));
                }
            }
        }
        OverlayDtype::F8E4M3 => {
            if bytes.iter().any(|&b| (b & 0x7F) == 0x7F) {
                return Err(invalid(format!(
                    "core overlay '{overlay}' tensor '{key}' contains non-finite F8_E4M3 value"
                )));
            }
        }
        OverlayDtype::I32 | OverlayDtype::I64 | OverlayDtype::U8 => {}
    }
    Ok(())
}

fn validate_tensor_shape_and_len(
    overlay: &str,
    spec: &OverlayTensor,
    entry: &RawTensorEntry,
) -> Result<usize> {
    if entry.dtype != spec.dtype {
        return Err(invalid(format!(
            "core overlay '{overlay}' tensor '{}' dtype '{}' does not match declared '{}'",
            spec.key, entry.dtype, spec.dtype
        )));
    }
    let dtype = OverlayDtype::parse(&spec.dtype)
        .ok_or_else(|| invalid(format!("unsupported overlay dtype '{}'", spec.dtype)))?;
    if entry.shape.len() != spec.shape.len() {
        return Err(invalid(format!(
            "core overlay '{overlay}' tensor '{}' rank {} does not match declared shape {:?}",
            spec.key,
            entry.shape.len(),
            spec.shape
        )));
    }
    if spec.pad_leading_dim {
        if entry.shape[0] == 0
            || entry.shape[0] > spec.shape[0]
            || entry.shape[1..] != spec.shape[1..]
        {
            return Err(invalid(format!(
                "core overlay '{overlay}' tensor '{}' shape {:?} incompatible with padded shape {:?}",
                spec.key, entry.shape, spec.shape
            )));
        }
    } else if entry.shape != spec.shape {
        return Err(invalid(format!(
            "core overlay '{overlay}' tensor '{}' shape {:?} does not match declared {:?}",
            spec.key, entry.shape, spec.shape
        )));
    }
    let mut elems = 1usize;
    for &dim in &entry.shape {
        elems = elems
            .checked_mul(dim)
            .ok_or_else(|| invalid("overlay tensor element count overflow"))?;
    }
    let expected_bytes = elems
        .checked_mul(dtype.itemsize())
        .ok_or_else(|| invalid("overlay tensor byte length overflow"))?;
    let declared_span = entry
        .end
        .checked_sub(entry.start)
        .ok_or_else(|| invalid(format!("overlay tensor '{}' has reversed data_offsets", spec.key)))?;
    if declared_span != expected_bytes as u64 {
        return Err(invalid(format!(
            "core overlay '{overlay}' tensor '{}' data_offsets span {declared_span} != expected {expected_bytes}",
            spec.key
        )));
    }
    Ok(expected_bytes)
}

fn open_overlay_file(path: &Path) -> std::io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Avoid blocking before fstat if a caller points an overlay at a FIFO.
        options.custom_flags(libc::O_NONBLOCK);
    }
    options.open(path)
}

/// Validate a safetensors file against `declaration` and materialize its exact target byte span.
pub fn materialize_overlay(
    declaration: &CoreOverlay,
    path: &Path,
) -> Result<MaterializedOverlay> {
    declaration
        .validate()
        .map_err(|error| invalid(error.to_string()))?;
    let mut file = open_overlay_file(path).map_err(|error| {
        invalid(format!(
            "open core overlay '{}' file '{}': {error}",
            declaration.name,
            path.display()
        ))
    })?;
    let meta = file.metadata().map_err(|error| {
        invalid(format!(
            "stat core overlay '{}' file '{}': {error}",
            declaration.name,
            path.display()
        ))
    })?;
    if !meta.is_file() {
        return Err(invalid(format!(
            "core overlay '{}' path '{}' is not a regular file",
            declaration.name,
            path.display()
        )));
    }
    let file_len = meta.len();
    let max_file_bytes = (declaration.nbytes as u64)
        .saturating_mul(2)
        .saturating_add(MAX_HEADER_BYTES)
        .min(MAX_FILE_LIMIT_BYTES);
    if file_len < 8 || file_len > max_file_bytes {
        return Err(invalid(format!(
            "core overlay '{}' file '{}' length {file_len} is outside [8, {max_file_bytes}]",
            declaration.name,
            path.display()
        )));
    }
    let mut header_len_buf = [0u8; 8];
    file.read_exact(&mut header_len_buf).map_err(|error| {
        invalid(format!(
            "read core overlay '{}' safetensors header length: {error}",
            declaration.name
        ))
    })?;
    let header_len = u64::from_le_bytes(header_len_buf);
    if header_len == 0 || header_len > MAX_HEADER_BYTES {
        return Err(invalid(format!(
            "core overlay '{}' safetensors header length {header_len} exceeds limit {MAX_HEADER_BYTES}",
            declaration.name
        )));
    }
    let data_base = 8u64
        .checked_add(header_len)
        .ok_or_else(|| invalid("safetensors header offset overflow"))?;
    if data_base > file_len {
        return Err(invalid(format!(
            "core overlay '{}' safetensors header exceeds file length {file_len}",
            declaration.name
        )));
    }
    let data_len = file_len - data_base;
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes).map_err(|error| {
        invalid(format!(
            "read core overlay '{}' safetensors header: {error}",
            declaration.name
        ))
    })?;
    let header = parse_safetensors_header(&header_bytes)?;

    // Verify all data_offsets are in bounds and pairwise disjoint.
    let mut file_spans: Vec<(u64, u64)> = Vec::with_capacity(header.tensors.len());
    for (key, entry) in &header.tensors {
        if entry.start > entry.end || entry.end > data_len {
            return Err(invalid(format!(
                "core overlay '{}' tensor '{key}' data_offsets [{}, {}] out of bounds (data_len={data_len})",
                declaration.name, entry.start, entry.end
            )));
        }
        file_spans.push((entry.start, entry.end));
    }
    file_spans.sort_unstable_by_key(|&(start, _)| start);
    for pair in file_spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(invalid(format!(
                "core overlay '{}' safetensors payload has overlapping data_offsets",
                declaration.name
            )));
        }
    }

    // 1. Validate required metadata key-value matches.
    for req in &declaration.required_metadata {
        match header.metadata.get(&req.key) {
            Some(actual) if actual == &req.value => {}
            Some(actual) => {
                return Err(invalid(format!(
                    "core overlay '{}' metadata '{}' is {:?}, expected {:?}",
                    declaration.name, req.key, actual, req.value
                )));
            }
            None => {
                return Err(invalid(format!(
                    "core overlay '{}' missing required metadata key '{}'",
                    declaration.name, req.key
                )));
            }
        }
    }

    // 2. Reject any undeclared tensor keys fail-closed.
    let declared_by_key: HashMap<&str, &OverlayTensor> = declaration
        .tensors
        .iter()
        .map(|tensor| (tensor.key.as_str(), tensor))
        .collect();
    for key in header.tensors.keys() {
        if !declared_by_key.contains_key(key.as_str()) {
            return Err(invalid(format!(
                "core overlay '{}' file contains unexpected tensor key '{key}'",
                declaration.name
            )));
        }
    }

    // 3. Materialize target buffer (zero-initialized).
    let mut output = vec![0u8; declaration.nbytes];
    let mut loaded_spans: HashMap<&str, (usize, usize)> =
        HashMap::with_capacity(header.tensors.len());

    // First pass: load all tensors present in the file and check required tensors.
    for spec in &declaration.tensors {
        let Some(entry) = header.tensors.get(&spec.key) else {
            if !spec.optional {
                return Err(invalid(format!(
                    "core overlay '{}' missing required tensor '{}'",
                    declaration.name, spec.key
                )));
            }
            continue;
        };
        let actual_nbytes = validate_tensor_shape_and_len(&declaration.name, spec, entry)?;
        let dst = &mut output[spec.offset..spec.offset + actual_nbytes];
        file.seek(SeekFrom::Start(data_base + entry.start))
            .map_err(|error| {
                invalid(format!(
                    "seek core overlay '{}' tensor '{}': {error}",
                    declaration.name, spec.key
                ))
            })?;
        file.read_exact(dst).map_err(|error| {
            invalid(format!(
                "read core overlay '{}' tensor '{}': {error}",
                declaration.name, spec.key
            ))
        })?;
        if spec.finite_only {
            let dtype = OverlayDtype::parse(&spec.dtype).expect("validated dtype");
            check_finite_elements(dtype, dst, &declaration.name, &spec.key)?;
        }
        loaded_spans.insert(spec.key.as_str(), (spec.offset, actual_nbytes));
    }

    // Second pass: populate omitted optional tensors via fallback_key or default_f32.
    // Resolution precedence when `spec.key` is absent from the file:
    //   1. Nearest ancestor along the `fallback_key` chain that is present in the file.
    //   2. Otherwise, `spec.default_f32` if declared, else the nearest ancestor's
    //      `default_f32` along the `fallback_key` chain.
    //   3. Otherwise, the span remains zero-filled.
    for spec in &declaration.tensors {
        if loaded_spans.contains_key(spec.key.as_str()) {
            continue;
        }
        let mut resolved_source: Option<(usize, usize)> = None;
        let mut resolved_default: Option<f32> = spec.default_f32;
        let mut cur_fb = spec.fallback_key.as_deref();
        while let Some(fb_key) = cur_fb {
            if let Some(&src) = loaded_spans.get(fb_key) {
                resolved_source = Some(src);
                break;
            }
            let fb_spec = declared_by_key.get(fb_key).copied();
            if resolved_default.is_none() {
                resolved_default = fb_spec.and_then(|t| t.default_f32);
            }
            cur_fb = fb_spec.and_then(|t| t.fallback_key.as_deref());
        }
        if let Some((src_off, src_len)) = resolved_source {
            // Note: fallback shares dtype, shape, and pad_leading_dim, so src_len <= spec.nbytes.
            output.copy_within(src_off..src_off + src_len, spec.offset);
            if spec.finite_only {
                let dtype = OverlayDtype::parse(&spec.dtype).expect("validated dtype");
                check_finite_elements(
                    dtype,
                    &output[spec.offset..spec.offset + src_len],
                    &declaration.name,
                    &spec.key,
                )?;
            }
        } else if let Some(default_val) = resolved_default {
            let pattern = default_val.to_le_bytes();
            for chunk in output[spec.offset..spec.offset + spec.nbytes].chunks_exact_mut(4) {
                chunk.copy_from_slice(&pattern);
            }
        }
    }

    // 4. Write metadata-derived FP32 scalars.
    for scalar in &declaration.metadata_scalars {
        let value = match header.metadata.get(&scalar.key) {
            Some(raw) => scalar
                .choices
                .iter()
                .find(|c| c.value == *raw)
                .map(|c| c.scalar)
                .ok_or_else(|| {
                    let allowed = scalar
                        .choices
                        .iter()
                        .map(|c| c.value.as_str())
                        .collect::<Vec<_>>()
                        .join(", ");
                    invalid(format!(
                        "core overlay '{}' metadata '{}' has unsupported value {:?} (allowed: {allowed})",
                        declaration.name, scalar.key, raw
                    ))
                })?,
            None => scalar.default_value.ok_or_else(|| {
                invalid(format!(
                    "core overlay '{}' missing required metadata key '{}'",
                    declaration.name, scalar.key
                ))
            })?,
        };
        output[scalar.offset..scalar.offset + 4].copy_from_slice(&value.to_le_bytes());
    }

    let digest = sha256_digest(&SHA256, &output);
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(digest.as_ref());
    Ok(MaterializedOverlay {
        name: declaration.name.clone(),
        buffer: declaration.buffer.clone(),
        offset: declaration.offset,
        bytes: Arc::from(output),
        sha256,
    })
}

/// Validate and materialize all operator-supplied `--core-overlay` entries against declarations.
pub fn load_overlays(
    declared: &[CoreOverlay],
    requested: &BTreeMap<String, PathBuf>,
) -> Result<Vec<MaterializedOverlay>> {
    if requested.is_empty() {
        return Ok(Vec::new());
    }
    let mut materialized = Vec::with_capacity(requested.len());
    for (name, path) in requested {
        if name.is_empty() {
            return Err(invalid("core overlay names must be nonempty"));
        }
        let Some(declaration) = declared.iter().find(|entry| entry.name == *name) else {
            if declared.is_empty() {
                return Err(invalid(format!(
                    "core overlay '{name}' is not declared by this model core (the core declares no overlays)"
                )));
            }
            let names = declared
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(invalid(format!(
                "core overlay '{name}' is not declared by this model core (declared: {names})"
            )));
        };
        materialized.push(materialize_overlay(declaration, path)?);
    }
    Ok(materialized)
}

/// Validate pre-materialized overlays against the core's declared `ModelContract.overlays`
/// without re-reading or re-hashing overlay files, returning them in canonical name order.
pub fn validate_materialized_overlays(
    declared: &[CoreOverlay],
    materialized: &[MaterializedOverlay],
) -> Result<Vec<MaterializedOverlay>> {
    if materialized.is_empty() {
        return Ok(Vec::new());
    }
    let mut seen = std::collections::BTreeSet::new();
    let mut validated = Vec::with_capacity(materialized.len());
    for overlay in materialized {
        if overlay.name.is_empty() {
            return Err(invalid("core overlay names must be nonempty"));
        }
        if !seen.insert(overlay.name.as_str()) {
            return Err(invalid(format!(
                "duplicate pre-materialized core overlay '{}'",
                overlay.name
            )));
        }
        let Some(declaration) = declared.iter().find(|entry| entry.name == overlay.name) else {
            if declared.is_empty() {
                return Err(invalid(format!(
                    "core overlay '{}' is not declared by this model core (the core declares no overlays)",
                    overlay.name
                )));
            }
            let names = declared
                .iter()
                .map(|entry| entry.name.as_str())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(invalid(format!(
                "core overlay '{}' is not declared by this model core (declared: {names})",
                overlay.name
            )));
        };
        if overlay.buffer != declaration.buffer
            || overlay.offset != declaration.offset
            || overlay.bytes.len() != declaration.nbytes
        {
            return Err(invalid(format!(
                "pre-materialized core overlay '{}' does not match declared target span '{}'[{}..{}]",
                overlay.name,
                declaration.buffer,
                declaration.offset,
                declaration.offset.saturating_add(declaration.nbytes),
            )));
        }
        validated.push(overlay.clone());
    }
    validated.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(validated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::contract::{
        OverlayMetadataRequirement, OverlayMetadataScalar, OverlayScalarChoice,
    };
    use std::io::Write;

    fn write_safetensors(
        dir: &Path,
        filename: &str,
        metadata: &[(&str, &str)],
        tensors: &[(&str, &str, &[usize], &[u8])],
    ) -> PathBuf {
        let mut header = serde_json::Map::new();
        if !metadata.is_empty() {
            let mut m = serde_json::Map::new();
            for &(k, v) in metadata {
                m.insert(k.to_owned(), serde_json::Value::String(v.to_owned()));
            }
            header.insert("__metadata__".to_owned(), serde_json::Value::Object(m));
        }
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let path = dir.join(filename);
        let mut file = File::create(&path).unwrap();
        file.write_all(&(header_bytes.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(&header_bytes).unwrap();
        file.write_all(&data).unwrap();
        path
    }

    fn sample_declaration() -> CoreOverlay {
        CoreOverlay {
            name: "slot".into(),
            buffer: "overlay.slot".into(),
            offset: 0,
            nbytes: 128,
            required_metadata: vec![OverlayMetadataRequirement {
                key: "format".into(),
                value: "test-v3".into(),
            }],
            tensors: vec![
                OverlayTensor {
                    key: "layers.0.primary".into(),
                    offset: 16,
                    nbytes: 36, // [3, 3] F32
                    dtype: "F32".into(),
                    shape: vec![3, 3],
                    optional: true,
                    finite_only: true,
                    default_f32: None,
                    pad_leading_dim: true,
                    fallback_key: None,
                },
                OverlayTensor {
                    key: "layers.0.secondary".into(),
                    offset: 64,
                    nbytes: 36,
                    dtype: "F32".into(),
                    shape: vec![3, 3],
                    optional: true,
                    finite_only: true,
                    default_f32: None,
                    pad_leading_dim: true,
                    fallback_key: Some("layers.0.primary".into()),
                },
                OverlayTensor {
                    key: "layers.0.scale".into(),
                    offset: 100,
                    nbytes: 4,
                    dtype: "F32".into(),
                    shape: vec![],
                    optional: true,
                    finite_only: true,
                    default_f32: Some(1.0),
                    pad_leading_dim: false,
                    fallback_key: None,
                },
            ],
            metadata_scalars: vec![
                OverlayMetadataScalar {
                    key: "flag_a".into(),
                    offset: 0,
                    choices: vec![
                        OverlayScalarChoice {
                            value: "true".into(),
                            scalar: 1.0,
                        },
                        OverlayScalarChoice {
                            value: "false".into(),
                            scalar: 0.0,
                        },
                    ],
                    default_value: Some(1.0),
                },
                OverlayMetadataScalar {
                    key: "flag_b".into(),
                    offset: 4,
                    choices: vec![
                        OverlayScalarChoice {
                            value: "soft".into(),
                            scalar: 0.0,
                        },
                        OverlayScalarChoice {
                            value: "hard".into(),
                            scalar: 1.0,
                        },
                    ],
                    default_value: Some(0.0),
                },
            ],
        }
    }

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "flare_overlay_test_{label}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn materializes_padded_fallback_default_and_metadata_scalars() {
        let dir = temp_dir("ok");
        let primary_vals: [f32; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // leading dim 2 into 3
        let primary_bytes: Vec<u8> = primary_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let path = write_safetensors(
            &dir,
            "ok.safetensors",
            &[("format", "test-v3"), ("flag_a", "false"), ("flag_b", "hard")],
            &[("layers.0.primary", "F32", &[2, 3], &primary_bytes)],
        );
        let decl = sample_declaration();
        let mat = materialize_overlay(&decl, &path).unwrap();
        assert_eq!(mat.bytes.len(), 128);
        // flag_a=false -> 0.0, flag_b=hard -> 1.0
        assert_eq!(f32::from_le_bytes(mat.bytes[0..4].try_into().unwrap()), 0.0);
        assert_eq!(f32::from_le_bytes(mat.bytes[4..8].try_into().unwrap()), 1.0);
        // layers.0.primary rows 0..2 copied, row 2 zero-padded
        assert_eq!(&mat.bytes[16..40], &primary_bytes[..]);
        assert_eq!(&mat.bytes[40..52], &[0u8; 12]);
        // layers.0.secondary fell back to layers.0.primary (exact same bytes + zero tail)
        assert_eq!(&mat.bytes[64..88], &primary_bytes[..]);
        assert_eq!(&mat.bytes[88..100], &[0u8; 12]);
        // omitted layers.0.scale received default_f32=1.0
        assert_eq!(
            f32::from_le_bytes(mat.bytes[100..104].try_into().unwrap()),
            1.0
        );
        // SHA-256 is deterministic and changes when bytes change.
        let mat2 = materialize_overlay(&decl, &path).unwrap();
        assert_eq!(mat.sha256, mat2.sha256);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_nan_unknown_key_bad_metadata_and_undeclared_overlay() {
        let dir = temp_dir("err");
        let decl = sample_declaration();

        // NaN rejected
        let nan_bytes: Vec<u8> = [1.0f32, f32::NAN, 0.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let nan_path = write_safetensors(
            &dir,
            "nan.safetensors",
            &[("format", "test-v3")],
            &[("layers.0.primary", "F32", &[1, 3], &nan_bytes)],
        );
        assert!(materialize_overlay(&decl, &nan_path).is_err());

        // Unexpected tensor key rejected
        let extra_path = write_safetensors(
            &dir,
            "extra.safetensors",
            &[("format", "test-v3")],
            &[("layers.99.primary", "F32", &[1, 3], &[0u8; 12])],
        );
        assert!(materialize_overlay(&decl, &extra_path).is_err());

        // Wrong required metadata rejected
        let bad_meta = write_safetensors(
            &dir,
            "bad_meta.safetensors",
            &[("format", "wrong-v1")],
            &[],
        );
        assert!(materialize_overlay(&decl, &bad_meta).is_err());

        // Unknown metadata scalar choice rejected
        let bad_choice = write_safetensors(
            &dir,
            "bad_choice.safetensors",
            &[("format", "test-v3"), ("flag_b", "turbo")],
            &[],
        );
        assert!(materialize_overlay(&decl, &bad_choice).is_err());

        // Undeclared overlay name rejected
        let mut req = BTreeMap::new();
        req.insert("unknown".into(), bad_meta.clone());
        assert!(load_overlays(&[decl], &req).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_nonfinite_low_precision_dtypes_missing_required_and_malformed_headers() {
        let dir = temp_dir("hardening");
        let lowp_decl = CoreOverlay {
            name: "lowp".into(),
            buffer: "overlay.lowp".into(),
            offset: 0,
            nbytes: 32,
            required_metadata: vec![],
            tensors: vec![
                OverlayTensor {
                    key: "b".into(),
                    offset: 0,
                    nbytes: 4,
                    dtype: "BF16".into(),
                    shape: vec![2],
                    optional: false,
                    finite_only: true,
                    default_f32: None,
                    pad_leading_dim: false,
                    fallback_key: None,
                },
                OverlayTensor {
                    key: "h".into(),
                    offset: 4,
                    nbytes: 4,
                    dtype: "F16".into(),
                    shape: vec![2],
                    optional: true,
                    finite_only: true,
                    default_f32: None,
                    pad_leading_dim: false,
                    fallback_key: None,
                },
                OverlayTensor {
                    key: "f8".into(),
                    offset: 8,
                    nbytes: 4,
                    dtype: "F8_E4M3".into(),
                    shape: vec![4],
                    optional: true,
                    finite_only: true,
                    default_f32: None,
                    pad_leading_dim: false,
                    fallback_key: None,
                },
            ],
            metadata_scalars: vec![OverlayMetadataScalar {
                key: "required_mode".into(),
                offset: 16,
                choices: vec![OverlayScalarChoice {
                    value: "on".into(),
                    scalar: 1.0,
                }],
                default_value: None,
            }],
        };

        // Missing required tensor rejected.
        let missing_req = write_safetensors(&dir, "missing_req.safetensors", &[("required_mode", "on")], &[]);
        assert!(materialize_overlay(&lowp_decl, &missing_req).is_err());

        // Missing required metadata_scalar (default_value: None) rejected.
        let ok_bf16 = [0u8, 0x3F, 0u8, 0x00];
        let missing_scalar = write_safetensors(
            &dir,
            "missing_scalar.safetensors",
            &[],
            &[("b", "BF16", &[2], &ok_bf16)],
        );
        assert!(materialize_overlay(&lowp_decl, &missing_scalar).is_err());

        // Valid baseline passes.
        let valid_path = write_safetensors(
            &dir,
            "valid.safetensors",
            &[("required_mode", "on")],
            &[
                ("b", "BF16", &[2], &ok_bf16),
                ("h", "F16", &[2], &[0x00, 0x3C, 0x00, 0x00]),
                ("f8", "F8_E4M3", &[4], &[0x38, 0x00, 0x7E, 0xFE]),
            ],
        );
        assert!(materialize_overlay(&lowp_decl, &valid_path).is_ok());

        // Non-finite BF16 (Inf 0x7F80), F16 (NaN 0x7E00), and F8_E4M3 (NaN 0x7F) rejected.
        let bad_bf16 = write_safetensors(
            &dir,
            "bad_bf16.safetensors",
            &[("required_mode", "on")],
            &[("b", "BF16", &[2], &[0x80, 0x7F, 0x00, 0x00])],
        );
        assert!(materialize_overlay(&lowp_decl, &bad_bf16).is_err());

        let bad_f16 = write_safetensors(
            &dir,
            "bad_f16.safetensors",
            &[("required_mode", "on")],
            &[
                ("b", "BF16", &[2], &ok_bf16),
                ("h", "F16", &[2], &[0x00, 0x7E, 0x00, 0x00]),
            ],
        );
        assert!(materialize_overlay(&lowp_decl, &bad_f16).is_err());

        let bad_f8 = write_safetensors(
            &dir,
            "bad_f8.safetensors",
            &[("required_mode", "on")],
            &[
                ("b", "BF16", &[2], &ok_bf16),
                ("f8", "F8_E4M3", &[4], &[0x00, 0x7F, 0x00, 0x00]),
            ],
        );
        assert!(materialize_overlay(&lowp_decl, &bad_f8).is_err());

        // Raw JSON header with duplicate tensor key rejected.
        let dup_header = br#"{"__metadata__":{"required_mode":"on"},"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#;
        let dup_path = dir.join("dup.safetensors");
        {
            let mut f = File::create(&dup_path).unwrap();
            f.write_all(&(dup_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(dup_header).unwrap();
            f.write_all(&ok_bf16).unwrap();
        }
        assert!(materialize_overlay(&lowp_decl, &dup_path).is_err());

        // Raw JSON header with overlapping data_offsets rejected.
        let ov_header = br#"{"__metadata__":{"required_mode":"on"},"b":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]},"h":{"dtype":"F16","shape":[2],"data_offsets":[2,6]}}"#;
        let ov_path = dir.join("overlap.safetensors");
        {
            let mut f = File::create(&ov_path).unwrap();
            f.write_all(&(ov_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(ov_header).unwrap();
            f.write_all(&[0u8; 6]).unwrap();
        }
        assert!(materialize_overlay(&lowp_decl, &ov_path).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn rejects_fifo_without_blocking() {
        use std::ffi::CString;
        use std::os::unix::ffi::OsStrExt;

        let dir = temp_dir("fifo");
        let fifo = dir.join("pipe.safetensors");
        let c_path = CString::new(fifo.as_os_str().as_bytes()).unwrap();
        let rc = unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) };
        assert_eq!(rc, 0, "mkfifo failed");

        let decl = sample_declaration();
        let err = materialize_overlay(&decl, &fifo).unwrap_err().to_string();
        assert!(err.contains("not a regular file"), "unexpected error: {err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rejects_duplicate_and_non_string_metadata_keys_and_accepts_null_metadata() {
        let dir = temp_dir("meta_visitor");
        let decl = CoreOverlay {
            name: "slot".into(),
            buffer: "overlay.slot".into(),
            offset: 0,
            nbytes: 16,
            required_metadata: Vec::new(),
            tensors: vec![OverlayTensor {
                key: "w".into(),
                offset: 0,
                nbytes: 4,
                dtype: "F32".into(),
                shape: vec![1],
                optional: false,
                finite_only: true,
                default_f32: None,
                pad_leading_dim: false,
                fallback_key: None,
            }],
            metadata_scalars: Vec::new(),
        };
        let one_f32 = 1.0f32.to_le_bytes();

        // Duplicate key inside __metadata__ is rejected.
        let dup_meta_header = br#"{"__metadata__":{"k":"first","k":"second"},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let dup_meta_path = dir.join("dup_meta.safetensors");
        {
            let mut f = File::create(&dup_meta_path).unwrap();
            f.write_all(&(dup_meta_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(dup_meta_header).unwrap();
            f.write_all(&one_f32).unwrap();
        }
        let err = materialize_overlay(&decl, &dup_meta_path).unwrap_err().to_string();
        assert!(err.contains("duplicate __metadata__ key"), "unexpected error: {err}");

        // Non-string value inside __metadata__ is rejected.
        let bad_val_header = br#"{"__metadata__":{"k":123},"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let bad_val_path = dir.join("bad_val.safetensors");
        {
            let mut f = File::create(&bad_val_path).unwrap();
            f.write_all(&(bad_val_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(bad_val_header).unwrap();
            f.write_all(&one_f32).unwrap();
        }
        assert!(materialize_overlay(&decl, &bad_val_path).is_err());

        // Null __metadata__ is accepted when no required metadata keys exist.
        let null_meta_header = br#"{"__metadata__":null,"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let null_meta_path = dir.join("null_meta.safetensors");
        {
            let mut f = File::create(&null_meta_path).unwrap();
            f.write_all(&(null_meta_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(null_meta_header).unwrap();
            f.write_all(&one_f32).unwrap();
        }
        let mat = materialize_overlay(&decl, &null_meta_path).unwrap();
        assert_eq!(mat.name(), "slot");
        assert_eq!(&mat.bytes()[..4], &one_f32);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn validate_materialized_overlays_checks_contract_binding_and_sorts_canonically() {
        let mut decl_a = sample_declaration();
        decl_a.name = "alpha".into();
        decl_a.buffer = "buf_a".into();
        let mut decl_b = sample_declaration();
        decl_b.name = "beta".into();
        decl_b.buffer = "buf_b".into();
        let declared = vec![decl_a.clone(), decl_b.clone()];

        let mat_a = MaterializedOverlay::for_test("alpha", "buf_a", 0, vec![1u8; 128]);
        let mat_b = MaterializedOverlay::for_test("beta", "buf_b", 0, vec![2u8; 128]);

        // Unsorted input is validated and returned sorted by name.
        let validated =
            validate_materialized_overlays(&declared, &[mat_b.clone(), mat_a.clone()]).unwrap();
        assert_eq!(validated.len(), 2);
        assert_eq!(validated[0].name(), "alpha");
        assert_eq!(validated[1].name(), "beta");

        // Duplicate name rejected.
        assert!(validate_materialized_overlays(&declared, &[mat_a.clone(), mat_a.clone()]).is_err());

        // Undeclared overlay rejected.
        let mat_c = MaterializedOverlay::for_test("gamma", "buf_a", 0, vec![0u8; 128]);
        assert!(validate_materialized_overlays(&declared, &[mat_c]).is_err());

        // Mismatched buffer, offset, or byte length rejected.
        let bad_buf = MaterializedOverlay::for_test("alpha", "buf_b", 0, vec![0u8; 128]);
        let bad_off = MaterializedOverlay::for_test("alpha", "buf_a", 4, vec![0u8; 128]);
        let bad_len = MaterializedOverlay::for_test("alpha", "buf_a", 0, vec![0u8; 64]);
        assert!(validate_materialized_overlays(&declared, &[bad_buf]).is_err());
        assert!(validate_materialized_overlays(&declared, &[bad_off]).is_err());
        assert!(validate_materialized_overlays(&declared, &[bad_len]).is_err());
    }

    #[test]
    fn fallback_key_chains_inherit_ancestor_default_f32_with_documented_precedence() {
        let dir = temp_dir("fallback_default");
        // Chain layout:
        //   root (offset 0, default 1.5)
        //   <- mid (offset 8, default None, fallback root)
        //   <- leaf (offset 16, default None, fallback mid)
        //   <- custom_leaf (offset 24, default 3.5, fallback root)
        let decl = CoreOverlay {
            name: "fb".into(),
            buffer: "overlay.fb".into(),
            offset: 0,
            nbytes: 32,
            required_metadata: Vec::new(),
            tensors: vec![
                OverlayTensor {
                    key: "root".into(),
                    offset: 0,
                    nbytes: 8,
                    dtype: "F32".into(),
                    shape: vec![2],
                    optional: true,
                    finite_only: true,
                    default_f32: Some(1.5),
                    pad_leading_dim: false,
                    fallback_key: None,
                },
                OverlayTensor {
                    key: "mid".into(),
                    offset: 8,
                    nbytes: 8,
                    dtype: "F32".into(),
                    shape: vec![2],
                    optional: true,
                    finite_only: true,
                    default_f32: None,
                    pad_leading_dim: false,
                    fallback_key: Some("root".into()),
                },
                OverlayTensor {
                    key: "leaf".into(),
                    offset: 16,
                    nbytes: 8,
                    dtype: "F32".into(),
                    shape: vec![2],
                    optional: true,
                    finite_only: true,
                    default_f32: None,
                    pad_leading_dim: false,
                    fallback_key: Some("mid".into()),
                },
                OverlayTensor {
                    key: "custom_leaf".into(),
                    offset: 24,
                    nbytes: 8,
                    dtype: "F32".into(),
                    shape: vec![2],
                    optional: true,
                    finite_only: true,
                    default_f32: Some(3.5),
                    pad_leading_dim: false,
                    fallback_key: Some("root".into()),
                },
            ],
            metadata_scalars: Vec::new(),
        };

        let read_f32s = |bytes: &[u8], off: usize| -> [f32; 2] {
            [
                f32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()),
                f32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap()),
            ]
        };

        // 1. All omitted from file: mid & leaf inherit root's default (1.5); custom_leaf uses its own default (3.5).
        let empty = write_safetensors(&dir, "empty.safetensors", &[], &[]);
        let mat_empty = materialize_overlay(&decl, &empty).unwrap();
        assert_eq!(read_f32s(mat_empty.bytes(), 0), [1.5, 1.5]);
        assert_eq!(read_f32s(mat_empty.bytes(), 8), [1.5, 1.5]);
        assert_eq!(read_f32s(mat_empty.bytes(), 16), [1.5, 1.5]);
        assert_eq!(read_f32s(mat_empty.bytes(), 24), [3.5, 3.5]);

        // 2. When ancestor root IS present in file, file data overrides both ancestor and custom_leaf defaults.
        let mut root_bytes = Vec::new();
        root_bytes.extend_from_slice(&7.0f32.to_le_bytes());
        root_bytes.extend_from_slice(&8.0f32.to_le_bytes());
        let with_root = write_safetensors(
            &dir,
            "with_root.safetensors",
            &[],
            &[("root", "F32", &[2], &root_bytes)],
        );
        let mat_root = materialize_overlay(&decl, &with_root).unwrap();
        assert_eq!(read_f32s(mat_root.bytes(), 0), [7.0, 8.0]);
        assert_eq!(read_f32s(mat_root.bytes(), 8), [7.0, 8.0]);
        assert_eq!(read_f32s(mat_root.bytes(), 16), [7.0, 8.0]);
        assert_eq!(read_f32s(mat_root.bytes(), 24), [7.0, 8.0]);

        // 3. Nearest ancestor default wins when an intermediate tensor declares its own default_f32.
        let mut nearest_decl = decl.clone();
        nearest_decl.tensors[1].default_f32 = Some(2.25);
        let mat_nearest = materialize_overlay(&nearest_decl, &empty).unwrap();
        assert_eq!(read_f32s(mat_nearest.bytes(), 0), [1.5, 1.5]);
        assert_eq!(read_f32s(mat_nearest.bytes(), 8), [2.25, 2.25]);
        assert_eq!(read_f32s(mat_nearest.bytes(), 16), [2.25, 2.25]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn guard_boundaries_cover_accessors_caps_padding_data_offsets_and_selection() {
        let dir = temp_dir("guard_boundaries");
        let decl_a = CoreOverlay {
            name: "alpha".into(),
            buffer: "buf.alpha".into(),
            offset: 16,
            nbytes: 32,
            required_metadata: vec![crate::model::contract::OverlayMetadataRequirement {
                key: "note".into(),
                value: "line1\nline2".into(),
            }],
            tensors: vec![OverlayTensor {
                key: "mat".into(),
                offset: 0,
                nbytes: 32,
                dtype: "F32".into(),
                shape: vec![2, 4],
                optional: false,
                finite_only: true,
                default_f32: None,
                pad_leading_dim: true,
                fallback_key: None,
            }],
            metadata_scalars: Vec::new(),
        };
        let mut decl_b = decl_a.clone();
        decl_b.name = "beta".into();
        decl_b.buffer = "buf.beta".into();
        decl_b.offset = 48;

        // 1. Escaped JSON string value in __metadata__ (exercises visit_string), full leading
        //    dimension with pad_leading_dim=true (`entry.shape[0] == spec.shape[0]`), and
        //    accessors/digest_map.
        let full_data: Vec<u8> = (1..=8).flat_map(|i| (i as f32).to_le_bytes()).collect();
        let escaped_header = br#"{"__metadata__":{"note":"line1\nline2"},"mat":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}}"#;
        let escaped_path = dir.join("escaped_full.safetensors");
        {
            let mut f = File::create(&escaped_path).unwrap();
            f.write_all(&(escaped_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(escaped_header).unwrap();
            f.write_all(&full_data).unwrap();
        }
        let mut req = BTreeMap::new();
        req.insert("beta".into(), escaped_path.clone());
        let loaded = load_overlays(&[decl_a.clone(), decl_b.clone()], &req).unwrap();
        assert_eq!(loaded.len(), 1);
        let mat = &loaded[0];
        assert_eq!(mat.name(), "beta");
        assert_eq!(mat.buffer(), "buf.beta");
        assert_eq!(mat.offset(), 48);
        assert_eq!(mat.bytes(), full_data.as_slice());
        let expected_digest = sha256_digest(&SHA256, &full_data);
        assert_eq!(mat.sha256().as_slice(), expected_digest.as_ref());
        let expected_hex: String = expected_digest
            .as_ref()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        assert_eq!(mat.sha256_hex(), expected_hex);
        let digest_map = overlay_digest_map(&loaded);
        assert_eq!(digest_map.len(), 1);
        assert_eq!(digest_map.get("beta").map(String::as_str), Some(expected_hex.as_str()));

        // 2. pad_leading_dim rejections: leading dim == 0, leading dim > declared, trailing dim mismatch.
        let zero_lead = write_safetensors(
            &dir,
            "zero_lead.safetensors",
            &[("note", "line1\nline2")],
            &[("mat", "F32", &[0, 4], &[])],
        );
        assert!(materialize_overlay(&decl_a, &zero_lead).is_err());

        let over_lead_data = vec![0u8; 3 * 4 * 4];
        let over_lead = write_safetensors(
            &dir,
            "over_lead.safetensors",
            &[("note", "line1\nline2")],
            &[("mat", "F32", &[3, 4], &over_lead_data)],
        );
        assert!(materialize_overlay(&decl_a, &over_lead).is_err());

        let bad_trail_data = vec![0u8; 2 * 3 * 4];
        let bad_trail = write_safetensors(
            &dir,
            "bad_trail.safetensors",
            &[("note", "line1\nline2")],
            &[("mat", "F32", &[2, 3], &bad_trail_data)],
        );
        assert!(materialize_overlay(&decl_a, &bad_trail).is_err());

        // 3. Reversed data_offsets and data_offsets exceeding data_len rejected.
        let rev_header = br#"{"__metadata__":{"note":"line1\nline2"},"mat":{"dtype":"F32","shape":[2,4],"data_offsets":[32,0]}}"#;
        let rev_path = dir.join("reversed.safetensors");
        {
            let mut f = File::create(&rev_path).unwrap();
            f.write_all(&(rev_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(rev_header).unwrap();
            f.write_all(&full_data).unwrap();
        }
        let err = materialize_overlay(&decl_a, &rev_path).unwrap_err().to_string();
        assert!(err.contains("out of bounds"), "unexpected error: {err}");

        let oob_header = br#"{"__metadata__":{"note":"line1\nline2"},"mat":{"dtype":"F32","shape":[2,4],"data_offsets":[0,32]}}"#;
        let oob_path = dir.join("oob_data.safetensors");
        {
            let mut f = File::create(&oob_path).unwrap();
            f.write_all(&(oob_header.len() as u64).to_le_bytes()).unwrap();
            f.write_all(oob_header).unwrap();
            f.write_all(&full_data[..31]).unwrap();
        }
        let err = materialize_overlay(&decl_a, &oob_path).unwrap_err().to_string();
        assert!(err.contains("out of bounds"), "unexpected error: {err}");

        // 4. File-size and header-size cap boundaries (using sparse files via set_len).
        const EXPECTED_MAX_HEADER: u64 = 16 * 1024 * 1024;
        const EXPECTED_MAX_FILE: u64 = 512 * 1024 * 1024;
        let tiny7 = dir.join("tiny7.safetensors");
        std::fs::write(&tiny7, [0u8; 7]).unwrap();
        let err = materialize_overlay(&decl_a, &tiny7).unwrap_err().to_string();
        assert!(err.contains("outside [8,"), "unexpected error: {err}");

        let exact8_zero_hdr = dir.join("exact8.safetensors");
        std::fs::write(&exact8_zero_hdr, 0u64.to_le_bytes()).unwrap();
        let err = materialize_overlay(&decl_a, &exact8_zero_hdr)
            .unwrap_err()
            .to_string();
        assert!(err.contains("header length 0"), "unexpected error: {err}");

        let over_hdr = dir.join("over_hdr.safetensors");
        std::fs::write(&over_hdr, (EXPECTED_MAX_HEADER + 1).to_le_bytes()).unwrap();
        let err = materialize_overlay(&decl_a, &over_hdr)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds limit"), "unexpected error: {err}");

        // Exact 16 MiB header passes the header-length cap and fails JSON parsing instead.
        let exact_hdr = dir.join("exact_hdr.safetensors");
        {
            let mut f = File::create(&exact_hdr).unwrap();
            f.write_all(&EXPECTED_MAX_HEADER.to_le_bytes()).unwrap();
            // Sparse file of exact size 8 + 16 MiB (all zeroes => invalid JSON).
            // For a small declaration (nbytes = 32), max_file_bytes = 64 + 16 MiB > 8 + 16 MiB.
            f.set_len(8 + EXPECTED_MAX_HEADER).unwrap();
        }
        let err = materialize_overlay(&decl_a, &exact_hdr)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("invalid safetensors header"),
            "expected JSON error at exact 16 MiB header, got: {err}"
        );

        // Exact dynamic file limit (64 + 16 MiB) passes size check; +1 byte fails size check.
        let dyn_limit = (decl_a.nbytes as u64) * 2 + EXPECTED_MAX_HEADER;
        let over_min = dir.join("over_min.safetensors");
        {
            let f = File::create(&over_min).unwrap();
            f.set_len(dyn_limit + 1).unwrap();
        }
        let err = materialize_overlay(&decl_a, &over_min)
            .unwrap_err()
            .to_string();
        assert!(err.contains("outside [8,"), "unexpected error: {err}");

        let exact_min = dir.join("exact_min.safetensors");
        {
            let f = File::create(&exact_min).unwrap();
            f.set_len(dyn_limit).unwrap();
        }
        let err = materialize_overlay(&decl_a, &exact_min)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("header length 0"),
            "expected size check to pass at exact limit, got: {err}"
        );

        // Hard 512 MiB ceiling: oversized declaration still caps file length at 512 MiB.
        let mut huge_decl = decl_a.clone();
        huge_decl.nbytes = 300 * 1024 * 1024;
        huge_decl.tensors[0].nbytes = 300 * 1024 * 1024;
        huge_decl.tensors[0].shape = vec![75 * 1024 * 1024];
        let over_max = dir.join("over_max.safetensors");
        {
            let f = File::create(&over_max).unwrap();
            f.set_len(EXPECTED_MAX_FILE + 1).unwrap();
        }
        let err = materialize_overlay(&huge_decl, &over_max)
            .unwrap_err()
            .to_string();
        assert!(err.contains("outside [8,"), "unexpected error: {err}");

        let exact_max = dir.join("exact_max.safetensors");
        {
            let f = File::create(&exact_max).unwrap();
            f.set_len(EXPECTED_MAX_FILE).unwrap();
        }
        let err = materialize_overlay(&huge_decl, &exact_max)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("header length 0"),
            "expected hard 512 MiB cap to accept exact 512 MiB, got: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
