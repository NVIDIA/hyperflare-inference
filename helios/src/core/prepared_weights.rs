/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Lossless encoding of prepared weight catalogs inside signed rank metadata.

use super::{
    invalid,
    schema::{self, wire},
};
use crate::{Result, runtime_core::wire as runtime};
use prost::Message;
use std::{
    borrow::Cow,
    io::{Cursor, Read, Write},
};

/// Prepared weight catalog version written by exporters and accepted by readers.
pub const CATALOG_VERSION: u32 = 1;
const WINDOW_LOG: u32 = 23;
/// Bound on the separate byte runs of one strided layout.
const MAX_RUNS: usize = 1 << 20;

/// Check the catalog representation without decompressing untrusted bytes.
pub fn validate_wrapper(body: &wire::RankBody) -> Result<()> {
    if let Some(compressed) = &body.compressed_prepared_weights {
        if body.prepared_weights.is_some() {
            return Err(invalid(
                "rank has both inline and compressed prepared weight catalogs",
            ));
        }
        if compressed.zstd.is_empty()
            || compressed.zstd.len() > schema::MAX_BODY
            || compressed.decoded_nbytes == 0
            || compressed.decoded_nbytes > schema::MAX_BODY as u64
        {
            return Err(invalid("invalid compressed prepared weight catalog length"));
        }
    }
    Ok(())
}

fn field_nbytes(tag: u32, payload: u64) -> Result<u64> {
    let prefix =
        prost::encoding::key_len(tag) as u64 + prost::encoding::encoded_len_varint(payload) as u64;
    payload
        .checked_add(prefix)
        .ok_or_else(|| invalid("prepared weight metadata length overflow"))
}

/// Bound the rank metadata with its catalog reconstructed in the inline representation.
/// The original signed length retains unknown fields and noncanonical wire overhead.
pub fn reconstructed_rank_nbytes(body: &wire::RankBody, signed_nbytes: usize) -> Result<u64> {
    validate_wrapper(body)?;
    let mut nbytes = signed_nbytes as u64;
    if let Some(compressed) = &body.compressed_prepared_weights {
        let stored_field = field_nbytes(17, compressed.encoded_len() as u64)?;
        let decoded_field = field_nbytes(16, compressed.decoded_nbytes)?;
        nbytes = nbytes
            .checked_sub(stored_field)
            .and_then(|value| value.checked_add(decoded_field))
            .ok_or_else(|| invalid("prepared weight metadata length overflow"))?;
    }
    if nbytes > schema::MAX_BODY as u64 {
        return Err(invalid("reconstructed rank body exceeds its limit"));
    }
    Ok(nbytes)
}

/// Read a catalog from authenticated rank metadata, bounded unverified inspection,
/// or trusted preparation input.
/// Compressed catalogs are temporary owners; inline catalogs remain borrowed.
pub fn catalog(body: &wire::RankBody) -> Result<Option<Cow<'_, wire::PreparedWeightCatalog>>> {
    reconstructed_rank_nbytes(body, body.encoded_len())?;
    if let Some(catalog) = &body.prepared_weights {
        return Ok(Some(Cow::Borrowed(catalog)));
    }
    decode_compressed_catalog(body).map(|catalog| catalog.map(Cow::Owned))
}

/// Decode a compressed catalog whose reconstructed rank size was already bounded.
pub(crate) fn decode_compressed_catalog(
    body: &wire::RankBody,
) -> Result<Option<wire::PreparedWeightCatalog>> {
    validate_wrapper(body)?;
    let Some(compressed) = &body.compressed_prepared_weights else {
        return Ok(None);
    };
    let mut decoder =
        zstd::stream::read::Decoder::with_buffer(Cursor::new(compressed.zstd.as_slice()))
            .map_err(|error| invalid(format!("create prepared weight decompressor: {error}")))?
            .single_frame();
    decoder
        .window_log_max(WINDOW_LOG)
        .map_err(|error| invalid(format!("set prepared weight decoder window: {error}")))?;
    let mut decoded = vec![0; compressed.decoded_nbytes as usize];
    decoder
        .read_exact(&mut decoded)
        .map_err(|error| invalid(format!("decode prepared weight catalog: {error}")))?;
    let mut extra = [0u8; 1];
    if decoder
        .read(&mut extra)
        .map_err(|error| invalid(format!("finish prepared weight catalog: {error}")))?
        != 0
    {
        return Err(invalid(
            "prepared weight catalog decoded length differs from its declaration",
        ));
    }
    if decoder.finish().position() != compressed.zstd.len() as u64 {
        return Err(invalid(
            "compressed prepared weight catalog has trailing bytes",
        ));
    }
    let catalog = wire::PreparedWeightCatalog::decode(decoded.as_slice())
        .map_err(|error| invalid(format!("invalid prepared weight catalog: {error}")))?;
    Ok(Some(catalog))
}

/// Replace an inline catalog with its zstd encoding when that reduces signed metadata.
pub fn compact(body: &mut wire::RankBody) -> Result<()> {
    reconstructed_rank_nbytes(body, body.encoded_len())?;
    let Some(catalog) = &body.prepared_weights else {
        return Ok(());
    };
    let decoded = catalog.encode_to_vec();
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 3)
        .map_err(|error| invalid(format!("create prepared weight compressor: {error}")))?;
    encoder
        .window_log(WINDOW_LOG)
        .map_err(|error| invalid(format!("set prepared weight compressor window: {error}")))?;
    encoder
        .set_pledged_src_size(Some(decoded.len() as u64))
        .map_err(|error| invalid(format!("set prepared weight catalog length: {error}")))?;
    encoder
        .include_checksum(true)
        .map_err(|error| invalid(format!("set prepared weight checksum: {error}")))?;
    encoder
        .include_contentsize(true)
        .map_err(|error| invalid(format!("set prepared weight content size: {error}")))?;
    encoder
        .write_all(&decoded)
        .map_err(|error| invalid(format!("compress prepared weight catalog: {error}")))?;
    let compressed = wire::CompressedPreparedWeightCatalog {
        zstd: encoder
            .finish()
            .map_err(|error| invalid(format!("finish prepared weight compression: {error}")))?,
        decoded_nbytes: decoded.len() as u64,
    };
    if field_nbytes(17, compressed.encoded_len() as u64)? < field_nbytes(16, decoded.len() as u64)?
    {
        body.prepared_weights = None;
        body.compressed_prepared_weights = Some(compressed);
    }
    Ok(())
}

/// Bytes the loader rewrites for one relocation.
pub fn relocation_width(kind: i32) -> Result<u64> {
    match runtime::RelocationKind::try_from(kind) {
        Ok(runtime::RelocationKind::Pointer) => Ok(8),
        Ok(runtime::RelocationKind::TensorMap) => Ok(128),
        Err(_) => Err(invalid(format!("unknown relocation kind {kind}"))),
    }
}

/// Sorted, disjoint union of half-open ranges.
pub fn merge_ranges(mut ranges: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    ranges.retain(|(start, end)| start < end);
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in ranges {
        if let Some(last) = merged.last_mut().filter(|last| start <= last.1) {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

/// Extent of a tensor layout, validating shape, stride and element width.
pub fn element_extent(
    name: &str,
    element_bytes: u64,
    shape: &[u64],
    stride: &[u64],
) -> Result<u64> {
    if element_bytes == 0 {
        return Err(invalid(format!("weight view {name:?} has no element width")));
    }
    if shape.len() != stride.len() {
        return Err(invalid(format!(
            "weight view {name:?} shape and stride ranks differ"
        )));
    }
    if shape.iter().any(|size| *size == 0) {
        return Err(invalid(format!(
            "weight view {name:?} has an empty dimension"
        )));
    }
    let extent = shape
        .iter()
        .zip(stride)
        .try_fold(1u64, |extent, (&size, &stride)| {
            (size - 1)
                .checked_mul(stride)
                .and_then(|span| extent.checked_add(span))
        })
        .and_then(|extent| extent.checked_mul(element_bytes))
        .ok_or_else(|| invalid(format!("weight view {name:?} extent overflow")))?;
    Ok(extent)
}

/// Exact occupied byte intervals of a tensor layout, relative to offset 0.
/// A strided dimension contributes separate runs; a view never owns its holes.
pub fn occupied_runs(
    name: &str,
    element_bytes: u64,
    shape: &[u64],
    stride: &[u64],
) -> Result<Vec<(u64, u64)>> {
    let _ = element_extent(name, element_bytes, shape, stride)?;
    let mut dimensions: Vec<(u64, u64)> = shape
        .iter()
        .copied()
        .zip(stride.iter().copied())
        .filter(|(size, _)| *size > 1)
        .collect();
    for (size, stride) in &dimensions {
        if *stride == 0 {
            return Err(invalid(format!(
                "weight view {name:?} broadcasts dimension {size} over one address"
            )));
        }
    }
    if dimensions.is_empty() {
        return Ok(vec![(0, element_bytes)]);
    }
    // Fold dimensions by byte stride so a transposed or permuted contiguous
    // view becomes one run instead of one run per element.
    dimensions.sort_unstable_by_key(|(_, stride)| *stride);
    let mut run_elements = 1u64;
    let mut folded = 0;
    while folded < dimensions.len() {
        let (size, stride) = dimensions[folded];
        if stride != run_elements {
            break;
        }
        run_elements = run_elements
            .checked_mul(size)
            .ok_or_else(|| invalid("weight view run overflow"))?;
        folded += 1;
    }
    let run = run_elements
        .checked_mul(element_bytes)
        .ok_or_else(|| invalid("weight view run overflow"))?;
    let outer = &dimensions[folded..];
    if outer.is_empty() {
        return Ok(vec![(0, run)]);
    }
    let count = outer.iter().try_fold(1u64, |count, (size, _)| {
        count
            .checked_mul(*size)
            .ok_or_else(|| invalid("weight view run count overflow"))
    })?;
    if count > MAX_RUNS as u64 {
        return Err(invalid(format!(
            "weight view {name:?} needs {count} runs, above the {MAX_RUNS} run limit"
        )));
    }
    let mut runs = Vec::with_capacity(count as usize);
    let mut indices = vec![0u64; outer.len()];
    loop {
        let mut start = 0u64;
        for (index, (_, stride)) in indices.iter().zip(outer) {
            start = start
                .checked_add(
                    index
                        .checked_mul(*stride)
                        .ok_or_else(|| invalid("weight view offset overflow"))?,
                )
                .ok_or_else(|| invalid("weight view offset overflow"))?;
        }
        let begin = start
            .checked_mul(element_bytes)
            .ok_or_else(|| invalid("weight view offset overflow"))?;
        let end = begin
            .checked_add(run)
            .ok_or_else(|| invalid("weight view offset overflow"))?;
        runs.push((begin, end));
        let mut dimension = 0;
        loop {
            if dimension == outer.len() {
                return Ok(merge_ranges(runs));
            }
            indices[dimension] += 1;
            if indices[dimension] < outer[dimension].0 {
                break;
            }
            indices[dimension] = 0;
            dimension += 1;
        }
    }
}

/// True when any half-open interval `(offset + lo, offset + hi)` in a sorted,
/// non-overlapping slice overlaps `[start, end)`.
pub fn sorted_ranges_overlap(
    sorted_ranges: &[(u64, u64)],
    offset: u64,
    start: u64,
    end: u64,
) -> bool {
    if start >= end || sorted_ranges.is_empty() {
        return false;
    }
    let idx = sorted_ranges.partition_point(|&(_, rel_end)| offset.saturating_add(rel_end) <= start);
    sorted_ranges
        .get(idx)
        .is_some_and(|&(rel_start, _)| offset.saturating_add(rel_start) < end)
}

#[cfg(test)]
#[path = "prepared_weights_tests.rs"]
mod tests;
