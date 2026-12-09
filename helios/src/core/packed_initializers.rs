/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

//! Delta-encoded packing and iteration for sparse payload initializers inside `RankBody`.

use super::{invalid, schema::wire};
use crate::Result;
use prost::Message;
use std::collections::BTreeMap;

pub(super) const PACKED_INITIALIZER_MIN_RUNS: usize = 4;
// Switching the entire core's reader requirement must recover a material fraction
// of the 128 MiB rank metadata budget from initializer framing alone.
pub(super) const MIN_RANK_SAVINGS: usize = super::schema::MAX_BODY / 16;

/// Maximum number of decoded runs permitted across all `packed_initializers` in one `RankBody`.
/// Prevents a small wire payload of 1-byte lengths/gaps from expanding into unbounded per-run
/// structures during validation or runtime core materialization.
pub const MAX_PACKED_INITIALIZER_RUNS: usize = 1 << 20;

/// One decoded run from a [`wire::PackedSparseInitializer`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PackedRun {
    pub destination_offset: u64,
    pub relative_source_offset: u64,
    pub source_offset: u64,
    pub nbytes: u64,
}

/// Unified borrowed view of one contiguous initializer run from either `RankBody.initializers`
/// or `RankBody.packed_initializers`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResolvedInitializer<'a> {
    pub allocation: &'a str,
    pub destination_offset: u64,
    pub payload_id: &'a [u8],
    pub role: i32,
    pub source_offset: u64,
    pub nbytes: u64,
}

/// Zero-allocation protobuf wire pre-scan enforcing [`MAX_PACKED_INITIALIZER_RUNS`] on every
/// `RankBody.packed_initializers` entry (field 20) before `prost::Message::decode` allocates
/// `Vec<u64>` vectors for `destination_gaps` (field 3), `lengths` (field 4), or `source_offsets`
/// (field 5).
pub fn validate_packed_wire_run_counts(mut rank_bytes: &[u8]) -> Result<()> {
    use prost::encoding::{WireType, decode_key, decode_varint, skip_field};

    fn count_packed_varints(mut buf: &[u8], limit: usize) -> Result<usize> {
        let mut count = 0usize;
        while !buf.is_empty() {
            decode_varint(&mut buf).map_err(|_| invalid("invalid packed initializer varint"))?;
            count = count
                .checked_add(1)
                .ok_or_else(|| invalid("packed sparse initializer run count overflow"))?;
            if count > limit {
                return Err(invalid(format!(
                    "packed sparse initializer run count exceeds {MAX_PACKED_INITIALIZER_RUNS} limit",
                )));
            }
        }
        Ok(count)
    }

    let mut total_runs = 0usize;
    while !rank_bytes.is_empty() {
        let (tag, wire_type) =
            decode_key(&mut rank_bytes).map_err(|_| invalid("invalid rank body"))?;
        if tag == 20 && wire_type == WireType::LengthDelimited {
            let len = decode_varint(&mut rank_bytes).map_err(|_| invalid("invalid rank body"))?;
            let len = usize::try_from(len).map_err(|_| invalid("invalid rank body"))?;
            if len > rank_bytes.len() {
                return Err(invalid("invalid rank body"));
            }
            let (mut entry, rest) = rank_bytes.split_at(len);
            rank_bytes = rest;

            let mut gaps = 0usize;
            let mut lengths = 0usize;
            let mut sources = 0usize;
            while !entry.is_empty() {
                let (sub_tag, sub_wt) =
                    decode_key(&mut entry).map_err(|_| invalid("invalid rank body"))?;
                match (sub_tag, sub_wt) {
                    (3 | 4 | 5, WireType::LengthDelimited) => {
                        let flen =
                            decode_varint(&mut entry).map_err(|_| invalid("invalid rank body"))?;
                        let flen =
                            usize::try_from(flen).map_err(|_| invalid("invalid rank body"))?;
                        if flen > entry.len() {
                            return Err(invalid("invalid rank body"));
                        }
                        let (field_bytes, frest) = entry.split_at(flen);
                        entry = frest;
                        let target = match sub_tag {
                            3 => &mut gaps,
                            4 => &mut lengths,
                            _ => &mut sources,
                        };
                        let remaining = MAX_PACKED_INITIALIZER_RUNS.saturating_sub(*target);
                        let added = count_packed_varints(field_bytes, remaining)?;
                        *target += added;
                    }
                    (3 | 4 | 5, WireType::Varint) => {
                        decode_varint(&mut entry).map_err(|_| invalid("invalid rank body"))?;
                        let target = match sub_tag {
                            3 => &mut gaps,
                            4 => &mut lengths,
                            _ => &mut sources,
                        };
                        *target = target.checked_add(1).ok_or_else(|| {
                            invalid("packed sparse initializer run count overflow")
                        })?;
                        if *target > MAX_PACKED_INITIALIZER_RUNS {
                            return Err(invalid(format!(
                                "packed sparse initializer run count exceeds {MAX_PACKED_INITIALIZER_RUNS} limit",
                            )));
                        }
                    }
                    _ => {
                        skip_field(sub_wt, sub_tag, &mut entry, Default::default())
                            .map_err(|_| invalid("invalid rank body"))?;
                    }
                }
            }
            if gaps == 0 || lengths == 0 || gaps != lengths {
                return Err(invalid(
                    "packed sparse initializer destination gaps and lengths must be nonempty and equal length",
                ));
            }
            if sources != 0 && sources != lengths {
                return Err(invalid(
                    "packed sparse initializer source_offsets length must match lengths",
                ));
            }
            total_runs = total_runs
                .checked_add(lengths)
                .ok_or_else(|| invalid("packed sparse initializer run count overflow"))?;
            if total_runs > MAX_PACKED_INITIALIZER_RUNS {
                return Err(invalid(format!(
                    "rank packed sparse initializer run count ({total_runs}) exceeds {MAX_PACKED_INITIALIZER_RUNS} limit",
                )));
            }
        } else {
            skip_field(wire_type, tag, &mut rank_bytes, Default::default())
                .map_err(|_| invalid("invalid rank body"))?;
        }
    }
    Ok(())
}

/// Decode a `RankBody` after pre-scanning packed initializer run counts without allocating
/// oversized repeated `uint64` vectors.
pub fn decode_rank_body(bytes: &[u8]) -> Result<wire::RankBody> {
    validate_packed_wire_run_counts(bytes)?;
    wire::RankBody::decode(bytes).map_err(|_| invalid("invalid rank body"))
}

fn field_wire_len(tag: u32, payload_len: usize) -> Result<usize> {
    let prefix =
        prost::encoding::key_len(tag) + prost::encoding::encoded_len_varint(payload_len as u64);
    payload_len
        .checked_add(prefix)
        .ok_or_else(|| invalid("initializer wire length overflow"))
}

/// Validate structural invariants of one `PackedSparseInitializer` and return a lazy iterator over
/// its runs. Callers validate payload existence/role and allocation extent separately.
pub fn iter_packed_runs(
    packed: &wire::PackedSparseInitializer,
) -> Result<impl Iterator<Item = Result<PackedRun>> + '_> {
    let source = packed
        .source
        .as_ref()
        .ok_or_else(|| invalid("packed sparse initializer has no source"))?;
    let slice = source
        .slice
        .as_ref()
        .ok_or_else(|| invalid("packed sparse initializer source has no slice"))?;
    let runs = run_geometry(slice.offset, slice.nbytes, &packed.destination_gaps, &packed.lengths, &packed.source_offsets)
        .map_err(invalid)?;
    Ok(runs.map(|run| run.map_err(invalid)))
}

fn run_geometry<'a>(
    base_source_offset: u64,
    slice_nbytes: u64,
    gaps: &'a [u64],
    lengths: &'a [u64],
    sources: &'a [u64],
) -> std::result::Result<impl Iterator<Item = std::result::Result<PackedRun, &'static str>> + 'a, &'static str> {
    base_source_offset.checked_add(slice_nbytes).ok_or("packed sparse initializer source slice overflow")?;
    if gaps.is_empty() || gaps.len() != lengths.len() {
        return Err("packed sparse initializer destination gaps and lengths must be nonempty and equal length");
    }
    if lengths.len() > MAX_PACKED_INITIALIZER_RUNS {
        return Err("packed sparse initializer run count exceeds limit");
    }
    let explicit_sources = !sources.is_empty();
    if explicit_sources && sources.len() != lengths.len() {
        return Err("packed sparse initializer source_offsets length must match lengths");
    }
    if !explicit_sources {
        let mut total = 0u64;
        for &length in lengths {
            if length == 0 {
                return Err("packed sparse initializer run length must be nonzero");
            }
            total = total
                .checked_add(length)
                .ok_or("packed sparse initializer total length overflow")?;
        }
        if total != slice_nbytes {
            return Err("packed sparse initializer contiguous lengths disagree with its source slice");
        }
    }
    let mut prev_dest_end = 0u64;
    let mut next_rel_source = 0u64;
    let count = lengths.len();
    let mut index = 0usize;
    Ok(std::iter::from_fn(move || {
        if index >= count {
            return None;
        }
        let i = index;
        index += 1;
        let gap = gaps[i];
        let nbytes = lengths[i];
        if nbytes == 0 {
            return Some(Err("packed sparse initializer run length must be nonzero"));
        }
        let destination_offset = if i == 0 {
            gap
        } else {
            match prev_dest_end.checked_add(gap) {
                Some(offset) => offset,
                None => {
                    return Some(Err("packed sparse initializer destination offset overflow"));
                }
            }
        };
        let Some(dest_end) = destination_offset.checked_add(nbytes) else {
            return Some(Err("packed sparse initializer destination extent overflow"));
        };
        prev_dest_end = dest_end;
        let relative_source_offset = if explicit_sources {
            let rel = sources[i];
            match rel.checked_add(nbytes) {
                Some(end) if end <= slice_nbytes => rel,
                _ => {
                    return Some(Err("packed sparse initializer source offset exceeds its source slice"));
                }
            }
        } else {
            let rel = next_rel_source;
            next_rel_source = match rel.checked_add(nbytes) {
                Some(end) => end,
                None => {
                    return Some(Err("packed sparse initializer source offset overflow"));
                }
            };
            rel
        };
        let Some(source_offset) = base_source_offset.checked_add(relative_source_offset) else {
            return Some(Err("packed sparse initializer absolute source offset overflow"));
        };
        Some(Ok(PackedRun {
            destination_offset,
            relative_source_offset,
            source_offset,
            nbytes,
        }))
    }))
}

/// Visit every contiguous initializer run across both `body.initializers` and
/// `body.packed_initializers`.
pub fn visit_rank_initializers<'a>(
    body: &'a wire::RankBody,
    visit: impl FnMut(ResolvedInitializer<'a>) -> Result<()>,
) -> Result<()> {
    try_visit_rank_initializers(body, visit)
}

/// Fallible visitor over every contiguous initializer run across both `body.initializers`
/// and `body.packed_initializers`, supporting custom caller error types.
pub fn try_visit_rank_initializers<'a, E>(
    body: &'a wire::RankBody,
    mut visit: impl FnMut(ResolvedInitializer<'a>) -> std::result::Result<(), E>,
) -> std::result::Result<(), E>
where
    E: From<crate::Error>,
{
    for initializer in &body.initializers {
        let source = initializer
            .source
            .as_ref()
            .ok_or_else(|| invalid("initializer has no source"))?;
        let slice = source
            .slice
            .as_ref()
            .ok_or_else(|| invalid("initializer has no slice"))?;
        if slice.nbytes == 0 {
            continue;
        }
        visit(ResolvedInitializer {
            allocation: initializer.allocation.as_str(),
            destination_offset: initializer.destination_offset,
            payload_id: slice.payload_id.as_slice(),
            role: source.role,
            source_offset: slice.offset,
            nbytes: slice.nbytes,
        })?;
    }
    for packed in &body.packed_initializers {
        let source = packed
            .source
            .as_ref()
            .ok_or_else(|| invalid("packed sparse initializer has no source"))?;
        let slice = source
            .slice
            .as_ref()
            .ok_or_else(|| invalid("packed sparse initializer source has no slice"))?;
        for run in iter_packed_runs(packed)? {
            let run = run?;
            visit(ResolvedInitializer {
                allocation: packed.allocation.as_str(),
                destination_offset: run.destination_offset,
                payload_id: slice.payload_id.as_slice(),
                role: source.role,
                source_offset: run.source_offset,
                nbytes: run.nbytes,
            })?;
        }
    }
    Ok(())
}

pub(crate) fn transfer_bytes(packed: &wire::PackedSparseInitializer) -> Result<u64> {
    iter_packed_runs(packed)?.try_fold(0u64, |total, run| {
        total.checked_add(run?.nbytes).ok_or_else(|| invalid("packed sparse initializer byte count overflow"))
    })
}

fn pack_initializer_lists(
    initializers: &mut Vec<wire::Initializer>,
    packed_initializers: &mut Vec<wire::PackedSparseInitializer>,
    minimum_savings: usize,
) -> Result<()> {
    if initializers.len() < PACKED_INITIALIZER_MIN_RUNS {
        return Ok(());
    }
    // Inline framing is an upper bound on achievable savings. Avoid building the
    // per-group index for ranks that cannot justify changing format.
    let mut inline_bytes = 0usize;
    for init in initializers.iter() {
        inline_bytes = inline_bytes.saturating_add(field_wire_len(6, init.encoded_len())?);
        if inline_bytes >= minimum_savings {
            break;
        }
    }
    if inline_bytes < minimum_savings {
        return Ok(());
    }
    // Group indices by (allocation, payload_id, role) while preserving original entries for
    // groups that stay unpacked.
    let mut groups: BTreeMap<(&str, &[u8], i32), Vec<usize>> = BTreeMap::new();
    for (index, init) in initializers.iter().enumerate() {
        let Some(source) = init.source.as_ref() else {
            continue;
        };
        let Some(slice) = source.slice.as_ref() else {
            continue;
        };
        if slice.nbytes == 0 || slice.payload_id.len() != 32 {
            continue;
        }
        groups
            .entry((
                init.allocation.as_str(),
                slice.payload_id.as_slice(),
                source.role,
            ))
            .or_default()
            .push(index);
    }

    let mut consumed = vec![false; initializers.len()];
    let mut newly_packed = Vec::new();
    let mut savings = 0usize;
    let mut total_packed_runs: usize = packed_initializers
        .iter()
        .try_fold(0usize, |acc, packed| acc.checked_add(packed.lengths.len()))
        .ok_or_else(|| invalid("packed sparse initializer run count overflow"))?;
    for ((allocation, payload_id, role), mut indices) in groups {
        if indices.len() < PACKED_INITIALIZER_MIN_RUNS {
            continue;
        }
        if total_packed_runs
            .checked_add(indices.len())
            .is_none_or(|runs| runs > MAX_PACKED_INITIALIZER_RUNS)
        {
            // Keep excess groups inline so packing never turns a valid rank into an over-cap one.
            continue;
        }
        indices.sort_by_key(|&idx| initializers[idx].destination_offset);

        let mut unpacked_wire_len = 0usize;
        let mut destination_gaps = Vec::with_capacity(indices.len());
        let mut lengths = Vec::with_capacity(indices.len());
        let mut abs_sources = Vec::with_capacity(indices.len());
        let mut prev_dest_end = 0u64;
        let mut min_src = u64::MAX;
        let mut max_src_end = 0u64;
        let mut contiguous_sources = true;
        let mut prev_src_end = 0u64;
        let mut valid_group = true;

        for (pos, &idx) in indices.iter().enumerate() {
            let init = &initializers[idx];
            let slice = init
                .source
                .as_ref()
                .and_then(|s| s.slice.as_ref())
                .expect("grouped initializer has source slice");
            unpacked_wire_len = unpacked_wire_len
                .checked_add(field_wire_len(6, init.encoded_len())?)
                .ok_or_else(|| invalid("initializer wire length overflow"))?;
            let gap = if pos == 0 {
                init.destination_offset
            } else {
                match init.destination_offset.checked_sub(prev_dest_end) {
                    Some(g) => g,
                    None => {
                        valid_group = false;
                        break;
                    }
                }
            };
            let Some(dest_end) = init.destination_offset.checked_add(slice.nbytes) else {
                valid_group = false;
                break;
            };
            let Some(src_end) = slice.offset.checked_add(slice.nbytes) else {
                valid_group = false;
                break;
            };
            if pos > 0 && slice.offset != prev_src_end {
                contiguous_sources = false;
            }
            prev_dest_end = dest_end;
            prev_src_end = src_end;
            min_src = min_src.min(slice.offset);
            max_src_end = max_src_end.max(src_end);
            destination_gaps.push(gap);
            lengths.push(slice.nbytes);
            abs_sources.push(slice.offset);
        }
        if !valid_group {
            continue;
        }
        let slice_nbytes = max_src_end - min_src;
        let source_offsets = if contiguous_sources {
            Vec::new()
        } else {
            for offset in &mut abs_sources {
                *offset -= min_src;
            }
            abs_sources
        };
        let candidate = wire::PackedSparseInitializer {
            allocation: allocation.to_string(),
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: payload_id.to_vec(),
                    offset: min_src,
                    nbytes: slice_nbytes,
                }),
                role,
            }),
            destination_gaps,
            lengths,
            source_offsets,
        };
        let packed_wire_len = field_wire_len(20, candidate.encoded_len())?;
        if packed_wire_len < unpacked_wire_len {
            savings = savings.saturating_add(unpacked_wire_len - packed_wire_len);
            total_packed_runs += indices.len();
            for idx in indices {
                consumed[idx] = true;
            }
            newly_packed.push(candidate);
        }
    }

    if newly_packed.is_empty() || savings < minimum_savings {
        return Ok(());
    }
    let mut consumed = consumed.into_iter();
    initializers.retain(|_| !consumed.next().unwrap());
    packed_initializers.extend(newly_packed);
    Ok(())
}

/// Pack multi-run sparse initializers on a `RankBody` in place.
pub(crate) fn pack_sparse_initializers(body: &mut wire::RankBody) -> Result<()> {
    if body.initializers.len() < PACKED_INITIALIZER_MIN_RUNS {
        return Ok(());
    }
    // A large relative saving on a small rank does not warrant excluding v2 readers.
    let before = super::prepared_weights::inline_rank_nbytes(body, body.encoded_len())?;
    if before < (super::schema::MAX_BODY / 2) as u64 {
        return Ok(());
    }
    pack_initializer_lists(&mut body.initializers, &mut body.packed_initializers, MIN_RANK_SAVINGS)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_initializer(
        alloc: &str,
        pid: &[u8],
        dest: u64,
        src: u64,
        nbytes: u64,
    ) -> wire::Initializer {
        wire::Initializer {
            allocation: alloc.to_string(),
            destination_offset: dest,
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: pid.to_vec(),
                    offset: src,
                    nbytes,
                }),
                role: wire::PayloadRole::Weights as i32,
            }),
        }
    }

    #[test]
    fn packs_contiguous_sparse_runs_with_large_wire_reduction_and_lossless_roundtrip() {
        let pid = [0xABu8; 32];
        let mut body = wire::RankBody::default();
        let count = 256u64;
        let block = 65_536u64;
        for i in 0..count {
            body.initializers.push(sample_initializer(
                "weights_main",
                &pid,
                i * (2 * block),
                i * block,
                block,
            ));
        }
        let before_len = body.encoded_len();
        let mut boundary = body.clone();
        pack_initializer_lists(&mut body.initializers, &mut body.packed_initializers, 1).unwrap();
        let after_len = body.encoded_len();
        let savings = before_len - after_len;
        pack_initializer_lists(&mut boundary.initializers, &mut boundary.packed_initializers, savings + 1).unwrap();
        assert!(boundary.packed_initializers.is_empty());
        pack_initializer_lists(&mut boundary.initializers, &mut boundary.packed_initializers, savings).unwrap();
        assert_eq!(boundary, body);
        assert!(body.initializers.is_empty());
        assert_eq!(body.packed_initializers.len(), 1);
        assert!(body.packed_initializers[0].source_offsets.is_empty());
        assert!(
            after_len * 8 < before_len,
            "expected >8x compression: before={before_len}, after={after_len}"
        );

        let mut decoded = Vec::new();
        visit_rank_initializers(&body, |init| {
            decoded.push((init.destination_offset, init.source_offset, init.nbytes));
            Ok(())
        })
        .unwrap();
        assert_eq!(decoded.len(), count as usize);
        for (i, &(dest, src, nbytes)) in decoded.iter().enumerate() {
            assert_eq!(dest, (i as u64) * 2 * block);
            assert_eq!(src, (i as u64) * block);
            assert_eq!(nbytes, block);
        }
    }

    #[test]
    fn packs_noncontiguous_sparse_runs_and_preserves_small_groups_inline() {
        let pid = [0xCDu8; 32];
        let mut body = wire::RankBody::default();
        // Small 2-run group stays inline in body.initializers.
        body.initializers
            .push(sample_initializer("small", &pid, 0, 0, 16));
        body.initializers
            .push(sample_initializer("small", &pid, 64, 16, 16));
        // 5-run non-contiguous source group packs with explicit source_offsets.
        for i in 0..5u64 {
            body.initializers.push(sample_initializer(
                "sparse_reused",
                &pid,
                i * 128,
                1000 + (4 - i) * 64,
                32,
            ));
        }
        pack_initializer_lists(&mut body.initializers, &mut body.packed_initializers, 1).unwrap();
        assert_eq!(body.initializers.len(), 2);
        assert_eq!(body.packed_initializers.len(), 1);
        let packed = &body.packed_initializers[0];
        assert_eq!(packed.allocation, "sparse_reused");
        assert_eq!(packed.source_offsets.len(), 5);

        let mut decoded = Vec::new();
        visit_rank_initializers(&body, |init| {
            if init.allocation == "sparse_reused" {
                decoded.push((init.destination_offset, init.source_offset, init.nbytes));
            }
            Ok(())
        })
        .unwrap();
        assert_eq!(
            decoded,
            vec![
                (0, 1256, 32),
                (128, 1192, 32),
                (256, 1128, 32),
                (384, 1064, 32),
                (512, 1000, 32),
            ]
        );
    }

    #[test]
    fn rejects_malformed_packed_sparse_initializers() {
        let base_source = wire::PayloadUse {
            slice: Some(wire::PayloadSlice {
                payload_id: vec![1u8; 32],
                offset: 0,
                nbytes: 64,
            }),
            role: wire::PayloadRole::Weights as i32,
        };
        let empty = wire::PackedSparseInitializer {
            allocation: "w".into(),
            source: Some(base_source.clone()),
            destination_gaps: vec![],
            lengths: vec![],
            source_offsets: vec![],
        };
        assert!(iter_packed_runs(&empty).is_err());

        let mismatched_lengths = wire::PackedSparseInitializer {
            allocation: "w".into(),
            source: Some(base_source.clone()),
            destination_gaps: vec![0, 64],
            lengths: vec![32],
            source_offsets: vec![],
        };
        assert!(iter_packed_runs(&mismatched_lengths).is_err());

        let bad_sum = wire::PackedSparseInitializer {
            allocation: "w".into(),
            source: Some(base_source.clone()),
            destination_gaps: vec![0, 64],
            lengths: vec![16, 16],
            source_offsets: vec![],
        };
        assert!(iter_packed_runs(&bad_sum).is_err());

        let bad_src_oob = wire::PackedSparseInitializer {
            allocation: "w".into(),
            source: Some(base_source),
            destination_gaps: vec![0, 64],
            lengths: vec![32, 32],
            source_offsets: vec![0, 48],
        };
        let runs: Result<Vec<_>> = iter_packed_runs(&bad_src_oob).unwrap().collect();
        assert!(runs.is_err());

        // Exceeding MAX_PACKED_INITIALIZER_RUNS must be rejected before iteration allocates.
        let too_many = wire::PackedSparseInitializer {
            allocation: "a".into(),
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: vec![0x11; 32],
                    offset: 0,
                    nbytes: (MAX_PACKED_INITIALIZER_RUNS + 1) as u64,
                }),
                role: wire::PayloadRole::InitialState as i32,
            }),
            destination_gaps: vec![1; MAX_PACKED_INITIALIZER_RUNS + 1],
            lengths: vec![1; MAX_PACKED_INITIALIZER_RUNS + 1],
            source_offsets: vec![],
        };
        assert!(iter_packed_runs(&too_many).is_err());
    }

    #[test]
    fn wire_prescan_rejects_oversized_packed_varints_before_decode_allocation() {
        let mut entry = Vec::new();
        let count = MAX_PACKED_INITIALIZER_RUNS + 1;
        prost::encoding::encode_key(3, prost::encoding::WireType::LengthDelimited, &mut entry);
        prost::encoding::encode_varint(count as u64, &mut entry);
        entry.resize(entry.len() + count, 1u8);

        let mut rank_bytes = Vec::new();
        prost::encoding::encode_key(
            20,
            prost::encoding::WireType::LengthDelimited,
            &mut rank_bytes,
        );
        prost::encoding::encode_varint(entry.len() as u64, &mut rank_bytes);
        rank_bytes.extend_from_slice(&entry);

        let err = decode_rank_body(&rank_bytes).unwrap_err();
        assert!(err.to_string().contains("exceeds"), "{err}");

        let half = (MAX_PACKED_INITIALIZER_RUNS / 2) + 1;
        let mut half_entry = Vec::new();
        for tag in [3u32, 4u32] {
            prost::encoding::encode_key(
                tag,
                prost::encoding::WireType::LengthDelimited,
                &mut half_entry,
            );
            prost::encoding::encode_varint(half as u64, &mut half_entry);
            half_entry.resize(half_entry.len() + half, 1u8);
        }

        let mut combined = Vec::new();
        for _ in 0..2 {
            prost::encoding::encode_key(
                20,
                prost::encoding::WireType::LengthDelimited,
                &mut combined,
            );
            prost::encoding::encode_varint(half_entry.len() as u64, &mut combined);
            combined.extend_from_slice(&half_entry);
        }
        let err = decode_rank_body(&combined).unwrap_err();
        assert!(err.to_string().contains("exceeds"), "{err}");

        // An empty field-20 entry must be rejected during wire pre-scan before prost allocates.
        let mut empty_entry = Vec::new();
        prost::encoding::encode_key(
            20,
            prost::encoding::WireType::LengthDelimited,
            &mut empty_entry,
        );
        prost::encoding::encode_varint(0, &mut empty_entry);
        let err = decode_rank_body(&empty_entry).unwrap_err();
        assert!(err.to_string().contains("nonempty"), "{err}");

        // Source slice offset + nbytes overflow must be rejected upfront by iter_packed_runs.
        let overflow_slice = wire::PackedSparseInitializer {
            allocation: "a".into(),
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: vec![0x33; 32],
                    offset: u64::MAX - 8,
                    nbytes: 16,
                }),
                role: wire::PayloadRole::InitialState as i32,
            }),
            destination_gaps: vec![0],
            lengths: vec![16],
            source_offsets: vec![],
        };
        assert!(iter_packed_runs(&overflow_slice).is_err());
    }

    #[test]
    fn packer_respects_per_rank_run_budget_and_leaves_excess_inline() {
        let pid = vec![0x22; 32];
        let mut packed = vec![wire::PackedSparseInitializer {
            allocation: "already".into(),
            source: Some(wire::PayloadUse {
                slice: Some(wire::PayloadSlice {
                    payload_id: pid.clone(),
                    offset: 0,
                    nbytes: (MAX_PACKED_INITIALIZER_RUNS - 2) as u64,
                }),
                role: wire::PayloadRole::InitialState as i32,
            }),
            destination_gaps: vec![1; MAX_PACKED_INITIALIZER_RUNS - 2],
            lengths: vec![1; MAX_PACKED_INITIALIZER_RUNS - 2],
            source_offsets: vec![],
        }];
        let mut inits: Vec<wire::Initializer> = (0..4u64)
            .map(|i| sample_initializer("extra", &pid, i * 64, i * 16, 16))
            .collect();
        pack_initializer_lists(&mut inits, &mut packed, 1).unwrap();
        assert_eq!(inits.len(), 4);
        assert_eq!(packed.len(), 1);
    }

    #[test]
    fn wire_prescan_and_iterator_guard_boundaries_reject_every_malformed_case() {
        use prost::encoding::{WireType, encode_key, encode_varint};

        // 1. Exact MAX_PACKED_INITIALIZER_RUNS packed varints must be accepted (catches >= vs >).
        let exact_limit_vals = vec![1u8; MAX_PACKED_INITIALIZER_RUNS];
        let mut exact_entry = Vec::new();
        for tag in [3u32, 4u32] {
            encode_key(tag, WireType::LengthDelimited, &mut exact_entry);
            encode_varint(exact_limit_vals.len() as u64, &mut exact_entry);
            exact_entry.extend_from_slice(&exact_limit_vals);
        }
        let mut exact_rank = Vec::new();
        encode_key(20, WireType::LengthDelimited, &mut exact_rank);
        encode_varint(exact_entry.len() as u64, &mut exact_rank);
        exact_rank.extend_from_slice(&exact_entry);
        assert!(validate_packed_wire_run_counts(&exact_rank).is_ok());

        // 2. Truncated outer field-20 length must fail cleanly without panicking.
        let mut trunc_entry = Vec::new();
        encode_key(20, WireType::LengthDelimited, &mut trunc_entry);
        encode_varint(100, &mut trunc_entry);
        trunc_entry.extend_from_slice(&[0u8; 4]);
        assert!(validate_packed_wire_run_counts(&trunc_entry).is_err());

        // 3. Truncated inner packed sub-field length must fail cleanly without panicking.
        let mut bad_sub = Vec::new();
        encode_key(3, WireType::LengthDelimited, &mut bad_sub);
        encode_varint(50, &mut bad_sub);
        bad_sub.extend_from_slice(&[1u8; 2]);
        let mut trunc_sub_rank = Vec::new();
        encode_key(20, WireType::LengthDelimited, &mut trunc_sub_rank);
        encode_varint(bad_sub.len() as u64, &mut trunc_sub_rank);
        trunc_sub_rank.extend_from_slice(&bad_sub);
        assert!(validate_packed_wire_run_counts(&trunc_sub_rank).is_err());

        // 4. Unpacked repeated varint entries exceeding MAX_PACKED_INITIALIZER_RUNS must be rejected.
        let mut unpacked_entry = Vec::with_capacity((MAX_PACKED_INITIALIZER_RUNS + 1) * 2);
        for _ in 0..=MAX_PACKED_INITIALIZER_RUNS {
            encode_key(3, WireType::Varint, &mut unpacked_entry);
            encode_varint(1, &mut unpacked_entry);
        }
        let mut unpacked_rank = Vec::new();
        encode_key(20, WireType::LengthDelimited, &mut unpacked_rank);
        encode_varint(unpacked_entry.len() as u64, &mut unpacked_rank);
        unpacked_rank.extend_from_slice(&unpacked_entry);
        let err = validate_packed_wire_run_counts(&unpacked_rank).unwrap_err();
        assert!(err.to_string().contains("exceeds"), "{err}");

        // 5. Missing gaps (gaps == 0, lengths > 0), mismatched gaps != lengths, and mismatched sources != lengths.
        let wrap_entry = |entry: &[u8]| {
            let mut rank = Vec::new();
            encode_key(20, WireType::LengthDelimited, &mut rank);
            encode_varint(entry.len() as u64, &mut rank);
            rank.extend_from_slice(entry);
            rank
        };
        let mut lengths_only = Vec::new();
        encode_key(4, WireType::Varint, &mut lengths_only);
        encode_varint(4, &mut lengths_only);
        assert!(validate_packed_wire_run_counts(&wrap_entry(&lengths_only)).is_err());

        let mut gaps_ne_lengths = Vec::new();
        encode_key(3, WireType::Varint, &mut gaps_ne_lengths);
        encode_varint(0, &mut gaps_ne_lengths);
        encode_key(3, WireType::Varint, &mut gaps_ne_lengths);
        encode_varint(4, &mut gaps_ne_lengths);
        encode_key(4, WireType::Varint, &mut gaps_ne_lengths);
        encode_varint(4, &mut gaps_ne_lengths);
        assert!(validate_packed_wire_run_counts(&wrap_entry(&gaps_ne_lengths)).is_err());

        let mut sources_ne_lengths = Vec::new();
        encode_key(3, WireType::Varint, &mut sources_ne_lengths);
        encode_varint(0, &mut sources_ne_lengths);
        encode_key(3, WireType::Varint, &mut sources_ne_lengths);
        encode_varint(4, &mut sources_ne_lengths);
        encode_key(4, WireType::Varint, &mut sources_ne_lengths);
        encode_varint(4, &mut sources_ne_lengths);
        encode_key(4, WireType::Varint, &mut sources_ne_lengths);
        encode_varint(4, &mut sources_ne_lengths);
        encode_key(5, WireType::Varint, &mut sources_ne_lengths);
        encode_varint(0, &mut sources_ne_lengths);
        assert!(validate_packed_wire_run_counts(&wrap_entry(&sources_ne_lengths)).is_err());

        // 6. iter_packed_runs guard boundaries: explicit source len mismatch, zero lengths (both modes),
        // destination gap overflow, destination extent overflow, and absolute source offset overflow.
        let make_packed =
            |offset: u64, nbytes: u64, gaps: Vec<u64>, lengths: Vec<u64>, sources: Vec<u64>| {
                wire::PackedSparseInitializer {
                    allocation: "a".into(),
                    source: Some(wire::PayloadUse {
                        slice: Some(wire::PayloadSlice {
                            payload_id: vec![0x44; 32],
                            offset,
                            nbytes,
                        }),
                        role: wire::PayloadRole::InitialState as i32,
                    }),
                    destination_gaps: gaps,
                    lengths,
                    source_offsets: sources,
                }
            };
        let collect_runs = |p: &wire::PackedSparseInitializer| -> Result<Vec<PackedRun>> {
            iter_packed_runs(p)?.collect()
        };

        assert!(collect_runs(&make_packed(0, 16, vec![0, 4], vec![8, 8], vec![0])).is_err());
        assert!(iter_packed_runs(&make_packed(0, 8, vec![0, 4], vec![8, 0], vec![])).is_err());
        assert!(collect_runs(&make_packed(0, 8, vec![0, 4], vec![8, 0], vec![])).is_err());
        assert!(collect_runs(&make_packed(0, 8, vec![0, 4], vec![8, 0], vec![0, 0])).is_err());
        assert!(
            collect_runs(&make_packed(
                0,
                16,
                vec![u64::MAX - 10, 20],
                vec![8, 8],
                vec![]
            ))
            .is_err()
        );
        assert!(collect_runs(&make_packed(0, 16, vec![u64::MAX - 4], vec![16], vec![])).is_err());
        assert!(
            collect_runs(&make_packed(
                u64::MAX - 16,
                16,
                vec![0, 4],
                vec![8, 8],
                vec![0, 8]
            ))
            .is_ok()
        );
        // Explicit relative_source_offset + base_source_offset overflow when base_source_offset + slice_nbytes fits
        // cannot happen unless slice_nbytes itself overflows; verify exact boundary when base + rel == u64::MAX - 7
        // and verify slice.offset + slice.nbytes overflow is already caught.
        assert!(
            collect_runs(&make_packed(
                u64::MAX - 8,
                16,
                vec![0, 4],
                vec![8, 8],
                vec![0, 8]
            ))
            .is_err()
        );
    }
}

#[cfg(kani)]
mod kani_proofs {
    use super::{run_geometry, PackedRun};

    fn two_runs(base: u64, size: u64, gaps: [u64; 2], lengths: [u64; 2], sources: &[u64]) -> Result<[PackedRun; 2], &'static str> {
        let mut iter = run_geometry(base, size, &gaps, &lengths, sources)?;
        let first = iter.next().unwrap()?;
        let second = iter.next().unwrap()?;
        assert!(iter.next().is_none());
        Ok([first, second])
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn iter_packed_runs_contiguous_matches_u128_oracle() {
        let base_off: u64 = kani::any();
        let slice_len: u64 = kani::any();
        let g0: u64 = kani::any();
        let g1: u64 = kani::any();
        let l0: u64 = kani::any();
        let l1: u64 = kani::any();

        let slice_ok = (base_off as u128) + (slice_len as u128) <= u64::MAX as u128;
        let sum_l = (l0 as u128) + (l1 as u128);
        let d0_end = (g0 as u128) + (l0 as u128);
        let d1_start = d0_end + (g1 as u128);
        let d1_end = d1_start + (l1 as u128);
        let expected_ok = slice_ok
            && l0 > 0
            && l1 > 0
            && sum_l == slice_len as u128
            && d1_end <= u64::MAX as u128;

        match two_runs(base_off, slice_len, [g0, g1], [l0, l1], &[]) {
            Ok(runs) => {
                assert!(expected_ok);
                assert_eq!(runs[0].relative_source_offset, 0);
                assert_eq!(runs[1].relative_source_offset, l0);
                assert_eq!(runs[0].destination_offset as u128, g0 as u128);
                assert_eq!(runs[0].nbytes as u128, l0 as u128);
                assert_eq!(runs[0].source_offset as u128, base_off as u128);
                assert_eq!(runs[1].destination_offset as u128, d1_start);
                assert_eq!(runs[1].nbytes as u128, l1 as u128);
                assert_eq!(
                    runs[1].source_offset as u128,
                    (base_off as u128) + (l0 as u128)
                );
            }
            Err(_) => {
                assert!(!expected_ok);
            }
        }
    }

    #[kani::proof]
    #[kani::unwind(5)]
    fn iter_packed_runs_explicit_sources_matches_u128_oracle() {
        let base_off: u64 = kani::any();
        let slice_len: u64 = kani::any();
        let g0: u64 = kani::any();
        let g1: u64 = kani::any();
        let l0: u64 = kani::any();
        let l1: u64 = kani::any();
        let s0: u64 = kani::any();
        let s1: u64 = kani::any();

        let slice_ok = (base_off as u128) + (slice_len as u128) <= u64::MAX as u128;
        let d0_end = (g0 as u128) + (l0 as u128);
        let d1_start = d0_end + (g1 as u128);
        let d1_end = d1_start + (l1 as u128);
        let expected_ok = slice_ok
            && l0 > 0
            && l1 > 0
            && d1_end <= u64::MAX as u128
            && (s0 as u128) + (l0 as u128) <= slice_len as u128
            && (s1 as u128) + (l1 as u128) <= slice_len as u128;

        match two_runs(base_off, slice_len, [g0, g1], [l0, l1], &[s0, s1]) {
            Ok(runs) => {
                assert!(expected_ok);
                assert_eq!(runs[0].relative_source_offset, s0);
                assert_eq!(runs[1].relative_source_offset, s1);
                assert_eq!(runs[0].destination_offset as u128, g0 as u128);
                assert_eq!(runs[0].nbytes as u128, l0 as u128);
                assert_eq!(
                    runs[0].source_offset as u128,
                    (base_off as u128) + (s0 as u128)
                );
                assert_eq!(runs[1].destination_offset as u128, d1_start);
                assert_eq!(runs[1].nbytes as u128, l1 as u128);
                assert_eq!(
                    runs[1].source_offset as u128,
                    (base_off as u128) + (s1 as u128)
                );
            }
            Err(_) => {
                assert!(!expected_ok);
            }
        }
    }
}
