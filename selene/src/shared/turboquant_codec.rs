// SPDX-License-Identifier: Apache-2.0

//! Experimental single-plane transport, separate from lossless checkpoint records.
//! A TQKV1 packet contains the plan header, the plane in storage order with full
//! value blocks replaced by a signed binary16 scale and packed codes, then a
//! little-endian CRC-32/IEEE of all preceding bytes. The scale sign selects the
//! codebook. No checksum of a lossy reconstruction stands in for an original CRC.

#![cfg(feature = "codec")]

use super::codec::{self, Checksum, Encoding, Field, crc32_par};
use std::io::{Error, ErrorKind, Result};

const MAGIC: [u8; 5] = *b"TQKV1";
const HEADER: usize = 21;
const CRC: usize = 4;
const MAX_BLOCK: usize = 128;
// Largest BF16 magnitude no larger than the maximum finite binary16 value.
const BF16_LIMIT: f32 = 65280.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Profile {
    Q3 = 3,
    Q4 = 4,
}

impl Profile {
    pub fn revision(self) -> &'static str {
        match self {
            Self::Q3 => "TQKV1/v1/wht-q3",
            Self::Q4 => "TQKV1/v1/wht-q4",
        }
    }

    // Positive reconstruction levels. Negative levels use the same magnitude
    // indices. The nonuniform centroids solve the Gaussian Lloyd-Max equations.
    fn levels(self, nonuniform: bool) -> &'static [f32] {
        match (self, nonuniform) {
            (Self::Q3, false) => &[1., 3., 5., 7.],
            (Self::Q4, false) => &[1., 3., 5., 7., 9., 11., 13., 15.],
            (Self::Q3, true) => &[0.24509, 0.756005, 1.343909, 2.151946],
            (Self::Q4, true) => &[
                0.128395, 0.388048, 0.656759, 0.94234, 1.256232, 1.618047, 2.069017, 2.73259,
            ],
        }
    }
}

/// Control fields and multi-field units retain the CPU plan for ZKV1 or
/// literal storage. Only the quantized arm emits TQKV1.
pub enum Transport<'a> {
    Lossless(&'a codec::Plan),
    Quantized(Plan),
}

pub struct Plan {
    field: Field,
    original: usize,
    profile: Profile,
    block: usize,
    row_bytes: usize,
    blocks_per_row: usize,
    wire_row: usize,
    header: [u8; HEADER],
}

fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, message)
}

/// Select transport for a validated, padded page plane, not a continuation row.
/// Opting in declares that BF16 values are KV and that the first 512 bytes of
/// each eligible packed row are E4M3FN. Lossless layout IDs alone do not prove
/// the dtype. Keep other dtypes and continuation rows on the CPU codec.
pub fn for_page(layout: &codec::Plan, profile: Profile, block: usize) -> Result<Transport<'_>> {
    if !matches!(block, 32 | 64 | 128) {
        return Err(invalid("unsupported TQKV1 block size"));
    }
    let &[field] = layout.fields() else {
        return Ok(Transport::Lossless(layout));
    };
    let (kind, row_bytes, values, width) = match field.encoding {
        Encoding::Bfloat16 => (2, field.length, field.length / 2, 2),
        Encoding::Fp8Page512 | Encoding::Latent528 | Encoding::Latent576 => {
            let spec = field.encoding.page_spec().unwrap();
            (spec.kind as u8, spec.stride, spec.cols, 1)
        }
        _ => return Ok(Transport::Lossless(layout)),
    };
    let original = layout.original_bytes();
    // The CPU plan bounds all three extents to 256 MiB and validates whole pages.
    let mut header = [0; HEADER];
    header[..5].copy_from_slice(&MAGIC);
    header[5..9].copy_from_slice(&[1, profile as u8, block as u8, kind]);
    header[9..13].copy_from_slice(&(field.offset as u32).to_le_bytes());
    header[13..17].copy_from_slice(&(field.length as u32).to_le_bytes());
    header[17..].copy_from_slice(&(original as u32).to_le_bytes());
    let blocks_per_row = values / block;
    let saved = block * width - (2 + block * profile as usize / 8);
    Ok(Transport::Quantized(Plan {
        field,
        original,
        profile,
        block,
        row_bytes,
        blocks_per_row,
        wire_row: row_bytes - blocks_per_row * saved,
        header,
    }))
}

impl Plan {
    pub fn packet_bytes(&self) -> usize {
        HEADER + self.original - self.field.length + self.wire_row * self.rows() + CRC
    }

    fn rows(&self) -> usize {
        self.field.length / self.row_bytes
    }

    fn raw_block(&self) -> usize {
        if self.field.encoding == Encoding::Bfloat16 {
            2 * self.block
        } else {
            self.block
        }
    }

    fn wire_block(&self) -> usize {
        2 + self.block * self.profile as usize / 8
    }

    fn blocks<'a>(&self, row: &'a [u8]) -> std::slice::ChunksExact<'a, u8> {
        row[..self.blocks_per_row * self.wire_block()].chunks_exact(self.wire_block())
    }

    /// The buffers must match the declared plane and packet sizes exactly.
    /// In transformed blocks, NaNs become zero and BF16 magnitudes (including
    /// infinities) saturate at 65280. Tails, sidebands and padding are literal.
    pub fn encode(&self, src: &[u8], packet: &mut [u8]) -> Result<()> {
        if src.len() != self.original || packet.len() != self.packet_bytes() {
            return Err(invalid("TQKV1 encode size mismatch"));
        }
        let (body, crc) = packet.split_at_mut(packet.len() - CRC);
        body[..HEADER].copy_from_slice(&self.header);
        let start = self.field.offset;
        let end = start + self.field.length;
        body[HEADER..HEADER + start].copy_from_slice(&src[..start]);
        let (rows, padding) = body[HEADER + start..].split_at_mut(self.wire_row * self.rows());
        padding.copy_from_slice(&src[end..]);
        for (r, (raw, wire)) in src[start..end]
            .chunks_exact(self.row_bytes)
            .zip(rows.chunks_exact_mut(self.wire_row))
            .enumerate()
        {
            let (values, tail) = raw.split_at(self.blocks_per_row * self.raw_block());
            let (blocks, suffix) = wire.split_at_mut(self.blocks_per_row * self.wire_block());
            suffix.copy_from_slice(tail);
            for (b, (input, output)) in values
                .chunks_exact(self.raw_block())
                .zip(blocks.chunks_exact_mut(self.wire_block()))
                .enumerate()
            {
                let mut buffer = [0.; MAX_BLOCK];
                let x = &mut buffer[..self.block];
                if self.field.encoding == Encoding::Bfloat16 {
                    for (v, pair) in x.iter_mut().zip(input.as_chunks::<2>().0) {
                        let f = bf16(pair);
                        *v = if f.is_nan() {
                            0.
                        } else {
                            f.clamp(-BF16_LIMIT, BF16_LIMIT)
                        };
                    }
                } else {
                    for (v, &byte) in x.iter_mut().zip(input) {
                        *v = e4m3(byte);
                    }
                }
                flip(x, r * self.blocks_per_row + b);
                hadamard(x);
                quantize(x, self.profile, output);
            }
        }
        let stored_crc = crc32_par(body, None);
        crc.copy_from_slice(&stored_crc.to_le_bytes());
        Ok(())
    }

    /// Reject corruption, incompatible geometry and nonfinite scales before
    /// modifying the destination. No packet field determines an allocation.
    pub fn decode_checked(&self, packet: &[u8], dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.original || packet.len() != self.packet_bytes() {
            return Err(invalid("TQKV1 decode size mismatch"));
        }
        let (body, crc) = packet.split_at(packet.len() - CRC);
        if crc32_par(body, None).to_le_bytes() != crc {
            return Err(Error::new(ErrorKind::InvalidData, Checksum::Stored));
        }
        if body[..HEADER] != self.header {
            return Err(invalid("TQKV1 header disagrees with plane plan"));
        }
        let start = self.field.offset;
        let end = start + self.field.length;
        let (rows, padding) = body[HEADER + start..].split_at(self.wire_row * self.rows());
        if rows
            .chunks_exact(self.wire_row)
            .flat_map(|row| self.blocks(row))
            .any(|b| b[1] & 0x7c == 0x7c)
        {
            return Err(invalid("nonfinite TQKV1 block scale"));
        }
        dst[..start].copy_from_slice(&body[HEADER..HEADER + start]);
        dst[end..].copy_from_slice(padding);
        for (r, (raw, wire)) in dst[start..end]
            .chunks_exact_mut(self.row_bytes)
            .zip(rows.chunks_exact(self.wire_row))
            .enumerate()
        {
            let (values, tail) = raw.split_at_mut(self.blocks_per_row * self.raw_block());
            tail.copy_from_slice(&wire[self.blocks_per_row * self.wire_block()..]);
            for (b, (output, input)) in values
                .chunks_exact_mut(self.raw_block())
                .zip(self.blocks(wire))
                .enumerate()
            {
                let mut buffer = [0.; MAX_BLOCK];
                let x = &mut buffer[..self.block];
                dequantize(input, self.profile, x);
                hadamard(x);
                flip(x, r * self.blocks_per_row + b);
                // Canonicalize signed zeros introduced by the inverse sign flips.
                let restored = x.iter().map(|v| v + 0.);
                if self.field.encoding == Encoding::Bfloat16 {
                    for (v, pair) in restored.zip(output.as_chunks_mut::<2>().0) {
                        *pair = to_bf16(v).to_le_bytes();
                    }
                } else {
                    for (v, byte) in restored.zip(output) {
                        *byte = to_e4m3(v);
                    }
                }
            }
        }
        Ok(())
    }
}

fn to_bf16(value: f32) -> u16 {
    let bits = value.clamp(-BF16_LIMIT, BF16_LIMIT).to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16(pair: &[u8; 2]) -> f32 {
    f32::from_bits((u16::from_le_bytes(*pair) as u32) << 16)
}

// Magnitudes for binary16 (10 fraction bits, bias 15) and E4M3FN (3, 7).
// The caller handles signs and nonfinite codes. Subnormals have a fixed step.
fn expand<const M: u32, const BIAS: u32>(bits: u16) -> f32 {
    let bits = bits as u32;
    if bits < 1 << M {
        bits as f32 * f32::from_bits((128 - BIAS - M) << 23)
    } else {
        f32::from_bits((bits << (23 - M)) + ((127 - BIAS) << 23))
    }
}

fn narrow<const M: u32, const BIAS: u32>(value: f32) -> u16 {
    if value < f32::from_bits((128 - BIAS) << 23) {
        return (value * f32::from_bits((126 + BIAS + M) << 23)).round_ties_even() as u16;
    }
    let shift = 23 - M;
    let bits = value.to_bits() - ((127 - BIAS) << 23);
    ((bits + (1 << (shift - 1)) - 1 + ((bits >> shift) & 1)) >> shift) as u16
}

fn e4m3(byte: u8) -> f32 {
    let mag = byte & 127;
    if mag == 127 {
        return 0.;
    }
    let value = expand::<3, 7>(mag as u16);
    if byte < 128 { value } else { -value }
}

fn to_e4m3(value: f32) -> u8 {
    ((value.to_bits() >> 24) as u8 & 128) | narrow::<3, 7>(value.abs().min(448.)) as u8
}

// SplitMix64 supplies one sign bit per coordinate, with two disjoint counter
// positions per block so the transform is independent of traversal order.
fn flip(x: &mut [f32], block: usize) {
    for (word, group) in x.chunks_mut(64).enumerate() {
        let mut z = (2 * block + word + 1) as u64;
        z = z.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        for v in group {
            *v = f32::from_bits(v.to_bits() ^ ((z as u32 & 1) << 31));
            z >>= 1;
        }
    }
}

// H H = n I. Both normalizations are folded into the quantizer scales.
fn hadamard(x: &mut [f32]) {
    let mut half = 1;
    while half < x.len() {
        for group in x.chunks_exact_mut(2 * half) {
            let (lo, hi) = group.split_at_mut(half);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        half *= 2;
    }
}

fn quantize(x: &[f32], profile: Profile, out: &mut [u8]) {
    let n = x.len() as f32;
    let mut peak = 0f32;
    let mut energy = 0.;
    for &v in x {
        peak = peak.max(v.abs());
        energy += v * v;
    }
    if energy == 0. {
        out.fill(0);
        return;
    }
    // Fit one least-squares scale per codebook. Compare squared errors with
    // the common input energy removed, using the rounded scale on the wire.
    let root = n.sqrt();
    let mut best = f32::INFINITY;
    let mut codes = [0u8; MAX_BLOCK];
    for nonuniform in [false, true] {
        let levels = profile.levels(nonuniform);
        let initial = if nonuniform {
            (energy / n).sqrt()
        } else {
            peak / levels[levels.len() - 1]
        };
        let mut dot = 0.;
        let mut norm = 0.;
        for (&v, code) in x.iter().zip(&mut codes) {
            let a = v.abs();
            let mut i = 0;
            while i + 1 < levels.len() && 2. * a > initial * (levels[i] + levels[i + 1]) {
                i += 1;
            }
            dot += a * levels[i];
            norm += levels[i] * levels[i];
            *code = (i + usize::from(v.is_sign_negative()) * levels.len()) as u8;
        }
        let scale = narrow::<10, 15>((dot / (norm * root)).min(65504.));
        let s = expand::<10, 15>(scale) * root;
        let error = s * (s * norm - 2. * dot);
        if error < best {
            best = error;
            let signed = scale | (u16::from(nonuniform) << 15);
            out[..2].copy_from_slice(&signed.to_le_bytes());
            let bits = profile as usize;
            for (group, bytes) in codes
                .as_chunks::<8>()
                .0
                .iter()
                .zip(out[2..].chunks_exact_mut(bits))
            {
                let mut packed = 0u32;
                for (i, &code) in group.iter().enumerate() {
                    packed |= (code as u32) << (i * bits);
                }
                bytes.copy_from_slice(&packed.to_le_bytes()[..bits]);
            }
        }
    }
}

fn dequantize(input: &[u8], profile: Profile, x: &mut [f32]) {
    let signed = u16::from_le_bytes([input[0], input[1]]);
    let levels = profile.levels(signed & 0x8000 != 0);
    let scale = expand::<10, 15>(signed & 0x7fff) / (x.len() as f32).sqrt();
    let bits = profile as usize;
    for (bytes, group) in input[2..].chunks_exact(bits).zip(x.as_chunks_mut::<8>().0) {
        let mut word = [0; 4];
        word[..bits].copy_from_slice(bytes);
        let mut packed = u32::from_le_bytes(word) as usize;
        for v in group {
            let magnitude = levels[packed & (levels.len() - 1)] * scale;
            *v = if packed & levels.len() == 0 {
                magnitude
            } else {
                -magnitude
            };
            packed >>= bits;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::packed::crc32;
    use crate::shared::wire::packed_unit::Representation;
    use std::time::Instant;

    const PROFILES: [Profile; 2] = [Profile::Q3, Profile::Q4];
    const BLOCKS: [usize; 3] = [32, 64, 128];

    fn layout(encoding: Encoding, length: usize, prefix: usize, suffix: usize) -> codec::Plan {
        let field = Field {
            offset: prefix,
            length,
            encoding,
        };
        codec::Plan::new(prefix + length + suffix, &[field]).unwrap()
    }

    fn plan(layout: &codec::Plan, profile: Profile, block: usize) -> Plan {
        let Transport::Quantized(plan) = for_page(layout, profile, block).unwrap() else {
            panic!("expected a quantized KV plane");
        };
        plan
    }

    fn packet(plan: &Plan, src: &[u8]) -> Vec<u8> {
        let mut bytes = vec![0xa5; plan.packet_bytes()];
        plan.encode(src, &mut bytes).unwrap();
        bytes
    }

    #[test]
    fn finite_formats_round_to_nearest_even_and_saturate() {
        for bits in 0..=255u8 {
            let v = e4m3(bits);
            if bits & 127 == 127 {
                assert_eq!(v, 0.);
            } else {
                assert_eq!(to_e4m3(v), bits);
            }
        }
        assert_eq!(e4m3(1), 1. / 512.);
        assert_eq!(e4m3(0x38), 1.);
        assert_eq!(e4m3(0xfe), -448.);
        assert_eq!(to_e4m3(-500.), 0xfe);
        assert_eq!(to_e4m3(1.0625), 0x38);
        assert_eq!(to_e4m3(1.1875), 0x3a);
        assert_eq!(expand::<10, 15>(1), 2f32.powi(-24));
        assert_eq!(expand::<10, 15>(0x3c00), 1.);
        assert_eq!(expand::<10, 15>(0x7bff), 65504.);
        for bits in 0..0x7bff {
            let a = expand::<10, 15>(bits);
            let b = expand::<10, 15>(bits + 1);
            assert_eq!(narrow::<10, 15>(a), bits);
            assert_eq!(narrow::<10, 15>((a + b) / 2.), bits + (bits & 1));
        }
    }

    #[test]
    fn signed_transform_matches_parity_matrix_and_inverts() {
        for n in BLOCKS {
            let original: Vec<_> = (0..n).map(|i| i as f32 - 17.).collect();
            let mut x = original.clone();
            let mut other = original.clone();
            flip(&mut x, 17);
            flip(&mut other, 18);
            assert_ne!(x, other);
            let signed = x.clone();
            hadamard(&mut x);
            for (i, &v) in x.iter().enumerate() {
                let expected: f32 = signed
                    .iter()
                    .enumerate()
                    .map(|(j, &y)| if (i & j).count_ones() % 2 == 0 { y } else { -y })
                    .sum();
                assert_eq!(v, expected);
            }
            hadamard(&mut x);
            flip(&mut x, 17);
            for (actual, expected) in x.iter().zip(original) {
                assert_eq!(*actual / n as f32, expected);
            }
        }
    }

    #[test]
    fn packed_codes_are_little_endian_with_a_high_sign_bit() {
        for profile in PROFILES {
            let bits = profile as usize;
            for nonuniform in [false, true] {
                let levels = profile.levels(nonuniform);
                let mut wire = vec![0; 2 + 64 * bits / 8];
                // Binary16 magnitude 8 cancels the inverse normalization.
                wire[1] = if nonuniform { 0xc8 } else { 0x48 };
                for i in 0..64 {
                    for b in 0..bits {
                        let pos = i * bits + b;
                        wire[2 + pos / 8] |= (((i >> b) & 1) << (pos % 8)) as u8;
                    }
                }
                let mut x = [0.; 64];
                dequantize(&wire, profile, &mut x);
                for (i, &v) in x.iter().enumerate() {
                    let sign = if (i / levels.len()).is_multiple_of(2) {
                        1.
                    } else {
                        -1.
                    };
                    assert_eq!(v, sign * levels[i % levels.len()]);
                }
            }
        }
    }

    #[test]
    fn every_bf16_tail_and_unaligned_padding_is_literal() {
        for profile in PROFILES {
            for block in BLOCKS {
                for count in 1..=2 * block {
                    let layout = layout(Encoding::Bfloat16, count * 2, 3, 11);
                    let plan = plan(&layout, profile, block);
                    let mut src: Vec<_> = (0..layout.original_bytes()).map(|i| i as u8).collect();
                    let full = count / block;
                    for chunk in src[3..3 + full * block * 2].chunks_exact_mut(2 * block) {
                        chunk.fill(0);
                        chunk[2..4].copy_from_slice(&0xc100u16.to_le_bytes());
                    }
                    let bytes = packet(&plan, &src);
                    assert_eq!(
                        bytes.len(),
                        25 + 14 + (count % block) * 2 + full * (2 + block * profile as usize / 8)
                    );
                    let mut restored = vec![0; src.len()];
                    plan.decode_checked(&bytes, &mut restored).unwrap();
                    assert_eq!(restored, src);
                }
            }
        }
    }

    #[test]
    fn nonfinite_values_follow_the_same_policy_as_sanitized_inputs() {
        let packed = layout(Encoding::Fp8Page512, 32768, 0, 0);
        let layout = layout(Encoding::Bfloat16, 256, 0, 0);
        for profile in PROFILES {
            let p = plan(&layout, profile, 32);
            let values = |v: [u16; 4]| {
                v.into_iter()
                    .cycle()
                    .take(128)
                    .flat_map(u16::to_le_bytes)
                    .collect::<Vec<_>>()
            };
            let dirty = values([0xffc1, 0x7f80, 0xff80, 0x7f7f]);
            let clean = values([0, 0x477f, 0xc77f, 0x477f]);
            let wire = packet(&p, &dirty);
            assert_eq!(wire, packet(&p, &clean));
            let mut dst = [0; 256];
            p.decode_checked(&wire, &mut dst).unwrap();
            assert!(
                dst.as_chunks::<2>()
                    .0
                    .iter()
                    .all(|v| bf16(v).abs() <= BF16_LIMIT)
            );
            let p = plan(&packed, profile, 128);
            let mut src = vec![0; packed.original_bytes()];
            let zeros = packet(&p, &src);
            src[..2].copy_from_slice(&[127, 255]);
            assert_eq!(packet(&p, &src), zeros);
            p.decode_checked(&zeros, &mut src).unwrap();
            assert!(src.iter().all(|&b| b == 0));
        }
    }

    #[test]
    fn corruption_and_wrong_plans_leave_destination_untouched() {
        let layout = layout(Encoding::Bfloat16, 132, 1, 7);
        for block in [0, 16, 48, 256, usize::MAX] {
            assert!(for_page(&layout, Profile::Q4, block).is_err());
        }
        for profile in PROFILES {
            let p = plan(&layout, profile, 32);
            let src = [0x3f; 140];
            let mut bytes = packet(&p, &src);
            assert_eq!(&bytes[..5], b"TQKV1");
            let end = bytes.len() - 4;
            assert_eq!(bytes[end..], crc32(&bytes[..end]).to_le_bytes());
            let mut dst = [0xa5; 140];
            for i in 0..bytes.len() * 8 {
                bytes[i / 8] ^= 1 << (i % 8);
                let err = p.decode_checked(&bytes, &mut dst).unwrap_err();
                assert_eq!(
                    err.get_ref().unwrap().downcast_ref::<Checksum>(),
                    Some(&Checksum::Stored)
                );
                bytes[i / 8] ^= 1 << (i % 8);
            }
            for cut in 0..bytes.len() {
                assert!(p.decode_checked(&bytes[..cut], &mut dst).is_err());
            }
            assert!(p.decode_checked(&bytes, &mut dst[1..]).is_err());
            assert!(p.encode(&src[1..], &mut bytes).is_err());
            assert!(p.encode(&src, &mut bytes[1..]).is_err());
            for i in (0..HEADER).chain([HEADER + 1 + p.wire_block() + 1]) {
                let mut bad = bytes.clone();
                if i < HEADER {
                    bad[i] ^= 1;
                } else {
                    bad[i] = 0xfc;
                }
                let crc = crc32(&bad[..end]);
                bad[end..].copy_from_slice(&crc.to_le_bytes());
                assert_eq!(
                    p.decode_checked(&bad, &mut dst).unwrap_err().kind(),
                    ErrorKind::InvalidData
                );
            }
            bytes.push(0);
            assert!(p.decode_checked(&bytes, &mut dst).is_err());
            assert_eq!(dst, [0xa5; 140]);
        }
    }

    #[test]
    fn mixed_fields_and_small_literals_stay_lossless() {
        let fields = [
            Field {
                offset: 0,
                length: 256,
                encoding: Encoding::Bfloat16,
            },
            Field {
                offset: 256,
                length: 20,
                encoding: Encoding::Convolution20,
            },
        ];
        let mixed = codec::Plan::new(280, &fields).unwrap();
        assert!(matches!(
            for_page(&mixed, Profile::Q3, 64).unwrap(),
            Transport::Lossless(_)
        ));
        let small = layout(Encoding::Bytes, 7, 0, 0);
        let Transport::Lossless(cpu) = for_page(&small, Profile::Q4, 64).unwrap() else {
            panic!("opaque bytes must not be quantized");
        };
        let src = b"control";
        let mut bytes = vec![0; cpu.max_packet()];
        let (unit, used) = cpu
            .encode_capture(Default::default(), &[9; 32], src, &mut bytes, None)
            .unwrap();
        assert_eq!(unit.representation, Representation::Literal as i32);
        assert_eq!(&bytes[..used], src);
        assert_eq!(unit.raw_xxh3, crate::shared::record::checksum(src));
    }

    #[test]
    fn control_and_opaque_planes_keep_both_lossless_checksums() {
        use Encoding::*;
        for (kind, len) in [
            (Float32Matrix128, 65536),
            (Convolution20, 2000),
            (Convolution32, 3200),
            (Index132, 8448),
            (Bytes, 8192),
            (WindowFp4, 33792),
            (LatentFp4, 18432),
        ] {
            let layout = layout(kind, len, 4, 9);
            let src: Vec<_> = (0..layout.original_bytes())
                .map(|i| (i % 13) as u8)
                .collect();
            for profile in PROFILES {
                let Transport::Lossless(cpu) = for_page(&layout, profile, 128).unwrap() else {
                    panic!("{kind:?} must not be quantized");
                };
                let mut bytes = vec![0; cpu.max_packet()];
                let (unit, used) = cpu
                    .encode_capture(Default::default(), &[9; 32], &src, &mut bytes, None)
                    .unwrap();
                bytes.truncate(used);
                assert_eq!(unit.representation, Representation::Packet as i32);
                assert_eq!(&bytes[..4], b"ZKV1");
                assert_eq!(unit.stored_crc, crc32(&bytes));
                assert_eq!(unit.original_crc, crc32(&src));
                let mut dst = vec![0; src.len()];
                cpu.decode_checked(
                    &[&bytes],
                    &mut dst,
                    unit.stored_crc,
                    unit.original_crc,
                    None,
                )
                .unwrap();
                assert_eq!(src, dst);
                let err = cpu
                    .decode_checked(
                        &[&bytes],
                        &mut dst,
                        unit.stored_crc,
                        unit.original_crc ^ 1,
                        None,
                    )
                    .unwrap_err();
                assert_eq!(
                    err.get_ref().unwrap().downcast_ref::<Checksum>(),
                    Some(&Checksum::Original)
                );
            }
        }
    }

    // Fixed-seed unit-variance noise, with an independent 1/64 probability of
    // multiplying a sample by 16 in the outlier distribution.
    fn samples(encoding: Encoding, heavy: bool) -> Vec<u8> {
        let mut state = 0x37ab_9f5d_ca10_81c3u64;
        let mut uniform = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 40) as f32 / 16777216.
        };
        let mut sample = || {
            let v = (0..12).map(|_| uniform()).sum::<f32>() - 6.;
            if uniform() < 1. / 64. && heavy {
                16. * v
            } else {
                v
            }
        };
        if encoding == Encoding::Bfloat16 {
            return (0..65536 + 17)
                .flat_map(|_| to_bf16(sample()).to_le_bytes())
                .collect();
        }
        let spec = encoding.page_spec().unwrap();
        let mut src = vec![0; spec.block * 2];
        for (r, row) in src.chunks_exact_mut(spec.stride).enumerate() {
            for byte in &mut row[..512] {
                *byte = to_e4m3(sample());
            }
            for (i, byte) in row[512..].iter_mut().enumerate() {
                *byte = (i * 127 + r) as u8;
            }
        }
        src
    }

    fn errors(kind: Encoding, src: &[u8], dst: &[u8]) -> (f64, f64, f64) {
        let (mut xx, mut yy, mut xy, mut err, mut peak) = (0., 0., 0., 0., 0f64);
        let mut add = |a: f32, b: f32| {
            let (x, y) = (a as f64, b as f64);
            xx += x * x;
            yy += y * y;
            xy += x * y;
            err += (x - y).powi(2);
            peak = peak.max((x - y).abs());
        };
        if kind == Encoding::Bfloat16 {
            for (a, b) in src.as_chunks::<2>().0.iter().zip(dst.as_chunks::<2>().0) {
                add(bf16(a), bf16(b));
            }
        } else {
            let stride = kind.page_spec().unwrap().stride;
            for (a, b) in src.chunks_exact(stride).zip(dst.chunks_exact(stride)) {
                assert_eq!(&a[512..], &b[512..]);
                for i in 0..512 {
                    add(e4m3(a[i]), e4m3(b[i]));
                }
            }
        }
        (xy / (xx * yy).sqrt(), (err / xx).sqrt(), peak)
    }

    #[test]
    fn packed_plane_fidelity_size_and_cpu_throughput() {
        use Encoding::*;
        for kind in [Bfloat16, Fp8Page512, Latent528, Latent576] {
            for heavy in [false, true] {
                let src = samples(kind, heavy);
                let layout = layout(kind, src.len(), 0, 0);
                let values = kind
                    .page_spec()
                    .map_or(src.len() / 2, |spec| 2 * spec.rows * 512);
                let width = if kind == Bfloat16 { 2 } else { 1 };
                let mut dst = vec![0; src.len()];
                for block in BLOCKS {
                    for profile in PROFILES {
                        let p = plan(&layout, profile, block);
                        let mut bytes = packet(&p, &src);
                        let count = values / block;
                        let literal = src.len() - count * block * width;
                        let bits = profile as usize;
                        assert_eq!(bytes.len(), 25 + literal + count * (2 + block * bits / 8));
                        let mut repeat = vec![0; bytes.len()];
                        let start = Instant::now();
                        p.encode(&src, &mut repeat).unwrap();
                        let encoded = start.elapsed();
                        assert_eq!(bytes, repeat);
                        let start = Instant::now();
                        p.decode_checked(&bytes, &mut dst).unwrap();
                        let decoded = start.elapsed();
                        let (cos, rel, max) = errors(kind, &src, &dst);
                        let mib = src.len() as f64 / 1048576.;
                        let ratio = src.len() as f64 / bytes.len() as f64;
                        let ideal = (8 * width) as f64 / bits as f64;
                        println!(
                            "{kind:?} heavy={heavy} {} n={block} raw={} packet={} literal={literal} scales={} ratio={ratio:.5} ideal={ideal:.5} cos={cos:.7} rel_l2={rel:.7} max_abs={max:.5} encode_MiB_s={:.2} decode_MiB_s={:.2}",
                            profile.revision(),
                            src.len(),
                            bytes.len(),
                            count * 2,
                            mib / encoded.as_secs_f64(),
                            mib / decoded.as_secs_f64()
                        );
                        assert!(ratio > 1. && ratio < ideal);
                        assert!(rel < if profile == Profile::Q4 { 0.115 } else { 0.2 });
                        if heavy {
                            assert!(cos > if profile == Profile::Q4 { 0.995 } else { 0.985 });
                        }
                        let last = bytes.len() - 5;
                        bytes[last] ^= 1;
                        assert!(p.decode_checked(&bytes, &mut dst).is_err());
                    }
                }
            }
        }
    }
}
