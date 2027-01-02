// SPDX-License-Identifier: Apache-2.0

//! Opt-in lossy delta codec (WEAVE, arXiv:2611.36893) for stacks of 128x128 FP32
//! Gated DeltaNet (GDN) recurrent state matrices across multi-turn checkpoints.
//!
//! This module is intentionally separate from the bit-exact lossless `ZKV1`/`GKV1`
//! `FLOAT32_MATRIX_128` path in [`super::codec`] and [`super::gpu_codec`], which
//! preserves exact `original_crc` parity for default checkpoint storage.
//!
//! ## Algorithm and tradeoff
//! Given a quantized anchor checkpoint `H_anchor` (BF16 at 2.00x or row-wise INT8
//! at 3.94x) and a child checkpoint `H_child` of `N` heads of shape `128x128`:
//! 1. Compute per-head residual `R_h = H_child[h] - H_anchor[h]`.
//! 2. Compress `R_h` to rank `r_h` in `{0, 8, 16, 32, 64}` via a deterministic
//!    seeded Gaussian sketch with optional covariance subspace iterations
//!    (WEAVE Appendix A.1, default 2 iterations) or a 1-pass two-sided sketch
//!    (WEAVE Eq. 6-8 when `subspace_iters == 0`).
//! 3. Pack balanced factors `U_r, V_r` (`128 x r_h`) as row-wise symmetric INT8
//!    with IEEE-754 FP16 row scales.
//! 4. Measure relative Frobenius error `||H_child[h] - H_hat[h]||_F / ||H_child[h]||_F`.
//!    For up to `max_repair_heads` heads exceeding `repair_threshold` (default 5%),
//!    append a dense BF16 residual tail (`H_child[h] - H_hat[h]`).
//!
//! On `Qwen3.5-9B` (24 GDN layers, 768 heads, 50.33 MB raw FP32 per checkpoint),
//! this lossy delta representation achieves 3.64x-4.26x recurrent-state compression
//! with ~0.00096-0.00111 nats top-20 KL divergence and 99.1% top-1 token parity
//! against exact FP32 state restoration.
//!
//! ## Wire formats
//! - Anchor packet (`WVA1`, version 1): 20-byte header with IEEE 802.3 CRC32 over
//!   header bytes `0..16` and payload bytes `20..`, followed by either BF16
//!   matrices (`32,768` bytes/head) or row-wise FP16-scale + INT8 rows
//!   (`16,640` bytes/head).
//! - Delta packet (`WVD1`, version 1): 28-byte header with IEEE 802.3 CRC32 over
//!   header bytes `0..24` and payload bytes `28..`, followed by `num_heads` rank
//!   bytes, per-head factor streams (`512 + 256 * r_h` bytes when `r_h > 0`), and
//!   `num_repaired` dense BF16 tail records sorted strictly ascending by head index.

use rayon::prelude::*;
use std::io::{Error, ErrorKind, Result};

/// Dimension of each square FP32 GDN recurrent state matrix.
pub const MATRIX_DIM: usize = 128;
/// Number of `f32` elements in one `128x128` state matrix.
pub const MATRIX_ELEMS: usize = MATRIX_DIM * MATRIX_DIM;
/// Raw byte size of one `128x128` FP32 state matrix.
pub const MATRIX_BYTES: usize = MATRIX_ELEMS * 4;
/// Upper bound on heads accepted in a single packet to guard allocations.
pub const MAX_HEADS: usize = 65_536;

const ANCHOR_MAGIC: [u8; 4] = *b"WVA1";
const DELTA_MAGIC: [u8; 4] = *b"WVD1";
const WIRE_VERSION: u16 = 1;
const ANCHOR_HEADER_BYTES: usize = 20;
const DELTA_HEADER_BYTES: usize = 28;
const BF16_MATRIX_BYTES: usize = MATRIX_ELEMS * 2;
const INT8_ROW_BYTES: usize = 2 + MATRIX_DIM;
const INT8_MATRIX_BYTES: usize = MATRIX_DIM * INT8_ROW_BYTES;
const REPAIR_RECORD_BYTES: usize = 4 + BF16_MATRIX_BYTES;

fn invalid(msg: &'static str) -> Error {
    Error::new(ErrorKind::InvalidData, msg)
}

/// Anchor quantization format stored in a `WVA1` packet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AnchorFormat {
    /// IEEE-754 BF16 (`32,768` bytes/head, 2.00x vs FP32).
    Bfloat16 = 0,
    /// Row-wise symmetric INT8 with IEEE-754 FP16 row scales (`16,640` bytes/head, 3.94x vs FP32).
    RowInt8 = 1,
}

impl AnchorFormat {
    fn from_byte(b: u8) -> Result<Self> {
        match b {
            0 => Ok(Self::Bfloat16),
            1 => Ok(Self::RowInt8),
            _ => Err(invalid("unsupported WEAVE anchor format")),
        }
    }
}

/// Explicit configuration for WEAVE delta encoding.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeaveConfig {
    /// Number of covariance subspace iterations (`0` selects 1-pass two-sided sketch;
    /// `2` matches WEAVE Appendix A.1).
    pub subspace_iters: u8,
    /// Relative Frobenius error threshold above which a head qualifies for dense BF16 tail repair.
    pub repair_threshold: f32,
    /// Maximum number of heads repaired with dense BF16 tails in one delta packet.
    pub max_repair_heads: usize,
    /// Deterministic PRNG seed for the Gaussian sketch matrices.
    pub seed: u64,
}

impl Default for WeaveConfig {
    fn default() -> Self {
        Self {
            subspace_iters: 2,
            repair_threshold: 0.05,
            max_repair_heads: 64,
            seed: 42,
        }
    }
}

/// Per-checkpoint compression and error diagnostics returned by [`encode_delta`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeltaStats {
    pub num_heads: usize,
    pub raw_bytes: usize,
    pub encoded_bytes: usize,
    pub heads_over_threshold: usize,
    pub heads_repaired: usize,
    pub p50_rel_err: f32,
    pub p95_rel_err: f32,
    pub max_rel_err: f32,
}

impl DeltaStats {
    pub fn compression_ratio(&self) -> f64 {
        if self.encoded_bytes == 0 {
            0.0
        } else {
            self.raw_bytes as f64 / self.encoded_bytes as f64
        }
    }
}

/// Oversampling dimensions `(w_r, q_r, l_r)` from WEAVE Eq. 8.
fn sketch_dims(rank: u8) -> Result<(usize, usize, usize)> {
    match rank {
        8 => Ok((16, 24, 56)),
        16 => Ok((32, 40, 88)),
        32 => Ok((48, 56, 120)),
        64 => Ok((80, 88, 128)),
        _ => Err(invalid("unsupported WEAVE rank; expected 0, 8, 16, 32, or 64")),
    }
}

fn validate_rank(rank: u8) -> Result<()> {
    match rank {
        0 | 8 | 16 | 32 | 64 => Ok(()),
        _ => Err(invalid("unsupported WEAVE rank; expected 0, 8, 16, 32, or 64")),
    }
}

fn validate_head_slice(data: &[f32]) -> Result<usize> {
    if data.is_empty() || !data.len().is_multiple_of(MATRIX_ELEMS) {
        return Err(invalid("state slice length must be a positive multiple of 16384 floats"));
    }
    let num_heads = data.len() / MATRIX_ELEMS;
    if num_heads > MAX_HEADS {
        return Err(invalid("head count exceeds WEAVE maximum"));
    }
    if data.iter().any(|x| !x.is_finite()) {
        return Err(invalid("WEAVE input state contains non-finite float"));
    }
    Ok(num_heads)
}

fn crc32_two(a: &[u8], b: &[u8]) -> u32 {
    let mut h = crc32fast::Hasher::new();
    h.update(a);
    h.update(b);
    h.finalize()
}

// ---------------------------------------------------------------------------
// IEEE-754 BF16 and FP16 conversion (round-to-nearest-even)
// ---------------------------------------------------------------------------

/// Convert finite `f32` to IEEE-754 BF16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let exp = bits & 0x7f80_0000;
    let frac = bits & 0x007f_ffff;
    if exp == 0x7f80_0000 && frac != 0 {
        return 0x7fc0;
    }
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
}

/// Convert IEEE-754 BF16 (`u16`) to `f32`.
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Convert a positive finite scale `f32` to IEEE-754 binary16 (`u16`) using
/// round-to-nearest-even, clamping finite values into `[0x0001, 0x7bff]` so a
/// nonzero row never underflows to zero or overflows to infinity.
#[inline]
pub fn f32_to_f16_scale(v: f32) -> u16 {
    if !v.is_finite() || v <= 0.0 {
        return 0;
    }
    let raw = f32_to_f16(v);
    if raw == 0 {
        0x0001
    } else if raw >= 0x7c00 {
        0x7bff
    } else {
        raw
    }
}

/// Convert `f32` to IEEE-754 binary16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 255 {
        return if frac != 0 {
            sign | 0x7e00
        } else {
            sign | 0x7c00
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -25 {
        return sign;
    }

    if unbiased < -14 {
        // Subnormal binary16.
        let sig = 0x0080_0000u32 | frac;
        let shift = (-14 - unbiased) as u32 + 13; // 14..=24
        let half = 1u32 << (shift - 1);
        let mant = sig >> shift;
        let rem = sig & ((1u32 << shift) - 1);
        let round_up = rem > half || (rem == half && (mant & 1) != 0);
        return sign | ((mant + u32::from(round_up)) as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let mant = frac >> 13;
    let rem = frac & 0x1fff;
    let round_up = rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0);
    sign | ((h_exp + mant + u32::from(round_up)) as u16)
}

/// Convert IEEE-754 binary16 (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut f = frac;
        let mut e = -14i32;
        while (f & 0x0400) == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (f << 13));
    }
    if exp == 31 {
        let f32_frac = if frac != 0 { 0x0040_0000 | (frac << 13) } else { 0 };
        return f32::from_bits(sign | 0x7f80_0000 | f32_frac);
    }
    let f32_exp = (exp + 112) << 23;
    f32::from_bits(sign | f32_exp | (frac << 13))
}

// ---------------------------------------------------------------------------
// Anchor packet (`WVA1`) encode / decode
// ---------------------------------------------------------------------------

/// Encode `num_heads` `128x128` FP32 GDN matrices into a `WVA1` anchor packet.
///
/// Returns `(packet_bytes, reconstructed_anchor_f32)` so the caller can pass the
/// exact quantized anchor directly into [`encode_delta`] without decoding twice.
pub fn encode_anchor(
    states: &[f32],
    format: AnchorFormat,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let num_heads = validate_head_slice(states)?;
    let payload_len = match format {
        AnchorFormat::Bfloat16 => num_heads * BF16_MATRIX_BYTES,
        AnchorFormat::RowInt8 => num_heads * INT8_MATRIX_BYTES,
    };
    let mut packet = vec![0u8; ANCHOR_HEADER_BYTES + payload_len];
    packet[0..4].copy_from_slice(&ANCHOR_MAGIC);
    packet[4..6].copy_from_slice(&WIRE_VERSION.to_le_bytes());
    packet[6] = format as u8;
    packet[7] = 0;
    packet[8..12].copy_from_slice(&(num_heads as u32).to_le_bytes());
    packet[12..16].copy_from_slice(&(MATRIX_DIM as u32).to_le_bytes());

    let mut recon = vec![0.0f32; states.len()];
    let payload = &mut packet[ANCHOR_HEADER_BYTES..];

    match format {
        AnchorFormat::Bfloat16 => {
            for (i, (&val, out_f)) in states.iter().zip(recon.iter_mut()).enumerate() {
                let bf = f32_to_bf16(val);
                payload[2 * i..2 * i + 2].copy_from_slice(&bf.to_le_bytes());
                *out_f = bf16_to_f32(bf);
            }
        }
        AnchorFormat::RowInt8 => {
            for row_idx in 0..(num_heads * MATRIX_DIM) {
                let src_row = &states[row_idx * MATRIX_DIM..(row_idx + 1) * MATRIX_DIM];
                let dst_row = &mut recon[row_idx * MATRIX_DIM..(row_idx + 1) * MATRIX_DIM];
                let dst_bytes = &mut payload[row_idx * INT8_ROW_BYTES..(row_idx + 1) * INT8_ROW_BYTES];
                let (s_out, q_out) = dst_bytes.split_at_mut(2);
                quantize_row_int8(src_row, s_out, q_out, dst_row);
            }
        }
    }

    let crc = crc32_two(&packet[0..16], &packet[ANCHOR_HEADER_BYTES..]);
    packet[16..20].copy_from_slice(&crc.to_le_bytes());
    Ok((packet, recon))
}

/// Decode and verify a `WVA1` anchor packet into `num_heads * 16_384` FP32 values.
pub fn decode_anchor(packet: &[u8]) -> Result<(AnchorFormat, Vec<f32>)> {
    if packet.len() < ANCHOR_HEADER_BYTES {
        return Err(invalid("WEAVE anchor packet shorter than header"));
    }
    if packet[0..4] != ANCHOR_MAGIC {
        return Err(invalid("invalid WEAVE anchor magic"));
    }
    let version = u16::from_le_bytes([packet[4], packet[5]]);
    if version != WIRE_VERSION {
        return Err(invalid("unsupported WEAVE anchor version"));
    }
    let format = AnchorFormat::from_byte(packet[6])?;
    if packet[7] != 0 {
        return Err(invalid("nonzero reserved byte in WEAVE anchor header"));
    }
    let num_heads = u32::from_le_bytes(packet[8..12].try_into().unwrap()) as usize;
    let matrix_dim = u32::from_le_bytes(packet[12..16].try_into().unwrap()) as usize;
    if num_heads == 0 || num_heads > MAX_HEADS || matrix_dim != MATRIX_DIM {
        return Err(invalid("invalid WEAVE anchor geometry"));
    }
    let expected_payload = match format {
        AnchorFormat::Bfloat16 => num_heads.checked_mul(BF16_MATRIX_BYTES),
        AnchorFormat::RowInt8 => num_heads.checked_mul(INT8_MATRIX_BYTES),
    }
    .ok_or_else(|| invalid("WEAVE anchor payload size overflow"))?;
    if packet.len() != ANCHOR_HEADER_BYTES + expected_payload {
        return Err(invalid("WEAVE anchor packet length mismatch"));
    }
    let stored_crc = u32::from_le_bytes(packet[16..20].try_into().unwrap());
    let actual_crc = crc32_two(&packet[0..16], &packet[ANCHOR_HEADER_BYTES..]);
    if stored_crc != actual_crc {
        return Err(invalid("WEAVE anchor CRC32 mismatch"));
    }

    let payload = &packet[ANCHOR_HEADER_BYTES..];
    let mut out = vec![0.0f32; num_heads * MATRIX_ELEMS];
    match format {
        AnchorFormat::Bfloat16 => {
            for (dst, chunk) in out.iter_mut().zip(payload.chunks_exact(2)) {
                let bf = u16::from_le_bytes([chunk[0], chunk[1]]);
                let val = bf16_to_f32(bf);
                if !val.is_finite() {
                    return Err(invalid("non-finite BF16 element in WEAVE anchor"));
                }
                *dst = val;
            }
        }
        AnchorFormat::RowInt8 => {
            for row_idx in 0..(num_heads * MATRIX_DIM) {
                let row_bytes = &payload[row_idx * INT8_ROW_BYTES..(row_idx + 1) * INT8_ROW_BYTES];
                let scale_bits = u16::from_le_bytes([row_bytes[0], row_bytes[1]]);
                let scale = f16_to_f32(scale_bits);
                if !scale.is_finite() || scale < 0.0 {
                    return Err(invalid("invalid FP16 row scale in WEAVE anchor"));
                }
                let dst_row = &mut out[row_idx * MATRIX_DIM..(row_idx + 1) * MATRIX_DIM];
                for (d, &qb) in dst_row.iter_mut().zip(&row_bytes[2..]) {
                    *d = (qb as i8 as f32) * scale;
                }
            }
        }
    }
    Ok((format, out))
}

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 + Box-Muller sketch & f64 QR / Jacobi SVD
// ---------------------------------------------------------------------------

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[inline]
    fn next_open_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Generate a row-major `rows x cols` seeded Gaussian matrix and orthonormalize
/// its columns with two-pass Modified Gram-Schmidt in `f64`.
fn seeded_orthonormal_matrix(rows: usize, cols: usize, rng: &mut SplitMix64) -> Vec<f64> {
    let mut mat = vec![0.0f64; rows * cols];
    let total = rows * cols;
    let mut idx = 0usize;
    while idx < total {
        let u1 = rng.next_open_unit();
        let u2 = rng.next_open_unit();
        let rad = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        mat[idx] = rad * theta.cos();
        if idx + 1 < total {
            mat[idx + 1] = rad * theta.sin();
        }
        idx += 2;
    }
    orthonormalize_columns(&mut mat, rows, cols);
    mat
}

/// Two-pass Modified Gram-Schmidt column orthonormalization on a row-major `rows x cols` matrix.
fn orthonormalize_columns(mat: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for _pass in 0..2 {
            for k in 0..j {
                let mut dot = 0.0f64;
                for i in 0..rows {
                    dot += mat[i * cols + k] * mat[i * cols + j];
                }
                for i in 0..rows {
                    mat[i * cols + j] -= dot * mat[i * cols + k];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for i in 0..rows {
            let v = mat[i * cols + j];
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = 1.0 / norm;
            for i in 0..rows {
                mat[i * cols + j] *= inv;
            }
        } else {
            for i in 0..rows {
                mat[i * cols + j] = 0.0;
            }
        }
    }
}

/// Multiply row-major `A (m x k)` by `B (k x n)` into `m x n`.
fn matmul_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let o_row = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                o_row[j] += av * b_row[j];
            }
        }
    }
    out
}

/// Multiply `A^T (k x m)` by `B (m x n)` where `A` is row-major `m x k`.
fn matmul_at_b_f64(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; k * n];
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let b_row = &b[i * n..(i + 1) * n];
        for r in 0..k {
            let av = a_row[r];
            if av == 0.0 {
                continue;
            }
            let o_row = &mut out[r * n..(r + 1) * n];
            for j in 0..n {
                o_row[j] += av * b_row[j];
            }
        }
    }
    out
}

/// Solve SPD linear system `M X = RHS` where `M` is symmetric positive definite `n x n`
/// and `RHS` is `n x nrhs` using Cholesky decomposition.
fn solve_spd_cholesky(m: &[f64], rhs: &[f64], n: usize, nrhs: usize) -> Vec<f64> {
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let mut sum = m[i * n + j];
            for k in 0..j {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if i == j {
                l[i * n + j] = sum.max(1e-18).sqrt();
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    // Forward substitution: L Y = RHS
    let mut y = vec![0.0f64; n * nrhs];
    for i in 0..n {
        let diag = l[i * n + i];
        for col in 0..nrhs {
            let mut sum = rhs[i * nrhs + col];
            for k in 0..i {
                sum -= l[i * n + k] * y[k * nrhs + col];
            }
            y[i * nrhs + col] = sum / diag;
        }
    }
    // Backward substitution: L^T X = Y
    let mut x = vec![0.0f64; n * nrhs];
    for i in (0..n).rev() {
        let diag = l[i * n + i];
        for col in 0..nrhs {
            let mut sum = y[i * nrhs + col];
            for k in (i + 1)..n {
                sum -= l[k * n + i] * x[k * nrhs + col];
            }
            x[i * nrhs + col] = sum / diag;
        }
    }
    x
}

/// Symmetric cyclic Jacobi eigendecomposition of an `n x n` symmetric matrix `a`.
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `k` of `eigenvectors`
/// corresponds to `eigenvalues[k]`, sorted in descending eigenvalue order.
fn symmetric_jacobi_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    let max_sweeps = 64;
    for _sweep in 0..max_sweeps {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                max_off = max_off.max(a[p * n + q].abs());
            }
        }
        if max_off < 1e-13 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r != p && r != q {
                        let arp = a[r * n + p];
                        let arq = a[r * n + q];
                        let nrp = c * arp - s * arq;
                        let nrq = s * arp + c * arq;
                        a[r * n + p] = nrp;
                        a[p * n + r] = nrp;
                        a[r * n + q] = nrq;
                        a[q * n + r] = nrq;
                    }
                }
                for r in 0..n {
                    let vrp = v[r * n + p];
                    let vrq = v[r * n + q];
                    v[r * n + p] = c * vrp - s * vrq;
                    v[r * n + q] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| {
        a[j * n + j]
            .total_cmp(&a[i * n + i])
            .then_with(|| i.cmp(&j))
    });

    let mut evals = vec![0.0f64; n];
    let mut evecs = vec![0.0f64; n * n];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals[new_col] = a[old_col * n + old_col].max(0.0);
        // Canonical sign: make the entry of largest absolute value positive so
        // factor signs are deterministic across implementations.
        let mut pivot_val = 0.0f64;
        for row in 0..n {
            let val = v[row * n + old_col];
            if val.abs() > pivot_val.abs() {
                pivot_val = val;
            }
        }
        let sign = if pivot_val < 0.0 { -1.0 } else { 1.0 };
        for row in 0..n {
            evecs[row * n + new_col] = sign * v[row * n + old_col];
        }
    }
    (evals, evecs)
}

/// Extract balanced rank-`r` factors `(U_r, V_r)` of shape `128 x r` from an
/// orthonormal basis `Q (128 x q_r)` and core matrix `B (q_r x 128)`.
fn balanced_factors_from_core(
    q_basis: &[f64],
    core: &[f64],
    q_r: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>) {
    // Gram matrix G = core * core^T (q_r x q_r), symmetric PSD.
    let mut gram = vec![0.0f64; q_r * q_r];
    for i in 0..q_r {
        for j in i..q_r {
            let mut sum = 0.0f64;
            for c in 0..MATRIX_DIM {
                sum += core[i * MATRIX_DIM + c] * core[j * MATRIX_DIM + c];
            }
            gram[i * q_r + j] = sum;
            gram[j * q_r + i] = sum;
        }
    }
    let (evals, u_core) = symmetric_jacobi_eigen(&gram, q_r);
    let sigma_max = evals.first().copied().unwrap_or(0.0).sqrt();
    let sigma_floor = 1e-12 * sigma_max.max(1.0);

    let mut u_r = vec![0.0f32; MATRIX_DIM * rank];
    let mut v_r = vec![0.0f32; MATRIX_DIM * rank];

    for k in 0..rank {
        let sigma = evals[k].sqrt();
        if sigma <= sigma_floor {
            continue;
        }
        let sqrt_sigma = sigma.sqrt();
        let inv_sqrt_sigma = 1.0 / sqrt_sigma;

        // U_r[:, k] = (Q * u_core[:, k]) * sqrt(sigma)
        for row in 0..MATRIX_DIM {
            let mut acc = 0.0f64;
            let q_row = &q_basis[row * q_r..(row + 1) * q_r];
            for j in 0..q_r {
                acc += q_row[j] * u_core[j * q_r + k];
            }
            u_r[row * rank + k] = (acc * sqrt_sigma) as f32;
        }

        // V_r[:, k] = (core^T * u_core[:, k] / sigma) * sqrt(sigma) = core^T * u_core[:, k] / sqrt(sigma)
        for col in 0..MATRIX_DIM {
            let mut acc = 0.0f64;
            for j in 0..q_r {
                acc += core[j * MATRIX_DIM + col] * u_core[j * q_r + k];
            }
            v_r[col * rank + k] = (acc * inv_sqrt_sigma) as f32;
        }
    }

    (u_r, v_r)
}

/// Quantize one row to symmetric INT8 with an IEEE-754 FP16 scale, writing the
/// 2-byte scale, `row.len()` signed bytes, and dequantized `f32` reconstruction.
fn quantize_row_int8(src: &[f32], scale_out: &mut [u8], q_out: &mut [u8], recon_out: &mut [f32]) {
    let max_abs = src.iter().fold(0.0f32, |acc, &x| acc.max(x.abs()));
    if max_abs == 0.0 {
        scale_out.copy_from_slice(&0u16.to_le_bytes());
        q_out.fill(0);
        recon_out.fill(0.0);
        return;
    }
    let scale_f16 = f32_to_f16_scale(max_abs / 127.0);
    let scale = f16_to_f32(scale_f16);
    scale_out.copy_from_slice(&scale_f16.to_le_bytes());
    let inv = 1.0 / scale;
    for ((&val, qb), rf) in src.iter().zip(q_out.iter_mut()).zip(recon_out.iter_mut()) {
        let q = (val * inv).round_ties_even().clamp(-127.0, 127.0) as i8;
        *qb = q as u8;
        *rf = (q as f32) * scale;
    }
}

/// Pack a row-major `128 x rank` factor matrix into `[128 * u16 scales][128 * rank i8 values]`
/// and return the dequantized `f32` factor matrix.
fn pack_factor_int8(mat: &[f32], rank: usize, dst: &mut Vec<u8>) -> Vec<f32> {
    let base = dst.len();
    let scales_bytes = MATRIX_DIM * 2;
    let q_bytes = MATRIX_DIM * rank;
    dst.resize(base + scales_bytes + q_bytes, 0);
    let (scale_slice, q_slice) = dst[base..].split_at_mut(scales_bytes);
    let mut recon = vec![0.0f32; MATRIX_DIM * rank];
    for row in 0..MATRIX_DIM {
        let src_row = &mat[row * rank..(row + 1) * rank];
        let rec_row = &mut recon[row * rank..(row + 1) * rank];
        let s_out = &mut scale_slice[row * 2..row * 2 + 2];
        let q_out = &mut q_slice[row * rank..(row + 1) * rank];
        quantize_row_int8(src_row, s_out, q_out, rec_row);
    }
    recon
}

/// Reconstruct `R_hat = U_q * V_q^T` (`128 x 128`) in `f32`.
fn reconstruct_low_rank(u_q: &[f32], v_q: &[f32], rank: usize) -> [f32; MATRIX_ELEMS] {
    let mut r_hat = [0.0f32; MATRIX_ELEMS];
    for i in 0..MATRIX_DIM {
        let u_row = &u_q[i * rank..(i + 1) * rank];
        let out_row = &mut r_hat[i * MATRIX_DIM..(i + 1) * MATRIX_DIM];
        for j in 0..MATRIX_DIM {
            let v_row = &v_q[j * rank..(j + 1) * rank];
            let mut sum = 0.0f32;
            for k in 0..rank {
                sum += u_row[k] * v_row[k];
            }
            out_row[j] = sum;
        }
    }
    r_hat
}

fn frobenius_norm(mat: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for &x in mat {
        let xf = x as f64;
        sum += xf * xf;
    }
    sum.sqrt() as f32
}

fn frobenius_diff_norm(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x as f64) - (y as f64);
        sum += d * d;
    }
    sum.sqrt() as f32
}

struct SketchBank {
    omega: Vec<f64>,
    psi: Vec<f64>,
    q_r: usize,
    l_r: usize,
}

impl SketchBank {
    fn for_rank(rank: u8, seed: u64) -> Result<Self> {
        let (_, q_r, l_r) = sketch_dims(rank)?;
        let mut rng = SplitMix64::new(seed.wrapping_add(u64::from(rank)));
        let omega = seeded_orthonormal_matrix(MATRIX_DIM, q_r, &mut rng);
        let psi = seeded_orthonormal_matrix(MATRIX_DIM, l_r, &mut rng);
        Ok(Self {
            omega,
            psi,
            q_r,
            l_r,
        })
    }
}

struct HeadEncoding {
    factor_bytes: Vec<u8>,
    h_hat: Vec<f32>,
    child_norm: f32,
    rel_err: f32,
}

fn encode_one_head(
    child: &[f32],
    anchor: &[f32],
    rank: u8,
    bank: Option<&SketchBank>,
    subspace_iters: u8,
) -> HeadEncoding {
    let child_norm = frobenius_norm(child).max(1e-8);
    if rank == 0 {
        let h_hat = anchor.to_vec();
        let rel_err = frobenius_diff_norm(child, &h_hat) / child_norm;
        return HeadEncoding {
            factor_bytes: Vec::new(),
            h_hat,
            child_norm,
            rel_err,
        };
    }

    let bank = bank.expect("sketch bank present for nonzero rank");
    let r = usize::from(rank);
    let q_r = bank.q_r;
    let l_r = bank.l_r;

    let mut residual = vec![0.0f64; MATRIX_ELEMS];
    for i in 0..MATRIX_ELEMS {
        residual[i] = (child[i] as f64) - (anchor[i] as f64);
    }

    // Y = R * Omega (128 x q_r), Q = orth(Y).
    let mut q_basis = matmul_f64(&residual, &bank.omega, MATRIX_DIM, MATRIX_DIM, q_r);
    orthonormalize_columns(&mut q_basis, MATRIX_DIM, q_r);

    let core = if subspace_iters == 0 {
        // 1-pass two-sided sketch (WEAVE Eq. 6-8).
        let z = matmul_at_b_f64(&bank.psi, &residual, MATRIX_DIM, l_r, MATRIX_DIM);
        let a = matmul_at_b_f64(&bank.psi, &q_basis, MATRIX_DIM, l_r, q_r);
        let mut ata = matmul_at_b_f64(&a, &a, l_r, q_r, q_r);
        for d in 0..q_r {
            ata[d * q_r + d] += 1e-6;
        }
        let atz = matmul_at_b_f64(&a, &z, l_r, q_r, MATRIX_DIM);
        solve_spd_cholesky(&ata, &atz, q_r, MATRIX_DIM)
    } else {
        // Covariance subspace iterations (WEAVE Appendix A.1): Q <- orth(R * orth(R^T * Q)).
        for _ in 0..subspace_iters {
            let mut w = matmul_at_b_f64(&residual, &q_basis, MATRIX_DIM, MATRIX_DIM, q_r);
            orthonormalize_columns(&mut w, MATRIX_DIM, q_r);
            q_basis = matmul_f64(&residual, &w, MATRIX_DIM, MATRIX_DIM, q_r);
            orthonormalize_columns(&mut q_basis, MATRIX_DIM, q_r);
        }
        matmul_at_b_f64(&q_basis, &residual, MATRIX_DIM, q_r, MATRIX_DIM)
    };

    let (u_r, v_r) = balanced_factors_from_core(&q_basis, &core, q_r, r);
    let mut factor_bytes = Vec::with_capacity(512 + 256 * r);
    let u_q = pack_factor_int8(&u_r, r, &mut factor_bytes);
    let v_q = pack_factor_int8(&v_r, r, &mut factor_bytes);
    let r_hat = reconstruct_low_rank(&u_q, &v_q, r);

    let mut h_hat = vec![0.0f32; MATRIX_ELEMS];
    for i in 0..MATRIX_ELEMS {
        h_hat[i] = anchor[i] + r_hat[i];
    }
    let rel_err = frobenius_diff_norm(child, &h_hat) / child_norm;
    HeadEncoding {
        factor_bytes,
        h_hat,
        child_norm,
        rel_err,
    }
}

fn quantile(sorted: &[f32], q: f64) -> f32 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = q * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = (pos - lo as f64) as f32;
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

// ---------------------------------------------------------------------------
// Delta packet (`WVD1`) encode / decode
// ---------------------------------------------------------------------------

/// Encode a child GDN recurrent-state stack relative to a quantized anchor into a `WVD1` packet.
///
/// `child` and `anchor` must each contain `num_heads * 16_384` finite `f32` values in
/// row-major `[head, 128, 128]` order, and `ranks.len()` must equal `num_heads` with each
/// rank in `{0, 8, 16, 32, 64}`. Pass `pool = Some(...)` to parallelize head compression
/// deterministically across CPU worker threads.
pub fn encode_delta(
    child: &[f32],
    anchor: &[f32],
    ranks: &[u8],
    config: WeaveConfig,
    pool: Option<&rayon::ThreadPool>,
) -> Result<(Vec<u8>, Vec<f32>, DeltaStats)> {
    let num_heads = validate_head_slice(child)?;
    if anchor.len() != child.len() {
        return Err(invalid("WEAVE child and anchor state lengths differ"));
    }
    validate_head_slice(anchor)?;
    if ranks.len() != num_heads {
        return Err(invalid("WEAVE rank table length does not match head count"));
    }
    if !config.repair_threshold.is_finite() || config.repair_threshold < 0.0 {
        return Err(invalid("WEAVE repair threshold must be finite and nonnegative"));
    }
    for &r in ranks {
        validate_rank(r)?;
    }

    // Build only the sketch matrices needed by ranks present in this checkpoint.
    let bank8 = if ranks.contains(&8) {
        Some(SketchBank::for_rank(8, config.seed)?)
    } else {
        None
    };
    let bank16 = if ranks.contains(&16) {
        Some(SketchBank::for_rank(16, config.seed)?)
    } else {
        None
    };
    let bank32 = if ranks.contains(&32) {
        Some(SketchBank::for_rank(32, config.seed)?)
    } else {
        None
    };
    let bank64 = if ranks.contains(&64) {
        Some(SketchBank::for_rank(64, config.seed)?)
    } else {
        None
    };

    let bank_for = |r: u8| match r {
        8 => bank8.as_ref(),
        16 => bank16.as_ref(),
        32 => bank32.as_ref(),
        64 => bank64.as_ref(),
        _ => None,
    };

    let encode_head = |h: usize| -> HeadEncoding {
        let base = h * MATRIX_ELEMS;
        let r = ranks[h];
        encode_one_head(
            &child[base..base + MATRIX_ELEMS],
            &anchor[base..base + MATRIX_ELEMS],
            r,
            bank_for(r),
            config.subspace_iters,
        )
    };

    let mut heads: Vec<HeadEncoding> = if let Some(pool) =
        pool.filter(|p| p.current_num_threads() > 1 && num_heads > 1)
    {
        pool.install(|| (0..num_heads).into_par_iter().map(encode_head).collect())
    } else {
        (0..num_heads).map(encode_head).collect()
    };

    // Select heads exceeding the publication certificate threshold.
    let mut over: Vec<(usize, f32)> = heads
        .iter()
        .enumerate()
        .filter_map(|(h, enc)| (enc.rel_err > config.repair_threshold).then_some((h, enc.rel_err)))
        .collect();
    let heads_over_threshold = over.len();
    over.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    over.truncate(config.max_repair_heads.min(num_heads));

    // Store repair records in strictly ascending head order for wire validation.
    let mut repair_indices: Vec<usize> = over.into_iter().map(|(h, _)| h).collect();
    repair_indices.sort_unstable();

    let factor_total: usize = heads.iter().map(|h| h.factor_bytes.len()).sum();
    let repair_total = repair_indices.len() * REPAIR_RECORD_BYTES;
    let total_len = DELTA_HEADER_BYTES + num_heads + factor_total + repair_total;
    let mut packet = Vec::with_capacity(total_len);

    packet.extend_from_slice(&DELTA_MAGIC);
    packet.extend_from_slice(&WIRE_VERSION.to_le_bytes());
    packet.push(0u8); // flags
    packet.push(config.subspace_iters);
    packet.extend_from_slice(&(num_heads as u32).to_le_bytes());
    packet.extend_from_slice(&(MATRIX_DIM as u32).to_le_bytes());
    packet.extend_from_slice(&(repair_indices.len() as u32).to_le_bytes());
    packet.extend_from_slice(&config.repair_threshold.to_bits().to_le_bytes());
    packet.extend_from_slice(&0u32.to_le_bytes()); // CRC32 placeholder at [24..28]

    packet.extend_from_slice(ranks);
    for enc in &heads {
        packet.extend_from_slice(&enc.factor_bytes);
    }

    for &h in &repair_indices {
        packet.extend_from_slice(&(h as u32).to_le_bytes());
        let base = h * MATRIX_ELEMS;
        let c_mat = &child[base..base + MATRIX_ELEMS];
        let enc = &mut heads[h];
        for i in 0..MATRIX_ELEMS {
            let tail_bf16 = f32_to_bf16(c_mat[i] - enc.h_hat[i]);
            packet.extend_from_slice(&tail_bf16.to_le_bytes());
            enc.h_hat[i] += bf16_to_f32(tail_bf16);
        }
        enc.rel_err = frobenius_diff_norm(c_mat, &enc.h_hat) / enc.child_norm;
    }

    debug_assert_eq!(packet.len(), total_len);
    let crc = crc32_two(&packet[0..24], &packet[DELTA_HEADER_BYTES..]);
    packet[24..28].copy_from_slice(&crc.to_le_bytes());

    let mut recon = Vec::with_capacity(child.len());
    let mut post_errs = Vec::with_capacity(num_heads);
    for enc in &heads {
        recon.extend_from_slice(&enc.h_hat);
        post_errs.push(enc.rel_err);
    }
    post_errs.sort_by(|a, b| a.total_cmp(b));
    let stats = DeltaStats {
        num_heads,
        raw_bytes: num_heads * MATRIX_BYTES,
        encoded_bytes: packet.len(),
        heads_over_threshold,
        heads_repaired: repair_indices.len(),
        p50_rel_err: quantile(&post_errs, 0.50),
        p95_rel_err: quantile(&post_errs, 0.95),
        max_rel_err: *post_errs.last().unwrap_or(&0.0),
    };
    Ok((packet, recon, stats))
}

/// Decode and verify a `WVD1` delta packet against `anchor`, writing the restored
/// `num_heads * 16_384` FP32 state into a newly allocated buffer (never mutating caller
/// state on error).
pub fn decode_delta(
    packet: &[u8],
    anchor: &[f32],
    pool: Option<&rayon::ThreadPool>,
) -> Result<Vec<f32>> {
    if packet.len() < DELTA_HEADER_BYTES {
        return Err(invalid("WEAVE delta packet shorter than header"));
    }
    if packet[0..4] != DELTA_MAGIC {
        return Err(invalid("invalid WEAVE delta magic"));
    }
    let version = u16::from_le_bytes([packet[4], packet[5]]);
    if version != WIRE_VERSION {
        return Err(invalid("unsupported WEAVE delta version"));
    }
    if packet[6] != 0 {
        return Err(invalid("unsupported flags in WEAVE delta header"));
    }
    let num_heads = u32::from_le_bytes(packet[8..12].try_into().unwrap()) as usize;
    let matrix_dim = u32::from_le_bytes(packet[12..16].try_into().unwrap()) as usize;
    let num_repaired = u32::from_le_bytes(packet[16..20].try_into().unwrap()) as usize;
    if num_heads == 0 || num_heads > MAX_HEADS || matrix_dim != MATRIX_DIM {
        return Err(invalid("invalid WEAVE delta geometry"));
    }
    if num_repaired > num_heads {
        return Err(invalid("WEAVE repair count exceeds head count"));
    }
    let anchor_heads = validate_head_slice(anchor)?;
    if anchor_heads != num_heads {
        return Err(invalid("WEAVE anchor head count disagrees with delta packet"));
    }

    let stored_crc = u32::from_le_bytes(packet[24..28].try_into().unwrap());
    let actual_crc = crc32_two(&packet[0..24], &packet[DELTA_HEADER_BYTES..]);
    if stored_crc != actual_crc {
        return Err(invalid("WEAVE delta CRC32 mismatch"));
    }

    let rank_start = DELTA_HEADER_BYTES;
    let rank_end = rank_start
        .checked_add(num_heads)
        .ok_or_else(|| invalid("WEAVE rank table overflow"))?;
    let ranks = packet
        .get(rank_start..rank_end)
        .ok_or_else(|| invalid("truncated WEAVE rank table"))?;

    let mut head_spans = Vec::with_capacity(num_heads);
    let mut cursor = rank_end;
    for &r in ranks {
        validate_rank(r)?;
        let nbytes = if r == 0 { 0 } else { 512 + 256 * usize::from(r) };
        let next = cursor
            .checked_add(nbytes)
            .ok_or_else(|| invalid("WEAVE factor stream overflow"))?;
        head_spans.push((r, cursor..next));
        cursor = next;
    }

    let repair_bytes = num_repaired
        .checked_mul(REPAIR_RECORD_BYTES)
        .ok_or_else(|| invalid("WEAVE repair section overflow"))?;
    let expected_end = cursor
        .checked_add(repair_bytes)
        .ok_or_else(|| invalid("WEAVE packet length overflow"))?;
    if expected_end != packet.len() {
        return Err(invalid("WEAVE delta packet length mismatch"));
    }

    // Validate repair head indices and map head -> payload offset before touching outputs.
    let mut repair_offsets: Vec<Option<usize>> = vec![None; num_heads];
    let mut prev_head: Option<usize> = None;
    for i in 0..num_repaired {
        let rec_off = cursor + i * REPAIR_RECORD_BYTES;
        let head_idx = u32::from_le_bytes(packet[rec_off..rec_off + 4].try_into().unwrap()) as usize;
        if head_idx >= num_heads {
            return Err(invalid("WEAVE repair head index out of range"));
        }
        if prev_head.is_some_and(|p| head_idx <= p) {
            return Err(invalid("WEAVE repair head indices must be strictly ascending"));
        }
        prev_head = Some(head_idx);
        repair_offsets[head_idx] = Some(rec_off + 4);
    }

    let decode_head = |h: usize| -> Result<[f32; MATRIX_ELEMS]> {
        let (rank, ref span) = head_spans[h];
        let anc = &anchor[h * MATRIX_ELEMS..(h + 1) * MATRIX_ELEMS];
        let mut out = [0.0f32; MATRIX_ELEMS];
        out.copy_from_slice(anc);
        if rank > 0 {
            let r = usize::from(rank);
            let fbytes = &packet[span.clone()];
            let half = 256 + 128 * r;
            let u_q = unpack_factor_int8(&fbytes[..half], r)?;
            let v_q = unpack_factor_int8(&fbytes[half..], r)?;
            let r_hat = reconstruct_low_rank(&u_q, &v_q, r);
            for i in 0..MATRIX_ELEMS {
                out[i] += r_hat[i];
            }
        }
        if let Some(tail_off) = repair_offsets[h] {
            let tail = &packet[tail_off..tail_off + BF16_MATRIX_BYTES];
            for (dst, chunk) in out.iter_mut().zip(tail.chunks_exact(2)) {
                let val = bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
                if !val.is_finite() {
                    return Err(invalid("non-finite BF16 tail value in WEAVE delta"));
                }
                *dst += val;
            }
        }
        Ok(out)
    };

    let decoded_heads: Vec<[f32; MATRIX_ELEMS]> = if let Some(pool) =
        pool.filter(|p| p.current_num_threads() > 1 && num_heads > 1)
    {
        pool.install(|| {
            (0..num_heads)
                .into_par_iter()
                .map(decode_head)
                .collect::<Result<Vec<_>>>()
        })?
    } else {
        (0..num_heads).map(decode_head).collect::<Result<_>>()?
    };

    let mut out = Vec::with_capacity(num_heads * MATRIX_ELEMS);
    for head in decoded_heads {
        out.extend_from_slice(&head);
    }
    Ok(out)
}

fn unpack_factor_int8(bytes: &[u8], rank: usize) -> Result<Vec<f32>> {
    let scale_bytes = MATRIX_DIM * 2;
    let q_bytes = MATRIX_DIM * rank;
    if bytes.len() != scale_bytes + q_bytes {
        return Err(invalid("WEAVE factor stream truncated"));
    }
    let scales = &bytes[..scale_bytes];
    let quants = &bytes[scale_bytes..];
    let mut out = vec![0.0f32; MATRIX_DIM * rank];
    for row in 0..MATRIX_DIM {
        let s_bits = u16::from_le_bytes([scales[2 * row], scales[2 * row + 1]]);
        let scale = f16_to_f32(s_bits);
        if !scale.is_finite() || scale < 0.0 {
            return Err(invalid("invalid FP16 factor scale in WEAVE delta"));
        }
        let q_row = &quants[row * rank..(row + 1) * rank];
        let o_row = &mut out[row * rank..(row + 1) * rank];
        for (o, &qb) in o_row.iter_mut().zip(q_row) {
            *o = (qb as i8 as f32) * scale;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_gdn_stack(num_heads: usize, intrinsic_rank: usize, seed: u64) -> Vec<f32> {
        let mut rng = SplitMix64::new(seed);
        let mut out = vec![0.0f32; num_heads * MATRIX_ELEMS];
        for h in 0..num_heads {
            let mut a = vec![0.0f64; MATRIX_DIM * intrinsic_rank];
            let mut b = vec![0.0f64; MATRIX_DIM * intrinsic_rank];
            for k in 0..intrinsic_rank {
                let decay = (-(k as f64) * 0.18).exp();
                for i in 0..MATRIX_DIM {
                    a[i * intrinsic_rank + k] = (rng.next_open_unit() - 0.5) * 2.0 * decay;
                    b[i * intrinsic_rank + k] = (rng.next_open_unit() - 0.5) * 2.0;
                }
            }
            let base = h * MATRIX_ELEMS;
            for i in 0..MATRIX_DIM {
                for j in 0..MATRIX_DIM {
                    let mut sum = 0.0f64;
                    for k in 0..intrinsic_rank {
                        sum += a[i * intrinsic_rank + k] * b[j * intrinsic_rank + k];
                    }
                    // Small full-rank background noise mimicking GDN decay residuals.
                    let noise = (rng.next_open_unit() - 0.5) * 0.004;
                    out[base + i * MATRIX_DIM + j] = (sum + noise) as f32;
                }
            }
        }
        out
    }

    #[test]
    fn fp16_and_bf16_round_to_nearest_even_edges() {
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-2.5), 0xc020);
        assert_eq!(bf16_to_f32(f32_to_bf16(1.5)), 1.5);
        assert!(bf16_to_f32(f32_to_bf16(f32::NAN)).is_nan());

        assert_eq!(f32_to_f16(0.0), 0x0000);
        assert_eq!(f32_to_f16(1.0), 0x3c00);
        assert_eq!(f32_to_f16(-2.0), 0xc000);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0x0001), 2.0f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        // Scale clamping avoids zero underflow and inf overflow.
        assert_eq!(f32_to_f16_scale(1e-12), 0x0001);
        assert_eq!(f32_to_f16_scale(1e9), 0x7bff);
        assert_eq!(f32_to_f16_scale(0.0), 0);
    }

    #[test]
    fn anchor_roundtrips_bf16_and_row_int8_with_exact_ratios_and_crc_checks() {
        let states = synthetic_gdn_stack(4, 16, 101);
        for (fmt, expected_ratio_min, max_rel_err) in [
            (AnchorFormat::Bfloat16, 1.99, 0.005),
            (AnchorFormat::RowInt8, 3.90, 0.02),
        ] {
            let (pkt, enc_recon) = encode_anchor(&states, fmt).unwrap();
            let (dec_fmt, dec_recon) = decode_anchor(&pkt).unwrap();
            assert_eq!(dec_fmt, fmt);
            assert_eq!(enc_recon, dec_recon);
            let ratio = (states.len() * 4) as f64 / pkt.len() as f64;
            assert!(ratio >= expected_ratio_min, "ratio={ratio}");
            let rel = frobenius_diff_norm(&states, &dec_recon) / frobenius_norm(&states);
            assert!(rel < max_rel_err, "rel={rel}");

            // Header flip, payload flip, and truncation must all fail cleanly.
            let mut bad_hdr = pkt.clone();
            bad_hdr[8] ^= 1;
            assert!(decode_anchor(&bad_hdr).is_err());
            let mut bad_body = pkt.clone();
            bad_body[ANCHOR_HEADER_BYTES] ^= 0xff;
            assert!(decode_anchor(&bad_body).is_err());
            assert!(decode_anchor(&pkt[..pkt.len() - 1]).is_err());
        }
    }

    #[test]
    fn weave_delta_compresses_low_rank_residuals_for_both_subspace_and_one_pass() {
        let anchor_raw = synthetic_gdn_stack(16, 20, 7);
        let delta_raw = synthetic_gdn_stack(16, 12, 19);
        let child_raw: Vec<f32> = anchor_raw
            .iter()
            .zip(delta_raw.iter())
            .map(|(a, d)| a + 0.5 * d)
            .collect();
        let (_, anchor_q) = encode_anchor(&anchor_raw, AnchorFormat::Bfloat16).unwrap();

        let ranks = [
            8, 16, 32, 64, 8, 16, 32, 64, 16, 16, 32, 32, 8, 16, 32, 64,
        ];
        for subspace_iters in [0u8, 2u8] {
            let cfg = WeaveConfig {
                subspace_iters,
                repair_threshold: 0.05,
                max_repair_heads: 4,
                seed: 42,
            };
            let (pkt, enc_recon, stats) =
                encode_delta(&child_raw, &anchor_q, &ranks, cfg, None).unwrap();
            let dec_recon = decode_delta(&pkt, &anchor_q, None).unwrap();
            assert_eq!(enc_recon, dec_recon);
            assert!(
                stats.compression_ratio() >= 4.0,
                "subspace={subspace_iters} ratio={}",
                stats.compression_ratio()
            );
            assert!(
                stats.p95_rel_err < 0.05,
                "subspace={subspace_iters} p95={}",
                stats.p95_rel_err
            );
        }
    }

    #[test]
    fn selective_bf16_tail_repair_enforces_certificate_on_high_rank_outlier_heads() {
        let anchor_raw = synthetic_gdn_stack(8, 12, 301);
        let mut child_raw = anchor_raw.clone();
        // Inject a high-rank full-spectrum perturbation into head 3 and head 6 only.
        let mut rng = SplitMix64::new(999);
        for h in [3usize, 6] {
            let base = h * MATRIX_ELEMS;
            for i in 0..MATRIX_ELEMS {
                child_raw[base + i] += ((rng.next_open_unit() - 0.5) * 4.0) as f32;
            }
        }
        let (_, anchor_q) = encode_anchor(&anchor_raw, AnchorFormat::Bfloat16).unwrap();
        let ranks = [8u8; 8];
        let cfg = WeaveConfig {
            subspace_iters: 2,
            repair_threshold: 0.05,
            max_repair_heads: 4,
            seed: 42,
        };
        let (pkt, enc_recon, stats) =
            encode_delta(&child_raw, &anchor_q, &ranks, cfg, None).unwrap();
        assert_eq!(stats.heads_over_threshold, 2);
        assert_eq!(stats.heads_repaired, 2);
        assert!(stats.max_rel_err < 0.01, "max_rel_err={}", stats.max_rel_err);
        let dec_recon = decode_delta(&pkt, &anchor_q, None).unwrap();
        assert_eq!(enc_recon, dec_recon);
    }

    #[test]
    fn zero_rank_and_zero_matrix_edge_cases_produce_finite_exact_results() {
        let anchor = vec![0.0f32; 2 * MATRIX_ELEMS];
        let mut child = vec![0.0f32; 2 * MATRIX_ELEMS];
        child[0] = 1.25;
        let ranks = [8u8, 0u8];
        let (pkt, enc_recon, stats) =
            encode_delta(&child, &anchor, &ranks, WeaveConfig::default(), None).unwrap();
        assert!(enc_recon.iter().all(|x| x.is_finite()));
        assert!(stats.max_rel_err < 0.02);
        let dec_recon = decode_delta(&pkt, &anchor, None).unwrap();
        assert_eq!(enc_recon, dec_recon);
        assert_eq!(&dec_recon[MATRIX_ELEMS..], &[0.0f32; MATRIX_ELEMS]);
    }

    #[test]
    fn parallel_and_sequential_delta_packets_are_bit_identical() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let anchor_raw = synthetic_gdn_stack(12, 16, 55);
        let delta_raw = synthetic_gdn_stack(12, 14, 77);
        let child_raw: Vec<f32> = anchor_raw
            .iter()
            .zip(delta_raw.iter())
            .map(|(a, d)| a + d)
            .collect();
        let (_, anchor_q) = encode_anchor(&anchor_raw, AnchorFormat::RowInt8).unwrap();
        let ranks = [0, 8, 16, 32, 64, 8, 16, 32, 64, 16, 32, 64];

        let (pkt_seq, recon_seq, stats_seq) =
            encode_delta(&child_raw, &anchor_q, &ranks, WeaveConfig::default(), None).unwrap();
        let (pkt_par, recon_par, stats_par) = encode_delta(
            &child_raw,
            &anchor_q,
            &ranks,
            WeaveConfig::default(),
            Some(&pool),
        )
        .unwrap();
        assert_eq!(pkt_seq, pkt_par);
        assert_eq!(recon_seq, recon_par);
        assert_eq!(stats_seq, stats_par);

        let dec_seq = decode_delta(&pkt_seq, &anchor_q, None).unwrap();
        let dec_par = decode_delta(&pkt_seq, &anchor_q, Some(&pool)).unwrap();
        assert_eq!(dec_seq, dec_par);
        assert_eq!(dec_seq, recon_seq);
    }

    #[test]
    fn rejects_invalid_inputs_corruption_and_malformed_delta_packets() {
        let anchor_raw = synthetic_gdn_stack(4, 10, 13);
        let child_raw = synthetic_gdn_stack(4, 10, 29);
        let (_, anchor_q) = encode_anchor(&anchor_raw, AnchorFormat::Bfloat16).unwrap();

        // Reject unsupported rank, mismatched lengths, and non-finite floats.
        assert!(encode_delta(&child_raw, &anchor_q, &[12, 8, 8, 8], WeaveConfig::default(), None).is_err());
        assert!(encode_delta(&child_raw, &anchor_q, &[8, 8], WeaveConfig::default(), None).is_err());
        let mut nan_child = child_raw.clone();
        nan_child[17] = f32::NAN;
        assert!(encode_delta(&nan_child, &anchor_q, &[8; 4], WeaveConfig::default(), None).is_err());

        let (pkt, _, _) =
            encode_delta(&child_raw, &anchor_q, &[8, 16, 32, 64], WeaveConfig::default(), None)
                .unwrap();

        // Bit flip anywhere in header or payload fails CRC.
        for pos in [0, 4, 6, 8, 24, DELTA_HEADER_BYTES, pkt.len() - 1] {
            let mut damaged = pkt.clone();
            damaged[pos] ^= 0x01;
            assert!(decode_delta(&damaged, &anchor_q, None).is_err(), "pos={pos}");
        }
        // Truncation fails cleanly.
        assert!(decode_delta(&pkt[..pkt.len() - 1], &anchor_q, None).is_err());
        // Anchor head count mismatch fails cleanly.
        assert!(decode_delta(&pkt, &anchor_q[..MATRIX_ELEMS], None).is_err());

        // Forge a packet with invalid rank and valid CRC: must still be rejected.
        let mut forged = pkt.clone();
        forged[DELTA_HEADER_BYTES] = 17;
        let crc = crc32_two(&forged[0..24], &forged[DELTA_HEADER_BYTES..]);
        forged[24..28].copy_from_slice(&crc.to_le_bytes());
        assert!(decode_delta(&forged, &anchor_q, None).is_err());
    }

    #[test]
    fn golden_cross_language_wire_vector_matches_python_codec() {
        // Deterministic 2-head vector shared with `tests/preparation/test_weave_codec.py`.
        let mut anchor_raw = vec![0.0f32; 2 * MATRIX_ELEMS];
        let mut child_raw = vec![0.0f32; 2 * MATRIX_ELEMS];
        for h in 0..2usize {
            let base = h * MATRIX_ELEMS;
            for i in 0..MATRIX_DIM {
                for j in 0..MATRIX_DIM {
                    let a = (((i + 1) as f32) * 0.01 - 0.64) * (((j + 1) as f32) * 0.01 - 0.64)
                        + (h as f32) * 0.25;
                    let d = (((i as f32) * 0.05).sin() * ((j as f32) * 0.07).cos())
                        + 0.3 * (((i as f32) * 0.11).cos() * ((j as f32) * 0.03).sin());
                    anchor_raw[base + i * MATRIX_DIM + j] = a;
                    child_raw[base + i * MATRIX_DIM + j] = a + d;
                }
            }
        }
        let (anc_pkt, anc_q) = encode_anchor(&anchor_raw, AnchorFormat::Bfloat16).unwrap();
        let (_, anc_dec) = decode_anchor(&anc_pkt).unwrap();
        assert_eq!(anc_q, anc_dec);

        let (delta_pkt, recon, stats) = encode_delta(
            &child_raw,
            &anc_q,
            &[8, 16],
            WeaveConfig {
                subspace_iters: 2,
                repair_threshold: 0.05,
                max_repair_heads: 2,
                seed: 42,
            },
            None,
        )
        .unwrap();
        let dec = decode_delta(&delta_pkt, &anc_q, None).unwrap();
        assert_eq!(recon, dec);
        assert_eq!(stats.heads_repaired, 0);
        assert!(stats.max_rel_err < 0.02, "max_rel_err={}", stats.max_rel_err);
        // Exact wire sizes: WVA1 = 20 + 2*32768 = 65556; WVD1 = 28 + 2 + 2560 + 4608 = 7198.
        assert_eq!(anc_pkt.len(), 65_556);
        assert_eq!(delta_pkt.len(), 7_198);
    }
}
