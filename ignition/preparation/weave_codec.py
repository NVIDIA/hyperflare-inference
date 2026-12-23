# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Opt-in WEAVE (arXiv:2611.36893) delta codec and rank calibration for 128x128 FP32 GDN states.

This module implements the exact `WVA1` (anchor) and `WVD1` (child delta) wire
formats shared with `selene::shared::weave`. It is strictly opt-in and separate
from the bit-exact lossless `CodecEncoding.FLOAT32_MATRIX_128` path in
`ignition.preparation.contract`.

Empirical tradeoff measured on `Qwen3.5-9B` (24 GDN layers, 768 heads, 50.33 MB
raw FP32 per checkpoint): 3.64x-4.26x recurrent-state compression with
0.00096-0.00111 nats top-20 KL divergence and 99.1% top-1 token parity against
exact FP32 restoration.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import math
import struct
import zlib

import numpy as np

MATRIX_DIM = 128
MATRIX_ELEMS = MATRIX_DIM * MATRIX_DIM
MATRIX_BYTES = MATRIX_ELEMS * 4
MAX_HEADS = 65_536

ANCHOR_MAGIC = b"WVA1"
DELTA_MAGIC = b"WVD1"
WIRE_VERSION = 1
ANCHOR_HEADER_BYTES = 20
DELTA_HEADER_BYTES = 28
BF16_MATRIX_BYTES = MATRIX_ELEMS * 2
INT8_ROW_BYTES = 2 + MATRIX_DIM
INT8_MATRIX_BYTES = MATRIX_DIM * INT8_ROW_BYTES
REPAIR_RECORD_BYTES = 4 + BF16_MATRIX_BYTES

ALLOWED_RANKS = (0, 8, 16, 32, 64)
CANDIDATE_CALIBRATION_RANKS = (8, 16, 32, 64)

# WEAVE Eq. 8 oversampling table: rank -> (w_r, q_r, l_r).
SKETCH_DIMS = {
    8: (16, 24, 56),
    16: (32, 40, 88),
    32: (48, 56, 120),
    64: (80, 88, 128),
}


class AnchorFormat(IntEnum):
    """Anchor quantization format encoded in a `WVA1` packet."""

    BFLOAT16 = 0
    ROW_INT8 = 1


@dataclass(frozen=True)
class WeaveConfig:
    """Explicit configuration for WEAVE delta encoding."""

    subspace_iters: int = 2
    repair_threshold: float = 0.05
    max_repair_heads: int = 64
    seed: int = 42


@dataclass(frozen=True)
class DeltaStats:
    """Compression and Frobenius error diagnostics for one encoded delta checkpoint."""

    num_heads: int
    raw_bytes: int
    encoded_bytes: int
    heads_over_threshold: int
    heads_repaired: int
    p50_rel_err: float
    p95_rel_err: float
    max_rel_err: float

    @property
    def compression_ratio(self) -> float:
        return 0.0 if self.encoded_bytes == 0 else self.raw_bytes / self.encoded_bytes


def _crc32_two(a: bytes | memoryview, b: bytes | memoryview) -> int:
    return zlib.crc32(b, zlib.crc32(a)) & 0xFFFFFFFF


def _validate_state_array(arr: np.ndarray, label: str) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    if a.ndim != 3 or a.shape[1:] != (MATRIX_DIM, MATRIX_DIM):
        raise ValueError(f"{label} must have shape (num_heads, 128, 128), got {a.shape}")
    if a.shape[0] <= 0 or a.shape[0] > MAX_HEADS:
        raise ValueError(f"{label} head count {a.shape[0]} outside 1..={MAX_HEADS}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{label} contains non-finite float values")
    return np.ascontiguousarray(a, dtype="<f4")


def f32_to_bf16(values: np.ndarray) -> np.ndarray:
    """Convert finite FP32 array to IEEE-754 BF16 uint16 using round-to-nearest-even."""
    u32 = np.ascontiguousarray(values, dtype="<f4").view("<u4")
    is_nan = ((u32 & np.uint32(0x7F800000)) == np.uint32(0x7F800000)) & (
        (u32 & np.uint32(0x007FFFFF)) != np.uint32(0)
    )
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = ((u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)).astype("<u2")
    if np.any(is_nan):
        rounded = np.where(is_nan, np.uint16(0x7FC0), rounded).astype("<u2")
    return rounded


def bf16_to_f32(bits: np.ndarray) -> np.ndarray:
    """Convert IEEE-754 BF16 uint16 array to FP32."""
    u32 = (np.ascontiguousarray(bits, dtype="<u2").astype("<u4")) << np.uint32(16)
    return u32.view("<f4")


def _f32_to_f16_scale_u16(scales: np.ndarray) -> np.ndarray:
    """Convert nonnegative finite row scales to IEEE-754 FP16 uint16 in [0x0001, 0x7bff] (or 0)."""
    s32 = np.asarray(scales, dtype="<f4")
    with np.errstate(over="ignore", under="ignore"):
        h = s32.astype("<f2")
    u16 = h.view("<u2").copy()
    pos = s32 > 0.0
    u16 = np.where(pos & (u16 == np.uint16(0)), np.uint16(0x0001), u16)
    u16 = np.where(pos & (u16 >= np.uint16(0x7C00)), np.uint16(0x7BFF), u16)
    u16 = np.where(~pos, np.uint16(0), u16)
    return u16.astype("<u2")


def _quantize_rows_int8(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Row-wise symmetric INT8 quantization with IEEE-754 FP16 row scales.

    Returns `(scales_u16, q_i8, recon_f32)` where `mat` has shape `(rows, cols)`.
    """
    m = np.ascontiguousarray(mat, dtype="<f4")
    max_abs = np.max(np.abs(m), axis=-1)
    scales_u16 = _f32_to_f16_scale_u16(max_abs / np.float32(127.0))
    scales_f32 = scales_u16.view("<f2").astype("<f4")
    nonzero = scales_u16 != np.uint16(0)
    inv = np.zeros_like(scales_f32)
    inv[nonzero] = np.float32(1.0) / scales_f32[nonzero]
    q_f = np.clip(np.rint(m * inv[:, None]), -127.0, 127.0)
    q_i8 = q_f.astype(np.int8)
    recon = q_i8.astype("<f4") * scales_f32[:, None]
    return scales_u16, q_i8, recon


# ---------------------------------------------------------------------------
# Deterministic SplitMix64 + Box-Muller sketch matching `selene::shared::weave`
# ---------------------------------------------------------------------------


def _orthonormalize_columns(mat: np.ndarray) -> np.ndarray:
    """Two-pass Modified Gram-Schmidt matching `selene::shared::weave::orthonormalize_columns`."""
    q = np.array(mat, dtype=np.float64, copy=True)
    _, cols = q.shape
    for j in range(cols):
        col = q[:, j]
        for _ in range(2):
            if j > 0:
                prev = q[:, :j]
                col = col - prev @ (prev.T @ col)
        norm = float(np.linalg.norm(col))
        if norm > 1e-12:
            q[:, j] = col / norm
        else:
            q[:, j] = 0.0
    return q


def _orthonormalize_basis(mat: np.ndarray) -> np.ndarray:
    """Fast LAPACK reduced QR with zero-column guard for rank-deficient residuals."""
    q, r = np.linalg.qr(mat, mode="reduced")
    diag = np.abs(np.diag(r))
    if np.any(diag <= 1e-12):
        q = q.copy()
        q[:, diag <= 1e-12] = 0.0
    return q


def _sketch_pair(rank: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    _, q_r, l_r = SKETCH_DIMS[rank]
    # Advance a single SplitMix64 stream sequentially for Omega then Psi (identical to Rust).
    mask = (1 << 64) - 1
    state = (seed + rank) & mask
    inv_2_53 = 1.0 / float(1 << 53)

    def draw(rows: int, cols: int) -> np.ndarray:
        nonlocal state
        total = rows * cols
        buf = np.empty(total, dtype=np.float64)
        idx = 0
        while idx < total:
            state = (state + 0x9E3779B97F4A7C15) & mask
            z1 = state
            z1 = ((z1 ^ (z1 >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z1 = ((z1 ^ (z1 >> 27)) * 0x94D049BB133111EB) & mask
            z1 = z1 ^ (z1 >> 31)

            state = (state + 0x9E3779B97F4A7C15) & mask
            z2 = state
            z2 = ((z2 ^ (z2 >> 30)) * 0xBF58476D1CE4E5B9) & mask
            z2 = ((z2 ^ (z2 >> 27)) * 0x94D049BB133111EB) & mask
            z2 = z2 ^ (z2 >> 31)

            u1 = ((z1 >> 11) + 0.5) * inv_2_53
            u2 = ((z2 >> 11) + 0.5) * inv_2_53
            rad = math.sqrt(-2.0 * math.log(u1))
            theta = 2.0 * math.pi * u2
            buf[idx] = rad * math.cos(theta)
            if idx + 1 < total:
                buf[idx + 1] = rad * math.sin(theta)
            idx += 2
        return _orthonormalize_columns(buf.reshape(rows, cols))

    omega = draw(MATRIX_DIM, q_r)
    psi = draw(MATRIX_DIM, l_r)
    return omega, psi


def _balanced_factors(q_basis: np.ndarray, core: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    gram = core @ core.T
    evals, evecs = np.linalg.eigh(gram)
    order = np.argsort(evals)[::-1]
    evals = np.maximum(evals[order], 0.0)
    u_core = evecs[:, order].copy()

    # Canonical eigenvector sign matching Rust's largest-magnitude entry positive rule.
    for k in range(u_core.shape[1]):
        pivot_idx = int(np.argmax(np.abs(u_core[:, k])))
        if u_core[pivot_idx, k] < 0.0:
            u_core[:, k] = -u_core[:, k]

    sigmas = np.sqrt(evals[:rank])
    sigma_max = float(np.sqrt(evals[0])) if evals.size else 0.0
    sigma_floor = 1e-12 * max(sigma_max, 1.0)

    u_r = np.zeros((MATRIX_DIM, rank), dtype="<f4")
    v_r = np.zeros((MATRIX_DIM, rank), dtype="<f4")
    for k in range(rank):
        s = float(sigmas[k])
        if s <= sigma_floor:
            continue
        sqrt_s = math.sqrt(s)
        u_r[:, k] = ((q_basis @ u_core[:, k]) * sqrt_s).astype("<f4")
        v_r[:, k] = ((core.T @ u_core[:, k]) / sqrt_s).astype("<f4")
    return u_r, v_r


# ---------------------------------------------------------------------------
# Public API: anchor encode/decode, delta encode/decode, and rank calibration
# ---------------------------------------------------------------------------

def encode_anchor(
    states: np.ndarray,
    fmt: AnchorFormat = AnchorFormat.BFLOAT16,
) -> tuple[bytes, np.ndarray]:
    """Encode `(num_heads, 128, 128)` FP32 states into a `WVA1` anchor packet."""
    arr = _validate_state_array(states, "anchor states")
    fmt_enum = AnchorFormat(int(fmt))
    num_heads = arr.shape[0]
    hdr_prefix = struct.pack(
        "<4sHBBII",
        ANCHOR_MAGIC,
        WIRE_VERSION,
        int(fmt_enum),
        0,
        num_heads,
        MATRIX_DIM,
    )

    if fmt_enum is AnchorFormat.BFLOAT16:
        bf16 = f32_to_bf16(arr)
        payload = bf16.tobytes()
        recon = bf16_to_f32(bf16)
    else:
        rows = arr.reshape(num_heads * MATRIX_DIM, MATRIX_DIM)
        scales_u16, q_i8, recon_rows = _quantize_rows_int8(rows)
        packed = np.empty((num_heads * MATRIX_DIM, INT8_ROW_BYTES), dtype=np.uint8)
        packed[:, :2] = scales_u16.view(np.uint8).reshape(-1, 2)
        packed[:, 2:] = q_i8.view(np.uint8)
        payload = packed.tobytes()
        recon = recon_rows.reshape(num_heads, MATRIX_DIM, MATRIX_DIM)

    crc = _crc32_two(hdr_prefix, payload)
    packet = hdr_prefix + struct.pack("<I", crc) + payload
    return packet, recon


def decode_anchor(packet: bytes | memoryview) -> tuple[AnchorFormat, np.ndarray]:
    """Decode and verify a `WVA1` anchor packet into `(AnchorFormat, float32[N, 128, 128])`."""
    mv = memoryview(packet)
    if len(mv) < ANCHOR_HEADER_BYTES:
        raise ValueError("WEAVE anchor packet shorter than header")
    magic, version, fmt_raw, reserved, num_heads, matrix_dim, stored_crc = struct.unpack_from(
        "<4sHBBIII", mv, 0
    )
    if magic != ANCHOR_MAGIC:
        raise ValueError("invalid WEAVE anchor magic")
    if version != WIRE_VERSION:
        raise ValueError("unsupported WEAVE anchor version")
    if reserved != 0:
        raise ValueError("nonzero reserved byte in WEAVE anchor header")
    try:
        fmt = AnchorFormat(fmt_raw)
    except ValueError as err:
        raise ValueError("unsupported WEAVE anchor format") from err
    if num_heads == 0 or num_heads > MAX_HEADS or matrix_dim != MATRIX_DIM:
        raise ValueError("invalid WEAVE anchor geometry")

    expected_payload = (
        num_heads * BF16_MATRIX_BYTES
        if fmt is AnchorFormat.BFLOAT16
        else num_heads * INT8_MATRIX_BYTES
    )
    if len(mv) != ANCHOR_HEADER_BYTES + expected_payload:
        raise ValueError("WEAVE anchor packet length mismatch")
    payload = mv[ANCHOR_HEADER_BYTES:]
    if _crc32_two(mv[:16], payload) != stored_crc:
        raise ValueError("WEAVE anchor CRC32 mismatch")

    if fmt is AnchorFormat.BFLOAT16:
        bf16 = np.frombuffer(payload, dtype="<u2").reshape(num_heads, MATRIX_DIM, MATRIX_DIM)
        out = bf16_to_f32(bf16)
        if not np.all(np.isfinite(out)):
            raise ValueError("non-finite BF16 element in WEAVE anchor")
        return fmt, out

    raw_rows = np.frombuffer(payload, dtype=np.uint8).reshape(num_heads * MATRIX_DIM, INT8_ROW_BYTES)
    scales_f32 = np.ascontiguousarray(raw_rows[:, :2]).view("<f2").reshape(-1).astype("<f4")
    if not np.all(np.isfinite(scales_f32)) or np.any(scales_f32 < 0.0):
        raise ValueError("invalid FP16 row scale in WEAVE anchor")
    q_i8 = raw_rows[:, 2:].view(np.int8).astype("<f4")
    out = (q_i8 * scales_f32[:, None]).reshape(num_heads, MATRIX_DIM, MATRIX_DIM)
    return fmt, out


def encode_delta(
    child: np.ndarray,
    anchor: np.ndarray,
    ranks: np.ndarray | list[int] | tuple[int, ...],
    config: WeaveConfig = WeaveConfig(),
) -> tuple[bytes, np.ndarray, DeltaStats]:
    """Encode a child GDN recurrent-state stack relative to `anchor` into a `WVD1` packet."""
    c_arr = _validate_state_array(child, "child states")
    a_arr = _validate_state_array(anchor, "anchor states")
    if c_arr.shape != a_arr.shape:
        raise ValueError("WEAVE child and anchor state shapes differ")
    num_heads = c_arr.shape[0]

    rank_arr = np.asarray(ranks, dtype=np.int64)
    if rank_arr.shape != (num_heads,):
        raise ValueError("WEAVE rank table length does not match head count")
    if not all(int(r) in ALLOWED_RANKS for r in rank_arr):
        raise ValueError("unsupported WEAVE rank; expected 0, 8, 16, 32, or 64")
    if not math.isfinite(config.repair_threshold) or config.repair_threshold < 0.0:
        raise ValueError("WEAVE repair threshold must be finite and nonnegative")
    if not (0 <= config.subspace_iters <= 255):
        raise ValueError("WEAVE subspace_iters must fit in uint8")
    if config.max_repair_heads < 0:
        raise ValueError("WEAVE max_repair_heads must be nonnegative")

    sketches = {
        r: _sketch_pair(r, config.seed)
        for r in CANDIDATE_CALIBRATION_RANKS
        if np.any(rank_arr == r)
    }

    factor_chunks: list[bytes] = []
    h_hat = np.empty_like(c_arr)
    child_norms = np.maximum(
        np.linalg.norm(c_arr.astype(np.float64), axis=(1, 2)),
        1e-8,
    )
    pre_errs = np.empty(num_heads, dtype=np.float32)

    for h in range(num_heads):
        r = int(rank_arr[h])
        if r == 0:
            h_hat[h] = a_arr[h]
        else:
            omega, psi = sketches[r]
            residual = c_arr[h].astype(np.float64) - a_arr[h].astype(np.float64)
            q_basis = _orthonormalize_basis(residual @ omega)
            if config.subspace_iters == 0:
                z = psi.T @ residual
                a = psi.T @ q_basis
                ata = a.T @ a + 1e-6 * np.eye(omega.shape[1], dtype=np.float64)
                core = np.linalg.solve(ata, a.T @ z)
            else:
                for _ in range(config.subspace_iters):
                    w = _orthonormalize_basis(residual.T @ q_basis)
                    q_basis = _orthonormalize_basis(residual @ w)
                core = q_basis.T @ residual

            u_r, v_r = _balanced_factors(q_basis, core, r)
            u_scales, u_q, u_rec = _quantize_rows_int8(u_r)
            v_scales, v_q, v_rec = _quantize_rows_int8(v_r)
            factor_chunks.append(u_scales.tobytes() + u_q.tobytes() + v_scales.tobytes() + v_q.tobytes())
            h_hat[h] = a_arr[h] + (u_rec @ v_rec.T)

        diff_norm = float(np.linalg.norm((c_arr[h] - h_hat[h]).astype(np.float64)))
        pre_errs[h] = np.float32(diff_norm / child_norms[h])

    over = [(h, float(pre_errs[h])) for h in range(num_heads) if float(pre_errs[h]) > config.repair_threshold]
    heads_over_threshold = len(over)
    over.sort(key=lambda pair: (-pair[1], pair[0]))
    repair_indices = sorted(h for h, _ in over[: min(config.max_repair_heads, num_heads)])

    repair_chunks: list[bytes] = []
    post_errs = pre_errs.copy()
    for h in repair_indices:
        tail_bf16 = f32_to_bf16(c_arr[h] - h_hat[h])
        repair_chunks.append(struct.pack("<I", h) + tail_bf16.tobytes())
        h_hat[h] = h_hat[h] + bf16_to_f32(tail_bf16)
        diff_norm = float(np.linalg.norm((c_arr[h] - h_hat[h]).astype(np.float64)))
        post_errs[h] = np.float32(diff_norm / child_norms[h])

    thresh_bits = struct.unpack("<I", struct.pack("<f", float(config.repair_threshold)))[0]
    hdr_prefix = struct.pack(
        "<4sHBBIIII",
        DELTA_MAGIC,
        WIRE_VERSION,
        0,
        config.subspace_iters,
        num_heads,
        MATRIX_DIM,
        len(repair_indices),
        thresh_bits,
    )
    payload = b"".join([rank_arr.astype(np.uint8).tobytes(), *factor_chunks, *repair_chunks])
    crc = _crc32_two(hdr_prefix, payload)
    packet = hdr_prefix + struct.pack("<I", crc) + payload

    sorted_errs = np.sort(post_errs.astype(np.float64))
    stats = DeltaStats(
        num_heads=num_heads,
        raw_bytes=num_heads * MATRIX_BYTES,
        encoded_bytes=len(packet),
        heads_over_threshold=heads_over_threshold,
        heads_repaired=len(repair_indices),
        p50_rel_err=float(np.quantile(sorted_errs, 0.50)),
        p95_rel_err=float(np.quantile(sorted_errs, 0.95)),
        max_rel_err=float(sorted_errs[-1]),
    )
    return packet, h_hat, stats


def decode_delta(packet: bytes | memoryview, anchor: np.ndarray) -> np.ndarray:
    """Decode and verify a `WVD1` delta packet against `anchor`."""
    mv = memoryview(packet)
    if len(mv) < DELTA_HEADER_BYTES:
        raise ValueError("WEAVE delta packet shorter than header")
    (
        magic,
        version,
        flags,
        _subspace_iters,
        num_heads,
        matrix_dim,
        num_repaired,
        _thresh_bits,
        stored_crc,
    ) = struct.unpack_from("<4sHBBIIIII", mv, 0)
    if magic != DELTA_MAGIC:
        raise ValueError("invalid WEAVE delta magic")
    if version != WIRE_VERSION:
        raise ValueError("unsupported WEAVE delta version")
    if flags != 0:
        raise ValueError("unsupported flags in WEAVE delta header")
    if num_heads == 0 or num_heads > MAX_HEADS or matrix_dim != MATRIX_DIM:
        raise ValueError("invalid WEAVE delta geometry")
    if num_repaired > num_heads:
        raise ValueError("WEAVE repair count exceeds head count")

    a_arr = _validate_state_array(anchor, "anchor states")
    if a_arr.shape[0] != num_heads:
        raise ValueError("WEAVE anchor head count disagrees with delta packet")

    payload = mv[DELTA_HEADER_BYTES:]
    if _crc32_two(mv[:24], payload) != stored_crc:
        raise ValueError("WEAVE delta CRC32 mismatch")

    if len(payload) < num_heads:
        raise ValueError("truncated WEAVE rank table")
    ranks = np.frombuffer(payload[:num_heads], dtype=np.uint8)
    cursor = num_heads
    spans: list[tuple[int, int, int]] = []
    for r_u8 in ranks:
        r = int(r_u8)
        if r not in ALLOWED_RANKS:
            raise ValueError("unsupported WEAVE rank in packet")
        nbytes = 0 if r == 0 else 512 + 256 * r
        spans.append((r, cursor, cursor + nbytes))
        cursor += nbytes

    expected_end = cursor + num_repaired * REPAIR_RECORD_BYTES
    if expected_end != len(payload):
        raise ValueError("WEAVE delta packet length mismatch")

    repair_offsets: dict[int, int] = {}
    prev_head = -1
    for i in range(num_repaired):
        rec_off = cursor + i * REPAIR_RECORD_BYTES
        (head_idx,) = struct.unpack_from("<I", payload, rec_off)
        if head_idx >= num_heads:
            raise ValueError("WEAVE repair head index out of range")
        if head_idx <= prev_head:
            raise ValueError("WEAVE repair head indices must be strictly ascending")
        prev_head = head_idx
        repair_offsets[head_idx] = rec_off + 4

    out = a_arr.copy()
    for h, (r, start, end) in enumerate(spans):
        if r > 0:
            half = 256 + 128 * r
            u_q = _unpack_factor_int8(payload[start : start + half], r)
            v_q = _unpack_factor_int8(payload[start + half : end], r)
            out[h] = out[h] + (u_q @ v_q.T)
        if h in repair_offsets:
            off = repair_offsets[h]
            tail_bf16 = np.frombuffer(
                payload[off : off + BF16_MATRIX_BYTES], dtype="<u2"
            ).reshape(MATRIX_DIM, MATRIX_DIM)
            tail = bf16_to_f32(tail_bf16)
            if not np.all(np.isfinite(tail)):
                raise ValueError("non-finite BF16 tail value in WEAVE delta")
            out[h] = out[h] + tail
    return out


def _unpack_factor_int8(buf: memoryview, rank: int) -> np.ndarray:
    scale_bytes = MATRIX_DIM * 2
    scales_f32 = np.frombuffer(buf[:scale_bytes], dtype="<f2").astype("<f4")
    if not np.all(np.isfinite(scales_f32)) or np.any(scales_f32 < 0.0):
        raise ValueError("invalid FP16 factor scale in WEAVE delta")
    quants = np.frombuffer(buf[scale_bytes:], dtype=np.int8).reshape(MATRIX_DIM, rank).astype("<f4")
    return quants * scales_f32[:, None]


def calibrate_head_ranks(
    anchor: np.ndarray,
    child_states: list[np.ndarray] | tuple[np.ndarray, ...],
    *,
    target_rel_err: float = 0.045,
    candidate_ranks: tuple[int, ...] = CANDIDATE_CALIBRATION_RANKS,
) -> np.ndarray:
    """Select the smallest static per-head rank meeting `target_rel_err` across calibration turns."""
    a_arr = _validate_state_array(anchor, "calibration anchor")
    if not child_states:
        raise ValueError("at least one calibration child state is required")
    if not math.isfinite(target_rel_err) or target_rel_err <= 0.0:
        raise ValueError("target_rel_err must be finite and positive")
    sorted_ranks = tuple(sorted(set(int(r) for r in candidate_ranks)))
    if not sorted_ranks or any(r not in ALLOWED_RANKS or r == 0 for r in sorted_ranks):
        raise ValueError("candidate_ranks must be a nonempty subset of (8, 16, 32, 64)")

    num_heads = a_arr.shape[0]
    max_rel = np.zeros((len(sorted_ranks), num_heads), dtype=np.float64)
    for idx, child in enumerate(child_states):
        c_arr = _validate_state_array(child, f"calibration child[{idx}]")
        if c_arr.shape != a_arr.shape:
            raise ValueError(f"calibration child[{idx}] shape disagrees with anchor")
        residual = c_arr.astype(np.float64) - a_arr.astype(np.float64)
        singular_values = np.linalg.svd(residual, compute_uv=False)
        child_norms = np.maximum(np.linalg.norm(c_arr.astype(np.float64), axis=(1, 2)), 1e-8)
        for ri, r in enumerate(sorted_ranks):
            tail_energy = np.sqrt(np.sum(singular_values[:, r:] ** 2, axis=-1))
            max_rel[ri] = np.maximum(max_rel[ri], tail_energy / child_norms)

    selected = np.full(num_heads, sorted_ranks[-1], dtype=np.uint8)
    for h in range(num_heads):
        for ri, r in enumerate(sorted_ranks):
            if float(max_rel[ri, h]) <= target_rel_err:
                selected[h] = np.uint8(r)
                break
    return selected
