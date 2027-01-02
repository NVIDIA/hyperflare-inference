# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

import struct
import unittest
import zlib

import numpy as np

from ignition.preparation import weave_codec as wc


def _synthetic_gdn_stack(num_heads: int, intrinsic_rank: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    decay = np.exp(-0.18 * np.arange(intrinsic_rank, dtype=np.float64))
    out = np.empty((num_heads, wc.MATRIX_DIM, wc.MATRIX_DIM), dtype=np.float32)
    for h in range(num_heads):
        a = rng.uniform(-1.0, 1.0, size=(wc.MATRIX_DIM, intrinsic_rank)) * decay[None, :]
        b = rng.uniform(-1.0, 1.0, size=(wc.MATRIX_DIM, intrinsic_rank))
        noise = rng.uniform(-0.002, 0.002, size=(wc.MATRIX_DIM, wc.MATRIX_DIM))
        out[h] = (a @ b.T + noise).astype(np.float32)
    return out


def _golden_two_head_inputs() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 2-head vector matching `selene::shared::weave::tests`."""
    idx = np.arange(wc.MATRIX_DIM, dtype=np.float32)
    i = idx[:, None]
    j = idx[None, :]
    d = np.sin(i * np.float32(0.05)) * np.cos(j * np.float32(0.07)) + np.float32(0.3) * (
        np.cos(i * np.float32(0.11)) * np.sin(j * np.float32(0.03))
    )
    anchor = np.empty((2, wc.MATRIX_DIM, wc.MATRIX_DIM), dtype=np.float32)
    child = np.empty((2, wc.MATRIX_DIM, wc.MATRIX_DIM), dtype=np.float32)
    for h in range(2):
        a = ((i + np.float32(1.0)) * np.float32(0.01) - np.float32(0.64)) * (
            (j + np.float32(1.0)) * np.float32(0.01) - np.float32(0.64)
        ) + np.float32(h * 0.25)
        anchor[h] = a
        child[h] = a + d
    return anchor, child


class WeaveCodecTest(unittest.TestCase):
    def test_anchor_roundtrips_bf16_and_row_int8_with_crc_rejection(self):
        states = _synthetic_gdn_stack(4, 16, seed=101)
        for fmt, min_ratio, max_rel_err in (
            (wc.AnchorFormat.BFLOAT16, 1.99, 0.005),
            (wc.AnchorFormat.ROW_INT8, 3.90, 0.02),
        ):
            pkt, enc_recon = wc.encode_anchor(states, fmt)
            dec_fmt, dec_recon = wc.decode_anchor(pkt)
            self.assertEqual(dec_fmt, fmt)
            np.testing.assert_array_equal(enc_recon, dec_recon)
            ratio = (states.size * 4) / len(pkt)
            self.assertGreaterEqual(ratio, min_ratio)
            rel_err = np.linalg.norm(states - dec_recon) / np.linalg.norm(states)
            self.assertLess(rel_err, max_rel_err)

            bad_hdr = bytearray(pkt)
            bad_hdr[8] ^= 1
            with self.assertRaisesRegex(ValueError, "CRC32|length"):
                wc.decode_anchor(bytes(bad_hdr))

            bad_body = bytearray(pkt)
            bad_body[wc.ANCHOR_HEADER_BYTES] ^= 0xFF
            with self.assertRaisesRegex(ValueError, "CRC32"):
                wc.decode_anchor(bytes(bad_body))

            with self.assertRaisesRegex(ValueError, "length"):
                wc.decode_anchor(pkt[:-1])

    def test_delta_compresses_low_rank_residuals_for_subspace_and_one_pass(self):
        anchor_raw = _synthetic_gdn_stack(16, 20, seed=7)
        delta_raw = _synthetic_gdn_stack(16, 12, seed=19)
        child_raw = anchor_raw + np.float32(0.5) * delta_raw
        _, anchor_q = wc.encode_anchor(anchor_raw, wc.AnchorFormat.BFLOAT16)

        ranks = [8, 16, 32, 64, 8, 16, 32, 64, 16, 16, 32, 32, 8, 16, 32, 64]
        for subspace_iters in (0, 2):
            cfg = wc.WeaveConfig(
                subspace_iters=subspace_iters,
                repair_threshold=0.05,
                max_repair_heads=4,
                seed=42,
            )
            pkt, enc_recon, stats = wc.encode_delta(child_raw, anchor_q, ranks, cfg)
            dec_recon = wc.decode_delta(pkt, anchor_q)
            np.testing.assert_allclose(dec_recon, enc_recon, atol=1e-6, rtol=1e-6)
            self.assertGreaterEqual(stats.compression_ratio, 4.0)
            self.assertLess(stats.p95_rel_err, 0.05)

    def test_selective_bf16_tail_repair_enforces_certificate(self):
        anchor_raw = _synthetic_gdn_stack(8, 12, seed=301)
        child_raw = anchor_raw.copy()
        rng = np.random.default_rng(999)
        child_raw[3] += rng.uniform(-2.0, 2.0, size=(128, 128)).astype(np.float32)
        child_raw[6] += rng.uniform(-2.0, 2.0, size=(128, 128)).astype(np.float32)
        _, anchor_q = wc.encode_anchor(anchor_raw, wc.AnchorFormat.BFLOAT16)

        cfg = wc.WeaveConfig(subspace_iters=2, repair_threshold=0.05, max_repair_heads=4, seed=42)
        pkt, enc_recon, stats = wc.encode_delta(child_raw, anchor_q, [8] * 8, cfg)
        self.assertEqual(stats.heads_over_threshold, 2)
        self.assertEqual(stats.heads_repaired, 2)
        self.assertLess(stats.max_rel_err, 0.01)
        dec_recon = wc.decode_delta(pkt, anchor_q)
        np.testing.assert_allclose(dec_recon, enc_recon, atol=1e-6, rtol=1e-6)

    def test_calibrate_head_ranks_assigns_minimal_rank_per_head(self):
        anchor_raw = _synthetic_gdn_stack(8, 12, seed=11)
        _, anchor_q = wc.encode_anchor(anchor_raw, wc.AnchorFormat.BFLOAT16)
        child = anchor_q.copy()
        rng = np.random.default_rng(22)
        for h, true_rank in enumerate((4, 6, 12, 14, 24, 28, 48, 80)):
            u = rng.normal(size=(128, true_rank))
            v = rng.normal(size=(128, true_rank))
            child[h] += (0.2 * (u @ v.T)).astype(np.float32)

        ranks = wc.calibrate_head_ranks(anchor_q, [child], target_rel_err=0.045)
        self.assertEqual(ranks.dtype, np.uint8)
        self.assertEqual(ranks.shape, (8,))
        self.assertEqual(int(ranks[0]), 8)
        self.assertEqual(int(ranks[1]), 8)
        self.assertEqual(int(ranks[2]), 16)
        self.assertEqual(int(ranks[4]), 32)
        self.assertEqual(int(ranks[6]), 64)
        self.assertEqual(int(ranks[7]), 64)

    def test_zero_rank_and_zero_matrices_stay_finite(self):
        anchor = np.zeros((2, 128, 128), dtype=np.float32)
        child = np.zeros((2, 128, 128), dtype=np.float32)
        child[0, 0, 0] = 1.25
        pkt, enc_recon, stats = wc.encode_delta(child, anchor, [8, 0])
        self.assertTrue(np.all(np.isfinite(enc_recon)))
        self.assertLess(stats.max_rel_err, 0.02)
        dec = wc.decode_delta(pkt, anchor)
        np.testing.assert_allclose(dec, enc_recon, atol=1e-6)
        np.testing.assert_array_equal(dec[1], np.zeros((128, 128), dtype=np.float32))

    def test_rejects_malformed_inputs_and_forged_packets(self):
        anchor, child = _golden_two_head_inputs()
        _, anchor_q = wc.encode_anchor(anchor, wc.AnchorFormat.BFLOAT16)
        with self.assertRaisesRegex(ValueError, "unsupported WEAVE rank"):
            wc.encode_delta(child, anchor_q, [12, 8])
        with self.assertRaisesRegex(ValueError, "non-finite"):
            bad = child.copy()
            bad[0, 0, 0] = np.nan
            wc.encode_delta(bad, anchor_q, [8, 16])

        pkt, _, _ = wc.encode_delta(child, anchor_q, [8, 16])
        for pos in (0, 4, 6, 8, 24, wc.DELTA_HEADER_BYTES, len(pkt) - 1):
            damaged = bytearray(pkt)
            damaged[pos] ^= 1
            with self.assertRaises(ValueError):
                wc.decode_delta(bytes(damaged), anchor_q)

        # Forged valid-CRC packet with unsupported rank must still fail cleanly.
        forged = bytearray(pkt)
        forged[wc.DELTA_HEADER_BYTES] = 17
        crc = zlib.crc32(forged[wc.DELTA_HEADER_BYTES :], zlib.crc32(forged[:24])) & 0xFFFFFFFF
        struct.pack_into("<I", forged, 24, crc)
        with self.assertRaisesRegex(ValueError, "unsupported WEAVE rank"):
            wc.decode_delta(bytes(forged), anchor_q)

    def test_golden_two_head_wire_sizes_and_accuracy(self):
        anchor, child = _golden_two_head_inputs()
        anc_pkt, anc_q = wc.encode_anchor(anchor, wc.AnchorFormat.BFLOAT16)
        delta_pkt, recon, stats = wc.encode_delta(
            child,
            anc_q,
            [8, 16],
            wc.WeaveConfig(subspace_iters=2, repair_threshold=0.05, max_repair_heads=2, seed=42),
        )
        self.assertEqual(len(anc_pkt), 65_556)
        self.assertEqual(len(delta_pkt), 7_198)
        self.assertEqual(stats.heads_repaired, 0)
        self.assertLess(stats.max_rel_err, 0.02)
        dec = wc.decode_delta(delta_pkt, anc_q)
        np.testing.assert_allclose(dec, recon, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
