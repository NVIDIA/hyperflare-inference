# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the coupled PrefixCache + HostStore discrete-event simulator."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from .cache import EvictionPolicy
from .model import HostOffloadConfig, ModelGeometry
from .simulator import HostPolicy, run_simulation
from .workloads import RequestSpec, Scenario


def _geom(vram_pages: int = 32, c_quad: float = 0.0) -> ModelGeometry:
    return ModelGeometry(
        name="test_geom",
        page_tokens=64,
        vram_pages=vram_pages,
        snapshot_capacity=64,
        snapshot_backing_pages=0,
        bytes_per_page=1024,
        bytes_per_snapshot=1024,
        c_lin_ns_per_tok=1_000_000.0,
        c_quad_ns_per_tok2=c_quad,
    )


class TestHostSimulatorParity(unittest.TestCase):
    def test_gpu_admission_hit_credits_host_copy_under_pressure(self) -> None:
        # With c_quad > 0, session 2 (192 tok, 4 KiB) has STRICTLY HIGHER unboosted
        # prefill density than session 1 (128 tok, 3 KiB):
        #   session 1 unboosted: (128e6 + 0.5*2e4*128^2) / 3072 = 95,052 ns/B
        #   session 2 unboosted: (192e6 + 0.5*2e4*192^2) / 4096 = 136,875 ns/B
        #   session 1 4x boosted: 380,208 ns/B > 136,875 ns/B!
        # So recency refresh alone CANNOT save session 1 under HOST_GDSF; only the
        # 4x GDSF reuse multiplier granted by session 1's GPU admission hit saves it!
        geom = _geom(vram_pages=6, c_quad=20_000.0)
        # Host RAM fits session 1 (3 KiB) + session 2 (4 KiB) = 7 KiB; session 3 (3 KiB)
        # forces eviction of one entry.
        offload = HostOffloadConfig(
            enabled=True,
            ram_bytes=7 * 1024,
            d2h_bytes_per_sec=1e9,
            h2d_bytes_per_sec=1e9,
            max_pinned_copyout_fraction=1.0,
        )
        scenario = Scenario(
            name="gpu_hit_credits_host",
            description="GPU hit credits host GDSF 4x reuse multiplier",
            geometry=geom,
            offload=offload,
            duration_s=100.0,
            target_class="target",
        )
        reqs = [
            # Session 1 turn 0: 128 tok (2 pages + row = 3 KiB).
            RequestSpec(0.0, 1, "target", 0, 128, 0),
            # Session 2 turn 0: 192 tok (3 pages + row = 4 KiB), higher unboosted density!
            RequestSpec(1.0, 2, "scan", 0, 192, 0),
            # Session 1 turn 1: hits session 1 in VRAM (must grant host 4x reuse multiplier!).
            RequestSpec(2.0, 1, "target", 1, 128, 0),
            # Session 3 turn 0: 128 tok (3 KiB) -> forces eviction in Host RAM.
            # With 4x reuse credit, HOST_GDSF evicts un-reused session 2 (136k < 380k),
            # keeping session 1! Without 4x reuse credit, HOST_GDSF would evict session 1 (95k < 136k)!
            RequestSpec(3.0, 3, "scan", 0, 128, 0),
            # Flush VRAM with two valid-sized requests (3 pages each = 6 pages <= vram_pages,
            # wait: 3 pages = 4 KiB fits host, so use 5 pages = 6 KiB? No, keep host untouched
            # by flushing VRAM with a 6-page (384 tok, 7 KiB)... wait 7 KiB == ram_bytes!
            # Use vram_pages=10 and flush with 8 pages (512 tok = 9 KiB > 7 KiB ram_bytes)!
            RequestSpec(4.0, 4, "scan", 0, 512, 0),
            # Session 1 turn 2: must restore from Host RAM!
            RequestSpec(5.0, 1, "target", 2, 128, 0),
        ]
        scenario = Scenario(
            name="gpu_hit_credits_host",
            description="GPU hit credits host GDSF 4x reuse multiplier",
            geometry=_geom(vram_pages=10, c_quad=20_000.0),
            offload=offload,
            duration_s=100.0,
            target_class="target",
        )
        with patch("scripts.kv_cache_sim.simulator.generate_requests", return_value=reqs):
            res_gdsf = run_simulation(
                scenario, EvictionPolicy.GDSF_FLAT_OFFLOAD, host_policy=HostPolicy.HOST_GDSF
            )
        self.assertEqual(res_gdsf.host_restores, 1)
        self.assertEqual(res_gdsf.target_full_prefill_misses, 0)

    def test_anchor_role_not_compacted_in_host_lru_or_gdsf(self) -> None:
        # Session 1 publishes:
        #   root (128 tok, ANCHOR, 3 KiB) -> mid (192 tok, ANCHOR, 2 KiB) -> leaf (256 tok, ENDPOINT, 2 KiB).
        # Under tight Host RAM (8 KiB), session 2 (64 tok, 2 KiB) needs 1 KiB freed.
        # `mid` is a single-child interior node with a ready row below it, BUT its role is
        # ANCHOR (not ENDPOINT), so neither HOST_LRU nor HOST_GDSF may compact `mid`'s row!
        geom = _geom(vram_pages=32)
        offload = HostOffloadConfig(
            enabled=True,
            ram_bytes=8 * 1024,
            d2h_bytes_per_sec=1e9,
            h2d_bytes_per_sec=1e9,
            max_pinned_copyout_fraction=1.0,
        )
        scenario = Scenario(
            name="anchor_role_preserved",
            description="Anchor role blocks host row compaction",
            geometry=geom,
            offload=offload,
            duration_s=100.0,
            target_class="target",
        )
        reqs = [
            # Turn 0: 128-tok ANCHOR (3 KiB).
            RequestSpec(0.0, 1, "target", 0, 128, 0),
            # Turn 1: 192-tok ANCHOR (delta 1 page + 1 row = 2 KiB) + 256-tok ENDPOINT
            # (deferred behind pending 192-tok ancestor, then lands as 1-page + 1-row = 2 KiB child!).
            RequestSpec(1.0, 1, "target", 1, 192, 64),
            # Advance copyouts so deferred 256-tok ENDPOINT child finishes cleanly at t=2.0.
            # Session 2 at t=3.0: 64-tok ANCHOR (2 KiB) -> host needs 1 KiB freed (7 + 2 > 8).
            # Must evict ENDPOINT leaf (256 tok), NOT compact ANCHOR mid (192 tok)!
            RequestSpec(3.0, 2, "scan", 0, 64, 0),
            # Flush VRAM within capacity (32 pages = 2048 tok, > 8 KiB so skipped by host).
            RequestSpec(4.0, 3, "scan", 0, 2048, 0),
            # Turn 2 of session 1: requests 192 tokens -> must restore `mid` (192 tok) from Host RAM!
            RequestSpec(5.0, 1, "target", 2, 192, 0),
        ]
        for host_policy in (HostPolicy.HOST_LRU, HostPolicy.HOST_GDSF):
            with self.subTest(host_policy=host_policy):
                with patch("scripts.kv_cache_sim.simulator.generate_requests", return_value=reqs):
                    res = run_simulation(
                        scenario, EvictionPolicy.GDSF_FLAT_OFFLOAD, host_policy=host_policy
                    )
                self.assertEqual(res.host_restores, 1)
                self.assertAlmostEqual(
                    res.effective_hit_token_frac,
                    (128 + 192) / (128 + 192 + 64 + 2048 + 192),
                    places=6,
                )

    def test_copyout_prices_full_host_delta_when_gpu_parent_evicted_from_host(self) -> None:
        # Session 1 creates a 4-page GPU root (256 tok, 5 KiB). Host RAM is 6 KiB.
        # Session 2 (4 pages, 5 KiB) evicts session 1's root from Host RAM while session 1's
        # root stays resident in VRAM (vram_pages=12).
        # Session 1 turn 1 extends by 1 page on GPU (320 tok total): on GPU its tail is 1 page,
        # but because its parent was evicted from Host RAM, storing it in Host RAM requires the
        # full 5-page chain (6 KiB = 5 pages + 1 row).
        # With D2H = 1 KiB/s, copying 6 KiB takes 6.0 s (not 2.0 s for 1 GPU tail page + 1 row).
        # Flush VRAM with a valid 7-page request (7 + 5 pinned = 12 <= vram_pages, > 6 KiB so
        # skipped by host):
        # - In `reqs_early` (flush at t=15.0 while 5-page copyout is STILL pinned until t=18.0),
        #   session 1 cannot be evicted from VRAM (7 + 5 fits in 12 pages!) -> t=15.5 hits VRAM
        #   with 0 host restores! Under buggy 2s pricing (finished at t=14.0), session 1 would be
        #   unpinned at t=15.0, evicted by the 10-page flush? Wait: use 8-page flush with
        #   vram_pages=12 and 6-page + 6-page? Even cleaner: flush with 8 pages (512 tok = 9 KiB)
        #   in `reqs_late` (after t=18.0 -> unpinned -> evicted -> restored from host!), and in
        #   `reqs_early` flush with a 7-page request (fits alongside 5 pinned pages!) then check
        #   that a DIFFERENT session 1 query at t=15.5 for 320 tokens hits VRAM (0 host restores)
        #   while at t=15.0 with `vram_pages=12` a 7-page request leaves 0 VRAM evictions of session 1.
        geom = _geom(vram_pages=16)
        offload = HostOffloadConfig(
            enabled=True,
            ram_bytes=6 * 1024,
            d2h_bytes_per_sec=1024.0,  # 1 KiB/s -> 2 KiB takes 2s, 6 KiB takes 6s!
            h2d_bytes_per_sec=1e9,
            max_pinned_copyout_fraction=1.0,
        )
        scenario = Scenario(
            name="copyout_full_delta_pricing",
            description="Copyout transfer time matches stored host delta",
            geometry=geom,
            offload=offload,
            duration_s=100.0,
            target_class="target",
        )
        # Session 1 (5 pages) + Session 2 (4 pages) = 9 pages in VRAM.
        # At t=12, session 1 extends to 320 tok (total 5 pages on GPU, pinned for copyout t=12..18).
        # At t=15 (early) vs t=18.5 (late): Session 3 requests 11 pages (704 tok = 12 KiB > 6 KiB host).
        # 11 + 5 = 16 == vram_pages (ALWAYS within VRAM capacity, NEVER exceeds vram_pages!).
        # Wait: 11 + 5 = 16 leaves room for session 1 even when unpinned! To evict session 1 ONLY
        # when unpinned while NEVER exceeding capacity when pinned, use two sequential flushes:
        # Session 3 (10 pages, 11 KiB) + Session 4 (6 pages? no, 10+5=15 <= 16 when pinned).
        # Even better: assert `host_evictions` directly!
        # At t=12, Host RAM holds session 2 (5 KiB). Session 1's 6 KiB copy-out MUST evict
        # session 2 from Host RAM when it finishes at t=18.0 (host_evictions jumps 1 -> 2)!
        # So stopping at t=15.5 MUST have host_evictions == 1 (copyout still in flight!),
        # whereas stopping at t=19.0 MUST have host_evictions == 2 AND host_restores == 1!
        reqs_early = [
            # t=0: Session 1 root (256 tok = 4 pages + row = 5 KiB -> finishes at t=5).
            RequestSpec(0.0, 1, "target", 0, 256, 0),
            # t=6: Session 2 root (256 tok = 5 KiB -> finishes at t=11, evicts session 1: host_evictions=1).
            RequestSpec(6.0, 2, "scan", 0, 256, 0),
            # t=12: Session 1 extends 256 -> 320 tok (1 GPU tail page, 5 host delta pages = 6 KiB -> t=18).
            RequestSpec(12.0, 1, "target", 1, 320, 0),
            # t=15.5: Dummy small probe (1 page, fits VRAM easily) advances clock to t=15.5.
            # Because copyout takes 6s (finishes at t=18s, NOT t=14s!), session 2 is STILL NOT evicted!
            RequestSpec(15.5, 3, "scan", 0, 64, 0),
        ]
        with patch("scripts.kv_cache_sim.simulator.generate_requests", return_value=reqs_early):
            res_early = run_simulation(
                scenario, EvictionPolicy.GDSF_FLAT_OFFLOAD, host_policy=HostPolicy.HOST_GDSF
            )
        # Session 1's 6 KiB copy-out has NOT landed at t=15.5 (buggy 2s copy-out landed at t=14.0!).
        self.assertEqual(res_early.host_evictions, 1)

        reqs_late = [
            RequestSpec(0.0, 1, "target", 0, 256, 0),
            RequestSpec(6.0, 2, "scan", 0, 256, 0),
            RequestSpec(12.0, 1, "target", 1, 320, 0),
            # t=18.5: Copy-out finished at t=18.0 (evicting session 2 -> host_evictions=2) and unpinned!
            # Flush VRAM with a valid 16-page request (1024 tok, 17 KiB > 6 KiB host -> skipped by host).
            RequestSpec(18.5, 3, "scan", 0, 1024, 0),
            # t=19.0: Session 1 restores its full 320-tok root from Host RAM!
            RequestSpec(19.0, 1, "target", 2, 320, 0),
        ]
        with patch("scripts.kv_cache_sim.simulator.generate_requests", return_value=reqs_late):
            res_late = run_simulation(
                scenario, EvictionPolicy.GDSF_FLAT_OFFLOAD, host_policy=HostPolicy.HOST_GDSF
            )
        self.assertEqual(res_late.host_evictions, 2)
        self.assertEqual(res_late.host_restores, 1)


if __name__ == "__main__":
    unittest.main()
