# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for scratch_preference (tolerance, minimum saving, shard winner selection)."""

from types import SimpleNamespace

import pytest

from ignition.preparation.scratch_preference import (
    DEFAULT_MIN_SAVING_MIB,
    DEFAULT_TOLERANCE,
    MIN_SAVING_ENV,
    ScratchPreference,
    TOLERANCE_ENV,
    from_environment,
    select_shard_winner,
)


def _cand(idx, latency_us, scratch_nbytes):
    return SimpleNamespace(candidate_index=idx, latency_us=latency_us, scratch_nbytes=scratch_nbytes)


def test_from_environment_defaults_and_validation(monkeypatch):
    monkeypatch.delenv(TOLERANCE_ENV, raising=False)
    monkeypatch.delenv(MIN_SAVING_ENV, raising=False)
    # Default ON: 2% latency tolerance, 16 MiB minimum scratch saving.
    default_pref = from_environment()
    assert default_pref == ScratchPreference(tolerance=DEFAULT_TOLERANCE, min_saving_bytes=DEFAULT_MIN_SAVING_MIB << 20)
    assert default_pref.identity == {"version": 1, "tolerance": 0.02, "min_saving_bytes": 16 << 20}

    monkeypatch.setenv(TOLERANCE_ENV, "0")
    assert from_environment() is None

    monkeypatch.setenv(TOLERANCE_ENV, "0.02")
    monkeypatch.setenv(MIN_SAVING_ENV, "32")
    pref2 = from_environment()
    assert pref2 == ScratchPreference(tolerance=0.02, min_saving_bytes=32 << 20)

    monkeypatch.setenv(TOLERANCE_ENV, "1.5")
    with pytest.raises(ValueError, match=TOLERANCE_ENV):
        from_environment()

    monkeypatch.setenv(TOLERANCE_ENV, "0.02")
    monkeypatch.setenv(MIN_SAVING_ENV, "-1")
    with pytest.raises(ValueError, match=MIN_SAVING_ENV):
        from_environment()


def test_select_shard_winner_respects_tolerance_and_min_saving():
    c_fast_big = _cand(0, 100.0, 200 << 20)
    c_near_small = _cand(1, 101.5, 160 << 20)   # +1.5% <= 2%, saves 40 MiB >= 16 MiB
    c_near_tiny = _cand(2, 101.0, 190 << 20)    # +1.0% <= 2%, saves only 10 MiB < 16 MiB
    c_slow_small = _cand(3, 105.0, 64 << 20)    # +5.0% > 2%

    # Without preference: strictly fastest wins.
    assert select_shard_winner([c_fast_big, c_near_small, c_slow_small], None) is c_fast_big

    pref = ScratchPreference(tolerance=0.02, min_saving_bytes=16 << 20)
    # Near-fastest with >= 16 MiB saving wins.
    assert select_shard_winner([c_fast_big, c_near_small, c_near_tiny, c_slow_small], pref) is c_near_small
    # If saving < 16 MiB, fastest wins.
    assert select_shard_winner([c_fast_big, c_near_tiny, c_slow_small], pref) is c_fast_big
    # If no candidate within 2%, fastest wins.
    assert select_shard_winner([c_fast_big, c_slow_small], pref) is c_fast_big
    # Missing scratch_nbytes gracefully falls back to fastest.
    no_scratch = [SimpleNamespace(candidate_index=0, latency_us=100.0), SimpleNamespace(candidate_index=1, latency_us=101.0)]
    assert select_shard_winner(no_scratch, pref) is no_scratch[0]
