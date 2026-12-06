# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for multi-deployment unified export CLI orchestration and argv rewriting."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from ignition.cli.serve import _rewrite_export_argv
from ignition.parameters import OptionArity


def test_rewrite_export_argv_strips_flags_and_preserves_other_arguments():
    arities = {
        "--enable-offload": OptionArity(0, 0),
        "--offload-only": OptionArity(0, 0),
        "--offload-predictor": OptionArity(1, 1),
        "--offload-predictor-weights": OptionArity(1, 1),
        "--offload-extents-dir": OptionArity(1, 1),
        "--gpus": OptionArity(1, 1),
        "--config": OptionArity(1, 1),
    }
    tokens = [
        "export",
        "qwen3.8-flash",
        "--config",
        "/tmp/cfg.toml",
        "--gpus",
        "0",
        "--enable-offload",
        "--offload-predictor",
        "learned",
        "--offload-predictor-weights=/tmp/pred.safetensors",
    ]
    res_argv = _rewrite_export_argv(
        tokens,
        arities=arities,
        strip_flags=(
            "--enable-offload",
            "--offload-only",
            "--offload-predictor",
            "--offload-predictor-weights",
            "--offload-extents-dir",
        ),
        extra_args=("--offload-extents-dir", "/tmp/ext"),
        destination=Path("/tmp/stage/00-resident"),
    )
    assert res_argv == [
        "export",
        "qwen3.8-flash",
        "--config",
        "/tmp/cfg.toml",
        "--gpus",
        "0",
        "--offload-extents-dir",
        "/tmp/ext",
        "--_export-destination",
        "/tmp/stage/00-resident",
    ]

    off_argv = _rewrite_export_argv(
        tokens,
        arities=arities,
        strip_flags=("--enable-offload", "--offload-only", "--offload-extents-dir"),
        extra_args=("--enable-offload", "--offload-only", "--offload-extents-dir", "/tmp/ext"),
        destination=Path("/tmp/stage/01-offload"),
    )
    assert off_argv == [
        "export",
        "qwen3.8-flash",
        "--config",
        "/tmp/cfg.toml",
        "--gpus",
        "0",
        "--offload-predictor",
        "learned",
        "--offload-predictor-weights=/tmp/pred.safetensors",
        "--enable-offload",
        "--offload-only",
        "--offload-extents-dir",
        "/tmp/ext",
        "--_export-destination",
        "/tmp/stage/01-offload",
    ]
