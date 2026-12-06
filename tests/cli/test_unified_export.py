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


def test_export_unified_falls_back_to_cache_and_cleans_temporary_shared_staging(tmp_path, monkeypatch):
    from dataclasses import dataclass, replace
    import ignition.cli.serve as serve_mod
    import ignition.preparation.core_snapshot as core_snapshot_mod
    from ignition.cli.config import Configuration
    from ignition.parameters import ParameterContext, ParameterGroup, RecipeParameters

    @dataclass(frozen=True)
    class _StagingGroup(ParameterGroup):
        enabled: bool = True
        extents_dir: str | None = None

        def unified_export_variants(self, context, *, kernel_cache, staging_dir=None):
            if not self.enabled:
                return None
            shared = self.extents_dir or str(
                Path(staging_dir) / "slabs" if staging_dir is not None else Path(kernel_cache) / "slabs"
            )
            return (
                ("resident", replace(self, enabled=False, extents_dir=shared), ("--enable",), ("--ext", shared)),
                ("offload", replace(self, enabled=True, extents_dir=shared), ("--enable",), ("--enable", "--ext", shared)),
            )

    @dataclass(frozen=True)
    class _Params(RecipeParameters):
        staging: _StagingGroup = _StagingGroup()

    cfg = Configuration(
        tmp_path / "config.toml",
        {
            "paths": {
                "hub_cache": str(tmp_path / "hub"),
                "kernel_cache": str(tmp_path / "kernels"),
                "core_cache": str(tmp_path / "cores"),
                "export_staging": "",
            },
        },
        True,
    )
    assert cfg.directory("export_staging") is None

    seen_cmds: list[list[str]] = []
    created_shared: list[Path] = []

    def _fake_runner(cmd, *, label):
        seen_cmds.append(list(cmd))
        ext_idx = cmd.index("--ext") + 1
        shared_path = Path(cmd[ext_idx])
        shared_path.mkdir(parents=True, exist_ok=True)
        (shared_path / f"{label}.bin").write_bytes(b"slab")
        created_shared.append(shared_path)

    monkeypatch.setattr(serve_mod.Host, "discover", classmethod(lambda cls: SimpleNamespace(gpus=())))
    monkeypatch.setattr(serve_mod, "derive", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(
        serve_mod,
        "_publisher",
        lambda *a, **kw: SimpleNamespace(development=False, namespace="dev", native_request={}),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_combine",
        lambda child_dirs, combined_dir, **kw: SimpleNamespace(payloads=len(child_dirs)),
    )
    monkeypatch.setattr(
        core_snapshot_mod,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    model = SimpleNamespace(cached=lambda hub: True, directory=None)
    args = SimpleNamespace(
        ranks=1,
        reuse_weights=False,
        gpus="0",
        tuning_gpus=None,
        _raw_argv=["export", "demo", "--enable"],
        _option_arities={"--enable": OptionArity(0, 0), "--ext": OptionArity(1, 1)},
    )
    params = _Params()
    ctx = ParameterContext(root=params, defaults=params, command="export")
    initial_specs = params.unified_export_plan(ctx, kernel_cache=cfg.directory("kernel_cache"))
    assert initial_specs is not None

    rc = serve_mod._export_unified(
        args,
        cfg,
        model,
        initial_specs,
        cache=cfg.directory("core_cache"),
        repository=None,
        parameters=params,
        context=ctx,
        runner=_fake_runner,
    )
    assert rc == 0
    assert len(seen_cmds) == 2
    assert created_shared[0] == created_shared[1]
    assert created_shared[0].is_relative_to(cfg.directory("core_cache"))
    assert not created_shared[0].exists()
    assert list(cfg.directory("core_cache").glob(".unified-export-*")) == []

    # Explicit extents_dir stays outside temporary staging and persists after combine.
    explicit_dir = tmp_path / "persistent-slabs"
    explicit_params = _Params(staging=_StagingGroup(enabled=True, extents_dir=str(explicit_dir)))
    explicit_ctx = ParameterContext(root=explicit_params, defaults=params, command="export")
    explicit_specs = explicit_params.unified_export_plan(explicit_ctx, kernel_cache=cfg.directory("kernel_cache"))
    created_shared.clear()
    rc2 = serve_mod._export_unified(
        args,
        cfg,
        model,
        explicit_specs,
        cache=cfg.directory("core_cache"),
        repository=None,
        parameters=explicit_params,
        context=explicit_ctx,
        runner=_fake_runner,
    )
    assert rc2 == 0
    assert created_shared == [explicit_dir, explicit_dir]
    assert (explicit_dir / "resident.bin").is_file()
    assert (explicit_dir / "offload.bin").is_file()
