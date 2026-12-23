# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CLI parsing, manifest parameter inheritance, and validation tests for `ignition rebuild`."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType, SimpleNamespace

import pytest

from ignition import planning
from ignition.cli import parse_args
from ignition.cli.config import Configuration
from ignition.cli.preparation import Host
from ignition.cli.rebuild import (
    check_rebuild_gpu_architectures,
    rebuild as run_rebuild,
    resolve_rebuild_model,
    resolve_rebuild_parameters,
    select_rebuild_gpus,
)
from ignition.declaration import Checkpoint, RankCosts, Recipe, SamplingDefaults
from ignition.errors import CapacityError, UsageError
from ignition.parameters import (
    ParameterScope,
    PromptLogprobsParameters,
    RecipeParameters,
    SpeculationParameters,
    VisionParameters,
    param,
)

GIB = 1 << 30
MIB = 1 << 20


@dataclass(frozen=True)
class _RebuildFixtureParameters(RecipeParameters):
    quant_mode: str = param(
        "bf16",
        flag="--quant-mode",
        choices=("bf16", "fp8"),
        scope=ParameterScope.TARGET_WEIGHT,
        help="weight storage precision",
    )


def _fixture_recipe(*, with_rebuild: bool = True):
    checkpoint = Checkpoint(
        alias="fixture-rebuild",
        repository="example/Fixture-Rebuild",
        revision="0123456789abcdef0123456789abcdef01234567",
        architecture="FixtureModel",
        stored_bytes=4 * GIB,
        device_bytes=4 * GIB,
        draft_bytes=512 * MIB,
    )
    params = _RebuildFixtureParameters(
        max_concurrency=4,
        max_concurrency_limit=32,
        prefill_chunk=4096,
        speculation=SpeculationParameters(draft_tokens=3, max_draft_tokens=5),
        prompt_logprobs=PromptLogprobsParameters(),
    )
    return Recipe(
        name="fixture_rebuild",
        served_model_name="Fixture-Rebuild",
        checkpoints=(checkpoint,),
        context=65536,
        page_tokens=64,
        parameters=params,
        ranks=MappingProxyType({1: RankCosts(64 * MIB, 2 * MIB, 1 * GIB)}),
        plain_ranks=MappingProxyType({1: RankCosts(48 * MIB, MIB, 1 * GIB)}),
        prepare=lambda *args, **kwargs: None,
        rebuild=(lambda *args, **kwargs: None) if with_rebuild else None,
        usage=lambda _prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )


class _StubImporter:
    def __init__(self, *, preparation, tensor_parallel=1, contract=None):
        self.model_identity = "example/Fixture-Rebuild"
        self.deployment_id = "sm120-tp1"
        self.tensor_parallel = tensor_parallel
        self.architecture = (12, 0)
        self.preparation = preparation
        self.serving_contract = contract or {
            "served_names": ["Fixture-Rebuild"],
            "max_sequence_tokens": 65536,
        }
        self.publisher = {"license_name": "apache-2.0", "license_link": ""}

    def preparation_parameters(self):
        if self.preparation is None:
            return {}
        return {entry["key"]: entry["value"] for entry in self.preparation.get("parameters", ())}


def test_rebuild_bare_help_prints_without_core(capsys):
    recipe = _fixture_recipe()
    with pytest.raises(SystemExit) as exc:
        parse_args(["rebuild", "--help"], recipes=(recipe,))
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "CORE" in out
    assert "--max-concurrency" in out
    assert "--output" in out
    assert "--quant-mode" not in out


def test_resolve_rebuild_model_matches_registered_and_rejects_unknown():
    recipe = _fixture_recipe()
    imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "example/Fixture-Rebuild",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [],
        }
    )
    resolved = resolve_rebuild_model(imp, recipes=(recipe,))
    assert resolved.recipe is recipe
    assert resolved.directory is None
    assert resolved.checkpoint.revision == "0123456789abcdef0123456789abcdef01234567"

    # Local checkpoint provenance preserves directory and clears revision.
    local_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "/tmp/custom-local-ckpt",
            "checkpoint_revision": "",
            "local_checkpoint": True,
            "parameters": [],
        }
    )
    local_resolved = resolve_rebuild_model(local_imp, recipes=(recipe,))
    assert local_resolved.directory is not None
    assert local_resolved.checkpoint.revision == ""

    # Unknown recipe fails clearly.
    unknown_imp = _StubImporter(
        preparation={"version": 1, "recipe": "missing_recipe", "parameters": []}
    )
    with pytest.raises(UsageError, match="missing_recipe"):
        resolve_rebuild_model(unknown_imp, recipes=(recipe,))

    # Missing PreparationManifest fails clearly.
    with pytest.raises(UsageError, match="PreparationManifest"):
        resolve_rebuild_model(_StubImporter(preparation=None), recipes=(recipe,))


def test_resolve_rebuild_parameters_inherits_manifest_and_applies_cli_overrides(tmp_path):
    recipe = _fixture_recipe()
    cfg_path = tmp_path / "config.toml"
    # Even when config.toml sets max_concurrency = 2, rebuild inherits the source core's 16
    # unless --max-concurrency is explicitly passed on the CLI.
    cfg_path.write_text("[defaults]\nmax_concurrency = 2\n[preparation]\ncompile_workers = 4\n")
    configuration = Configuration.load(cfg_path)

    imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "example/Fixture-Rebuild",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 16},
                {"key": "prefill_chunk", "scope": "deployment", "value": 8192},
                {"key": "quant_mode", "scope": "target_weight", "value": "fp8"},
                {"key": "autotune_effort", "scope": "deployment", "value": "off"},
                {"key": "speculation.has_draft", "scope": "draft_weight", "value": True},
                {"key": "speculation.draft_tokens", "scope": "deployment", "value": 2},
            ],
        }
    )
    model = resolve_rebuild_model(imp, recipes=(recipe,))

    # No CLI overrides -> inherits manifest values, takes compile_workers from host config.
    args_default = SimpleNamespace(_explicit_flags={})
    resolved, _ = resolve_rebuild_parameters(model, imp, args_default, configuration)
    assert resolved.max_concurrency == 16
    assert resolved.prefill_chunk == 8192
    assert resolved.quant_mode == "fp8"
    assert resolved.autotune_effort == "off"
    assert resolved.compile_workers == 4
    assert resolved.speculation is not None
    assert resolved.speculation.draft_tokens == 2

    # Explicit CLI overrides win over inherited manifest values while keeping quant_mode="fp8".
    args_override = SimpleNamespace(
        max_concurrency=24,
        no_mtp=True,
        _explicit_flags={"max_concurrency": "--max-concurrency", "no_mtp": "--no-mtp"},
    )
    resolved_override, explicit = resolve_rebuild_parameters(model, imp, args_override, configuration)
    assert resolved_override.max_concurrency == 24
    assert resolved_override.prefill_chunk == 8192
    assert resolved_override.quant_mode == "fp8"
    assert resolved_override.speculation is None
    assert "--max-concurrency" in explicit

    # Enabling speculation on a draft-free source core fails clearly.
    no_draft_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "example/Fixture-Rebuild",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 8},
                {"key": "quant_mode", "scope": "target_weight", "value": "bf16"},
            ],
        }
    )
    args_enable_spec = SimpleNamespace(
        mtp_draft_tokens=2,
        _explicit_flags={"mtp_draft_tokens": "--mtp-draft-tokens"},
    )
    with pytest.raises(UsageError, match="no draft weights"):
        resolve_rebuild_parameters(model, no_draft_imp, args_enable_spec, configuration)


def test_rebuild_rejects_packed_without_output_and_existing_destination(tmp_path):
    existing = tmp_path / "already-here"
    existing.mkdir()
    with pytest.raises(UsageError, match="--form packed requires --output"):
        run_rebuild(SimpleNamespace(form="packed", output=None, verbose=False))
    with pytest.raises(UsageError, match="destination already exists"):
        run_rebuild(SimpleNamespace(form="directory", output=existing, verbose=False))


def test_vision_parameters_rebuild_hydration_and_concurrency_reduction(tmp_path):
    checkpoint = Checkpoint(
        alias="fixture-vision",
        repository="example/Fixture-Vision",
        revision="0123456789abcdef0123456789abcdef01234567",
        architecture="FixtureVisionModel",
        stored_bytes=4 * GIB,
        device_bytes=4 * GIB,
    )
    recipe = Recipe(
        name="fixture_vision",
        served_model_name="Fixture-Vision",
        checkpoints=(checkpoint,),
        context=65536,
        page_tokens=64,
        parameters=RecipeParameters(
            max_concurrency=4,
            max_concurrency_limit=32,
            prefill_chunk=4096,
            vision=VisionParameters(separable_encoder=True),
        ),
        ranks=MappingProxyType({1: RankCosts(64 * MIB, 2 * MIB, 1 * GIB)}),
        prepare=lambda *args, **kwargs: None,
        rebuild=lambda *args, **kwargs: None,
        usage=lambda _prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)

    # 1. Rebuilding a --language-model-only core (manifest records image_concurrency=0) succeeds.
    lm_only_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_vision",
            "checkpoint_repository": "example/Fixture-Vision",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 8},
                {"key": "image_concurrency", "scope": "deployment", "value": 0},
                {"key": "language_model_only", "scope": "combine", "value": True},
            ],
        }
    )
    model = resolve_rebuild_model(lm_only_imp, recipes=(recipe,))
    resolved, _ = resolve_rebuild_parameters(
        model,
        lm_only_imp,
        SimpleNamespace(max_concurrency=16, _explicit_flags={"max_concurrency": "--max-concurrency"}),
        configuration,
    )
    assert resolved.max_concurrency == 16
    assert resolved.vision is not None
    assert resolved.vision.language_model_only is True
    assert resolved.vision.image_concurrency is None

    # 2. Rebuilding a vision core exported with default image_concurrency=4 at mc=8 down to mc=2 succeeds.
    vision_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_vision",
            "checkpoint_repository": "example/Fixture-Vision",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 8},
                {"key": "image_concurrency", "scope": "deployment", "value": 4},
                {"key": "language_model_only", "scope": "combine", "value": False},
            ],
        }
    )
    reduced, _ = resolve_rebuild_parameters(
        model,
        vision_imp,
        SimpleNamespace(max_concurrency=2, _explicit_flags={"max_concurrency": "--max-concurrency"}),
        configuration,
    )
    assert reduced.max_concurrency == 2
    assert reduced.vision is not None
    assert reduced.vision.image_concurrency is None
    assert reduced.vision.effective_image_concurrency(reduced.max_concurrency) == 2

    # 3. Switching an explicit image_concurrency=6 vision core to --language-model-only clears image_concurrency,
    # while passing both --language-model-only and --image-concurrency still fails.
    explicit_ic_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_vision",
            "checkpoint_repository": "example/Fixture-Vision",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 8},
                {"key": "image_concurrency", "scope": "deployment", "value": 6},
                {"key": "language_model_only", "scope": "combine", "value": False},
            ],
        }
    )
    switched, _ = resolve_rebuild_parameters(
        model,
        explicit_ic_imp,
        SimpleNamespace(
            language_model_only=True,
            _explicit_flags={"language_model_only": "--language-model-only"},
        ),
        configuration,
    )
    assert switched.vision is not None
    assert switched.vision.language_model_only is True
    assert switched.vision.image_concurrency is None

    with pytest.raises(UsageError, match="--image-concurrency"):
        resolve_rebuild_parameters(
            model,
            explicit_ic_imp,
            SimpleNamespace(
                language_model_only=True,
                image_concurrency=2,
                _explicit_flags={
                    "language_model_only": "--language-model-only",
                    "image_concurrency": "--image-concurrency",
                },
            ),
            configuration,
        )


def test_speculation_parameters_rebuild_scales_defaults_and_restores_packed_mode(tmp_path):
    from ignition.components.capacity import default_packed_graph_budget, speculative_token_capacity

    checkpoint = Checkpoint(
        alias="fixture-packed-spec",
        repository="example/Fixture-Packed-Spec",
        revision="0123456789abcdef0123456789abcdef01234567",
        architecture="FixturePackedSpecModel",
        stored_bytes=4 * GIB,
        device_bytes=4 * GIB,
        draft_bytes=512 * MIB,
    )
    recipe = Recipe(
        name="fixture_packed_spec",
        served_model_name="Fixture-Packed-Spec",
        checkpoints=(checkpoint,),
        context=65536,
        page_tokens=64,
        parameters=RecipeParameters(
            max_concurrency=4,
            max_concurrency_limit=32,
            prefill_chunk=4096,
            speculation=SpeculationParameters(
                draft_tokens=3,
                max_draft_tokens=5,
                packed_verification=True,
                draft_prefix_selection="gpu",
            ),
        ),
        ranks=MappingProxyType({1: RankCosts(64 * MIB, 2 * MIB, 1 * GIB)}),
        plain_ranks=MappingProxyType({1: RankCosts(48 * MIB, MIB, 1 * GIB)}),
        prepare=lambda *args, **kwargs: None,
        rebuild=lambda *args, **kwargs: None,
        usage=lambda _prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)

    default_cap_4 = speculative_token_capacity(4, 4, None)
    default_budget_4 = default_packed_graph_budget(4, 4, default_cap_4)
    imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_packed_spec",
            "checkpoint_repository": "example/Fixture-Packed-Spec",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 4},
                {"key": "speculation.has_draft", "scope": "draft_weight", "value": True},
                {"key": "speculation.adaptive", "scope": "deployment", "value": True},
                {"key": "speculation.draft_tokens", "scope": "deployment", "value": 3},
                {"key": "speculation.mtp_only", "scope": "deployment", "value": True},
                {"key": "speculation.packed_verification", "scope": "deployment", "value": True},
                {"key": "speculation.draft_prefix_selection", "scope": "deployment", "value": "gpu"},
                {"key": "speculation.token_capacity", "scope": "deployment", "value": default_cap_4},
                {"key": "speculation.graph_budget", "scope": "deployment", "value": default_budget_4},
            ],
        }
    )
    model = resolve_rebuild_model(imp, recipes=(recipe,))

    # Raising --max-concurrency and --mtp-draft-tokens scales unpinned token_capacity and graph_budget.
    scaled, _ = resolve_rebuild_parameters(
        model,
        imp,
        SimpleNamespace(
            max_concurrency=16,
            mtp_draft_tokens=5,
            _explicit_flags={
                "max_concurrency": "--max-concurrency",
                "mtp_draft_tokens": "--mtp-draft-tokens",
            },
        ),
        configuration,
    )
    assert scaled.max_concurrency == 16
    assert scaled.speculation is not None
    assert scaled.speculation.draft_tokens == 5
    assert scaled.speculation.token_capacity is None
    assert scaled.speculation.graph_budget is None
    assert scaled.speculation.effective_token_capacity(16) >= 16

    # Raising --mtp-draft-tokens from 0 back to 3 restores packed_verification and GPU prefix selection.
    zero_draft_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_packed_spec",
            "checkpoint_repository": "example/Fixture-Packed-Spec",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 4},
                {"key": "speculation.has_draft", "scope": "draft_weight", "value": True},
                {"key": "speculation.adaptive", "scope": "deployment", "value": True},
                {"key": "speculation.draft_tokens", "scope": "deployment", "value": 0},
                {"key": "speculation.mtp_only", "scope": "deployment", "value": False},
                {"key": "speculation.packed_verification", "scope": "deployment", "value": False},
                {"key": "speculation.draft_prefix_selection", "scope": "deployment", "value": "cpu"},
                {"key": "speculation.token_capacity", "scope": "deployment", "value": 4},
            ],
        }
    )
    restored, _ = resolve_rebuild_parameters(
        model,
        zero_draft_imp,
        SimpleNamespace(
            mtp_draft_tokens=3,
            _explicit_flags={"mtp_draft_tokens": "--mtp-draft-tokens"},
        ),
        configuration,
    )
    assert restored.speculation is not None
    assert restored.speculation.draft_tokens == 3
    assert restored.speculation.packed_verification is True
    assert restored.speculation.draft_prefix_selection == "gpu"


def test_resolve_rebuild_model_preserves_unclamped_context_and_non_paged_context():
    recipe = _fixture_recipe()
    # Local core with page-capped max_sequence_tokens=8192 must keep the recipe's 65536 ceiling.
    page_limited_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "/tmp/local-page-limited",
            "checkpoint_revision": "",
            "local_checkpoint": True,
            "parameters": [],
        },
        contract={"served_names": ["Fixture-Rebuild"], "max_sequence_tokens": 8192},
    )
    resolved = resolve_rebuild_model(page_limited_imp, recipes=(recipe,))
    assert recipe.base_context(resolved.checkpoint) == 65536

    # Non-paged recipe with non-64-aligned contract context leaves Checkpoint.context unset
    # (Checkpoint requires 64-aligned positive int32 when overriding recipe.context).
    non_paged = Recipe(
        name="fixture_non_paged",
        served_model_name="Fixture-NonPaged",
        checkpoints=(),
        context=77,
        page_tokens=0,
        parameters=RecipeParameters(max_concurrency=2, max_concurrency_limit=8),
        ranks=MappingProxyType({1: RankCosts(0, 0, 1 * GIB)}),
        prepare=lambda *args, **kwargs: None,
        rebuild=lambda *args, **kwargs: None,
        usage=lambda _prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )
    non_paged_imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_non_paged",
            "checkpoint_repository": "example/Fixture-NonPaged",
            "checkpoint_revision": "",
            "local_checkpoint": False,
            "parameters": [],
        },
        contract={"served_names": ["Fixture-NonPaged"], "max_sequence_tokens": 77},
    )
    non_paged_resolved = resolve_rebuild_model(non_paged_imp, recipes=(non_paged,))
    assert non_paged_resolved.checkpoint.context is None
    assert non_paged.base_context(non_paged_resolved.checkpoint) == 77


def test_select_rebuild_gpus_prefers_matching_fitting_gpus_and_rejects_mixed_arch(tmp_path):
    recipe = _fixture_recipe()
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text('[memory]\nreserve = "0"\n')
    configuration = Configuration.load(cfg_path)

    imp = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_rebuild",
            "checkpoint_repository": "example/Fixture-Rebuild",
            "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
            "local_checkpoint": False,
            "parameters": [{"key": "max_concurrency", "scope": "deployment", "value": 4}],
        }
    )
    model = resolve_rebuild_model(imp, recipes=(recipe,))
    params, explicit = resolve_rebuild_parameters(model, imp, SimpleNamespace(_explicit_flags={}), configuration)

    # GPU 0 is SM89 (wrong arch), GPU 1 is SM120 but nearly full, GPU 2 is SM120 and free.
    host = Host(
        gpus=(
            planning.Gpu(0, "RTX 4090", "GPU-0", 24 * GIB, 23 * GIB, (8, 9)),
            planning.Gpu(1, "RTX PRO 6000", "GPU-1", 96 * GIB, 2 * GIB, (12, 0)),
            planning.Gpu(2, "RTX PRO 6000", "GPU-2", 96 * GIB, 90 * GIB, (12, 0)),
        ),
        restriction=None,
    )
    selected = select_rebuild_gpus(
        configuration,
        model,
        host,
        importer=imp,
        parameters=params,
        explicit_flags=explicit,
        gpus_arg=None,
    )
    assert selected == "2"

    # Host with no matching SM120 GPU fails with CapacityError.
    sm89_only = Host(
        gpus=(planning.Gpu(0, "RTX 4090", "GPU-0", 24 * GIB, 23 * GIB, (8, 9)),),
        restriction=None,
    )
    with pytest.raises(CapacityError, match="SM120"):
        select_rebuild_gpus(
            configuration,
            model,
            sm89_only,
            importer=imp,
            parameters=params,
            explicit_flags=explicit,
            gpus_arg=None,
        )

    # Mixed-architecture explicit TP=2 plan is rejected even when GPU 0 matches SM120.
    tp2_imp = _StubImporter(
        preparation=imp.preparation,
        tensor_parallel=2,
    )
    fake_plan = SimpleNamespace(
        gpus=(
            planning.Gpu(0, "RTX PRO 6000", "GPU-0", 96 * GIB, 90 * GIB, (12, 0)),
            planning.Gpu(1, "RTX 4090", "GPU-1", 24 * GIB, 23 * GIB, (8, 9)),
        )
    )
    with pytest.raises(UsageError, match="incompatible GPU"):
        check_rebuild_gpu_architectures(fake_plan, tp2_imp)


def test_resolve_rebuild_parameters_clears_roce_flags_for_single_host_rebuild(tmp_path):
    from ignition.preparation.bootstrap import validate_host_topology

    recipe = _fixture_recipe()
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")
    configuration = Configuration.load(cfg_path)

    for roce_flag in ("roce_ring", "roce_chain"):
        imp = _StubImporter(
            preparation={
                "version": 1,
                "recipe": "fixture_rebuild",
                "checkpoint_repository": "example/Fixture-Rebuild",
                "checkpoint_revision": "0123456789abcdef0123456789abcdef01234567",
                "local_checkpoint": False,
                "parameters": [
                    {"key": "max_concurrency", "scope": "deployment", "value": 8},
                    {"key": roce_flag, "scope": "deployment", "value": True},
                ],
            }
        )
        model = resolve_rebuild_model(imp, recipes=(recipe,))
        resolved, _ = resolve_rebuild_parameters(model, imp, SimpleNamespace(_explicit_flags={}), configuration)
        assert resolved.multi_host is False
        assert resolved.roce_ring is False
        assert resolved.roce_chain is False
        validate_host_topology(resolved.roce_ring, resolved.roce_chain, None)


def test_resolve_rebuild_model_matches_multi_checkpoint_by_repo_and_served_name():
    small = Checkpoint(
        alias="fixture-8b",
        repository="example/Fixture-8B",
        revision="1111111111111111111111111111111111111111",
        architecture="FixtureModel",
        stored_bytes=16 * GIB,
        device_bytes=16 * GIB,
        served_model_name="Fixture-8B",
    )
    large = Checkpoint(
        alias="fixture-32b",
        repository="example/Fixture-32B",
        revision="2222222222222222222222222222222222222222",
        architecture="FixtureModel",
        stored_bytes=64 * GIB,
        device_bytes=64 * GIB,
        served_model_name="Fixture-32B",
    )
    recipe = Recipe(
        name="fixture_multi",
        served_model_name="Fixture",
        checkpoints=(small, large),
        context=65536,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=4, max_concurrency_limit=32, prefill_chunk=4096),
        ranks=MappingProxyType({1: RankCosts(64 * MIB, 2 * MIB, 1 * GIB)}),
        prepare=lambda *args, **kwargs: None,
        rebuild=lambda *args, **kwargs: None,
        usage=lambda _prepared: (),
        sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
    )

    # Same Hub repository with an unpinned revision still inherits the 32B checkpoint metadata.
    unpinned_rev = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_multi",
            "checkpoint_repository": "example/Fixture-32B",
            "checkpoint_revision": "3333333333333333333333333333333333333333",
            "local_checkpoint": False,
            "parameters": [],
        },
        contract={"served_names": ["Fixture-32B"], "max_sequence_tokens": 65536},
    )
    resolved_hub = resolve_rebuild_model(unpinned_rev, recipes=(recipe,))
    assert resolved_hub.checkpoint.alias == "fixture-32b"
    assert resolved_hub.checkpoint.device_bytes == 64 * GIB
    assert resolved_hub.checkpoint.revision == "3333333333333333333333333333333333333333"

    # Local checkpoint matches uniquely by served_name rather than falling back to checkpoints[0].
    local_32b = _StubImporter(
        preparation={
            "version": 1,
            "recipe": "fixture_multi",
            "checkpoint_repository": "/tmp/local 32b (rev2)",
            "checkpoint_revision": "",
            "local_checkpoint": True,
            "parameters": [],
        },
        contract={"served_names": ["Fixture-32B"], "max_sequence_tokens": 65536},
    )
    resolved_local = resolve_rebuild_model(local_32b, recipes=(recipe,))
    assert resolved_local.checkpoint.alias == "fixture-32b"
    assert resolved_local.checkpoint.device_bytes == 64 * GIB
    assert resolved_local.directory is not None


def test_rebuild_cli_rejects_invalid_tensor_parallel_and_handles_bad_config_help(tmp_path, capsys):
    recipe = _fixture_recipe()
    for bad_tp in ("-1", "0", "5000000000", "abc"):
        with pytest.raises(UsageError, match="--tensor-parallel must be a positive 32-bit integer"):
            parse_args(["rebuild", "some-core", "--tensor-parallel", bad_tp], recipes=(recipe,))

    missing_cfg = tmp_path / "does-not-exist.toml"
    with pytest.raises(SystemExit) as exc:
        parse_args(
            ["rebuild", str(tmp_path / "missing-core"), "--config", str(missing_cfg), "--help"],
            recipes=(recipe,),
        )
    assert exc.value.code == 0
    assert "CORE" in capsys.readouterr().out


def test_rebuild_allows_non_repo_local_model_identity_when_repo_id_omitted(tmp_path, monkeypatch):
    from ignition.cli import rebuild as rebuild_mod

    recipe = _fixture_recipe()
    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text("")

    class _LocalIdentityImporter(_StubImporter):
        def __init__(self):
            super().__init__(
                preparation={
                    "version": 1,
                    "recipe": "fixture_rebuild",
                    "checkpoint_repository": "/tmp/local model (v2)",
                    "checkpoint_revision": "",
                    "local_checkpoint": True,
                    "parameters": [{"key": "max_concurrency", "scope": "deployment", "value": 4}],
                }
            )
            self.model_identity = "local model (v2)"

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return None

    sentinel = RuntimeError("reached GPU selection")
    monkeypatch.setattr(rebuild_mod.PreparedWeightImporter, "open", classmethod(lambda cls, *a, **k: _LocalIdentityImporter()))
    monkeypatch.setattr(rebuild_mod, "_rebuild_publisher", lambda *_a, **_k: SimpleNamespace())
    monkeypatch.setattr(rebuild_mod, "resolve_rebuild_model", lambda imp, **_k: resolve_rebuild_model(imp, recipes=(recipe,)))
    monkeypatch.setattr(rebuild_mod.Host, "discover", classmethod(lambda cls: (_ for _ in ()).throw(sentinel)))

    args = SimpleNamespace(
        core="dummy",
        config=cfg_path,
        output=tmp_path / "out-core",
        form="directory",
        deployment=None,
        tensor_parallel=None,
        publisher_keys=[],
        development_publisher=None,
        repo_id=None,
        official_source=None,
        gpus=None,
        tuning_gpus=None,
        verbose=False,
        _explicit_flags={},
    )
    with pytest.raises(RuntimeError, match="reached GPU selection"):
        run_rebuild(args)
