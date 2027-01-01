# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Rebuild a signed runtime core for a new serving profile from its `PreparedWeightCatalog`."""

from __future__ import annotations

from contextlib import suppress
from dataclasses import replace
import json
from pathlib import Path
import sys
import traceback
import uuid

from ignition import planning
from ignition.declaration import Checkpoint, Recipe
from ignition.errors import CapacityError, FlareError, PreparationError, UsageError
from ignition.parameters import ParameterContext, RecipeParameters, explicit_flags_from_args
from ignition.preparation.prepared_weights import PreparedWeightImporter
from ignition.registry import ResolvedModel, current_recipes

from . import environment
from .config import Configuration
from .preparation import Host, automatic_gpus, derive
from .publishing import _public_profiles, validate_repository
from .serve import (
    _assemble_and_install_unified,
    _check_host_shape,
    _checkpoint_fabric,
    _child_tuning_gpus_arg,
    _exhausted,
    _finish_cli_storage,
    _keep_reserve,
    _parse_tp_sizes,
    _preflight_weight_reuse,
    _publisher,
    _run_unified_child,
    _run_unified_deployment_child,
    _server_options,
    _unified_child_invocation,
    _unified_sigterm_guard,
)


def _rebuild_server_options(configuration, model, plan, prepared, manifest) -> dict:
    """Build export server options for a rebuilt core while preserving audio-input body headroom."""
    options = _server_options(configuration, model, plan, prepared=prepared)
    options.pop("api_key", None)
    options["preparation_manifest"] = manifest
    return options


class _RebuildHostConfiguration:
    """Expose only host-local preparation limits so source-core parameters stay inherited."""

    def __init__(self, configuration: Configuration):
        self._configuration = configuration
        self.reserve_bytes = configuration.reserve_bytes

    def max_concurrency(self, _alias: str, default: int):
        from types import SimpleNamespace

        return SimpleNamespace(value=default, source="default")

    def get(self, key: str, override=None):
        from types import SimpleNamespace

        if key == "preparation.compile_workers":
            return self._configuration.get(key, override)
        return SimpleNamespace(value=None, source="default")


def resolve_rebuild_model(
    importer: PreparedWeightImporter,
    *,
    recipes=None,
) -> ResolvedModel:
    """Resolve the active `Recipe` and `Checkpoint` from a verified core's `PreparationManifest`."""
    active = tuple(current_recipes() if recipes is None else recipes)
    preparation = importer.preparation
    if preparation is None:
        raise UsageError(
            "source core carries no PreparationManifest; cannot identify the recipe for rebuild"
        )
    recipe_name = str(preparation.get("recipe", "")).strip()
    if not recipe_name:
        raise UsageError("source core PreparationManifest declares no recipe name")

    recipe: Recipe | None = next((item for item in active if item.name == recipe_name), None)
    if recipe is None:
        available = ", ".join(item.name for item in active)
        detail = f"registered recipes: {available}" if available else "no model recipes are registered in this CLI"
        raise UsageError(f"source core requires recipe {recipe_name!r}, which is not registered ({detail})")

    repo = str(preparation.get("checkpoint_repository", "") or importer.model_identity)
    revision = str(preparation.get("checkpoint_revision", ""))
    local_checkpoint = bool(preparation.get("local_checkpoint", False))

    matched: Checkpoint | None = None
    if not local_checkpoint:
        for candidate in recipe.checkpoints:
            same_repo = (
                candidate.repository == repo
                if Path(candidate.repository).is_absolute()
                else candidate.repository.casefold() == repo.casefold()
            )
            if same_repo and (not revision or candidate.revision == revision):
                matched = candidate
                break

    if matched is None:
        contract = importer.serving_contract or {}
        served_names = contract.get("served_names") or ()
        served_name = str(served_names[0]) if served_names else recipe.served_model_name
        raw_context = contract.get("max_sequence_tokens")
        valid_context: int | None = None
        if (
            type(raw_context) is int
            and 64 <= raw_context < 2**31
            and raw_context % 64 == 0
            and (recipe.page_tokens == 0 or raw_context % recipe.page_tokens == 0)
        ):
            valid_context = raw_context
        decode_weight_bytes = int(contract.get("decode_weight_bytes") or 0)
        if recipe.checkpoints:
            base: Checkpoint | None = None
            if not local_checkpoint:
                for candidate in recipe.checkpoints:
                    same_repo = (
                        candidate.repository == repo
                        if Path(candidate.repository).is_absolute()
                        else candidate.repository.casefold() == repo.casefold()
                    )
                    if same_repo:
                        base = candidate
                        break
            if base is None and served_names:
                name_matches = [
                    candidate
                    for candidate in recipe.checkpoints
                    if recipe.served_name(candidate).casefold() == served_name.casefold()
                ]
                if len(name_matches) == 1:
                    base = name_matches[0]
            if base is None:
                base = recipe.checkpoints[0]
            # Do not clamp the checkpoint context down to a page-limited source contract;
            # only widen when the source core declared a larger context than the fallback base.
            base_ctx = recipe.base_context(base)
            context = (
                valid_context
                if valid_context is not None and valid_context > base_ctx
                else base.context
            )
            matched = replace(
                base,
                repository=repo,
                revision="" if local_checkpoint else revision,
                served_model_name=served_name,
                context=context,
                decode_weight_bytes=decode_weight_bytes or base.decode_weight_bytes,
            )
        else:
            context = (
                valid_context
                if valid_context is not None and valid_context > recipe.context
                else None
            )
            matched = Checkpoint(
                alias=recipe.name,
                repository=repo,
                revision="" if local_checkpoint else revision,
                architecture="",
                stored_bytes=0,
                device_bytes=0,
                decode_weight_bytes=decode_weight_bytes,
                served_model_name=served_name,
                context=context,
            )

    directory = Path(repo) if local_checkpoint else None
    return ResolvedModel(recipe=recipe, checkpoint=matched, directory=directory)


def resolve_rebuild_parameters(
    model: ResolvedModel,
    importer: PreparedWeightImporter,
    args,
    configuration: Configuration,
    *,
    multi_host: bool = False,
    tp_sizes: tuple[int, ...] = (),
) -> tuple[RecipeParameters, frozenset[str]]:
    """Hydrate baseline parameters from `PreparationManifest` and overlay explicit CLI flags."""
    explicit = explicit_flags_from_args(args)
    source_values = importer.preparation_parameters()
    base_params = model.recipe.parameters.from_manifest(source_values)

    if base_params.speculation is None and model.recipe.parameters.speculation is not None:
        probe_ctx = ParameterContext(
            recipe=model.recipe,
            checkpoint=model.checkpoint,
            root=model.recipe.parameters,
            defaults=model.recipe.parameters,
            world_size=importer.tensor_parallel,
            explicit_flags=explicit,
            command="rebuild",
        )
        spec_flags = model.recipe.parameters.explicit_speculation_flags(args, probe_ctx)
        if spec_flags:
            raise UsageError(
                f"source core has no draft weights; {', '.join(spec_flags)} cannot enable speculation during rebuild"
            )
        if getattr(args, "no_mtp", False):
            # `--no-mtp` is a harmless confirmation when the source core already omits draft weights.
            args = replace(args, no_mtp=False) if hasattr(args, "__dataclass_fields__") else args
            if hasattr(args, "no_mtp"):
                args.no_mtp = False

    host_config = _RebuildHostConfiguration(configuration)
    context = ParameterContext(
        recipe=model.recipe,
        checkpoint=model.checkpoint,
        root=base_params,
        defaults=model.recipe.parameters,
        world_size=importer.tensor_parallel,
        tp_sizes=tuple(tp_sizes),
        explicit_flags=explicit,
        command="rebuild",
    )
    if type(base_params).resolve is RecipeParameters.resolve:
        resolved, effective_explicit = base_params._resolve_with_explicit(
            args, host_config, model.checkpoint.alias, context,
        )
    else:
        resolved = base_params.resolve(args, host_config, model.checkpoint.alias, context)
        effective_explicit = context.explicit_flags
    if multi_host:
        if not resolved.multi_host:
            resolved = replace(resolved, multi_host=True)
    elif resolved.multi_host or resolved.roce_ring or resolved.roce_chain:
        resolved = replace(resolved, multi_host=False, roce_ring=False, roce_chain=False)
    resolved.validate(
        replace(
            context,
            root=resolved,
            defaults=model.recipe.parameters,
            explicit_flags=effective_explicit,
        )
    )
    return resolved, effective_explicit


def _format_architecture(capability: tuple[int, ...]) -> str:
    if len(capability) == 2:
        return f"SM{capability[0]}{capability[1]}"
    return str(capability)


def select_rebuild_gpus(
    configuration: Configuration,
    model: ResolvedModel,
    host: Host,
    *,
    importer: PreparedWeightImporter,
    parameters: RecipeParameters,
    explicit_flags: frozenset[str],
    gpus_arg: str | None,
    lcm_shards: int | None = None,
) -> str:
    """Resolve explicit or architecture-matched default `--gpus` indices for rebuild."""
    target_tp = importer.tensor_parallel
    target_arch = tuple(importer.architecture)
    if gpus_arg is not None:
        selected = planning.parse_gpus(gpus_arg)
        if len(selected) != target_tp:
            raise UsageError(
                f"source deployment {importer.deployment_id!r} has tensor_parallel={target_tp}; "
                f"--gpus {gpus_arg!r} selects {len(selected)} GPU(s)"
            )
        return gpus_arg

    matching = [
        gpu
        for gpu in host.gpus
        if tuple(gpu.capability) == target_arch
    ]
    if len(matching) < target_tp:
        raise CapacityError(
            f"source deployment requires {target_tp} {_format_architecture(target_arch)} GPU(s), "
            f"but only {len(matching)} matching visible GPU(s) were found"
        )
    return automatic_gpus(
        configuration, model, matching, target_tp, parameters=parameters,
        explicit_flags=explicit_flags, lcm_shards=lcm_shards,
    )


def check_rebuild_gpu_architectures(plan: planning.Plan, importer: PreparedWeightImporter) -> None:
    """Require every selected serving GPU to match the source deployment's SM architecture."""
    target_arch = tuple(importer.architecture)
    mismatched = [
        f"GPU {gpu.index} ({_format_architecture(tuple(gpu.capability))})"
        for gpu in plan.gpus
        if tuple(gpu.capability) != target_arch
    ]
    if mismatched:
        raise UsageError(
            f"source deployment targets {_format_architecture(target_arch)}; "
            f"incompatible GPU(s): {', '.join(mismatched)}"
        )


def _rebuild_publisher(configuration: Configuration, args, importer: PreparedWeightImporter):
    """Build the signing publisher, preserving the authenticated source core's license."""
    from ignition.preparation.model_card import License

    signer = _publisher(configuration, args)
    pub = importer.publisher
    license_name = str(pub.get("license_name", "") or "")
    license_link = str(pub.get("license_link", "") or "")
    if license_name:
        signer = replace(signer, license=License(name=license_name, link=license_link))
    return signer


def _rebuild_unified(
    args,
    tp_sizes: tuple[int, ...],
    *,
    runner=_run_unified_child,
    session_factory=None,
) -> int:
    """Rebuild multiple TP deployments (e.g. `--tp 3,4`) into one unified LCM core."""
    import math
    import shutil
    import tempfile
    from ignition import development
    from ignition.parameters import parse_tp_int_schedule, validate_tp_int_schedule
    from ignition.progress import StartupProgress, phase

    if getattr(args, "reuse_weights", False):
        raise UsageError("--reuse-weights cannot accompany unified multi-TP rebuild")
    form = getattr(args, "form", "directory")
    destination = getattr(args, "output", None)
    if form == "packed" and destination is None:
        raise UsageError("--form packed requires --output")
    if destination is not None and Path(destination).exists():
        raise UsageError(f"destination already exists: {destination}")

    configuration = Configuration.load(args.config)
    cache = configuration.directory("core_cache")
    profiles = _public_profiles(args, configuration)
    ranks = int(getattr(args, "ranks", 1) or 1)
    multi_host = ranks > 1
    if multi_host and getattr(args, "compile_gpus", None) is not None:
        raise UsageError("--compile-gpus applies to local preparation; multi-host ranks retain their sharding")
    if multi_host and getattr(args, "tuning_gpus", None) is not None:
        raise UsageError("--tuning-gpus applies to local preparation; multi-host ranks tune on their own GPU")
    max_tp = max(tp_sizes)
    lcm_shards = math.lcm(*tp_sizes)
    raw_argv = getattr(args, "_raw_argv", None)
    if not raw_argv:
        raise UsageError("unified rebuild requires CLI argv tokens")

    progress = StartupProgress()
    publisher = None
    repository = None
    first_model = None
    with phase(progress, "Authenticate unified source deployments") as stage:
        for tp in tp_sizes:
            try:
                with PreparedWeightImporter.open(
                    args.core,
                    profiles=profiles,
                    cache=cache,
                    tensor_parallel=tp,
                    verify_payloads=False,
                    load_payloads=False,
                    load_ranks=False,
                ) as imp:
                    model = resolve_rebuild_model(imp)
                    if model.recipe.rebuild is None:
                        raise UsageError(
                            f"recipe {model.recipe.name!r} does not implement prepared-weight rebuild"
                        )
                    if first_model is None:
                        first_model = model
                    if publisher is None:
                        publisher = _rebuild_publisher(configuration, args, imp)
                    if repository is None:
                        repository = getattr(args, "repo_id", None) or model.recipe.export_repository
            except (ValueError, OSError) as error:
                raise UsageError(f"TP {tp}: {error}") from error
        stage.update(" + ".join(f"tp{tp}" for tp in tp_sizes) + f" · LCM={lcm_shards}")

    max_concurrency_schedule = None
    raw_mc = getattr(args, "max_concurrency", None)
    if isinstance(raw_mc, str) and ":" in raw_mc:
        assert first_model is not None
        parsed_mc = parse_tp_int_schedule(
            raw_mc,
            flag="--max-concurrency",
            min_value=1,
            max_value=first_model.recipe.parameters.max_concurrency_limit,
        )
        if isinstance(parsed_mc, dict):
            validate_tp_int_schedule(parsed_mc, tp_sizes=tp_sizes, flag="--max-concurrency")
            max_concurrency_schedule = parsed_mc

    if repository:
        validate_repository(repository)
    assert publisher is not None
    if publisher.development:
        development.profile(configuration, publisher)

    host = Host.discover()
    session = None
    rendezvous_host: str | None = None
    local_gpu_index = 0
    gpu_pool: tuple[int, ...] = ()
    if multi_host:
        from ignition.preparation.host_ranks import (
            HostSessionRendezvous,
            local_topology,
            parse_address,
            source_identity,
        )

        if getattr(args, "rendezvous", None) is None:
            raise UsageError("--ranks greater than one requires --rendezvous ADDRESS:PORT for the peer hosts")
        if max_tp > ranks:
            raise UsageError(f"max --tp {max_tp} exceeds --ranks {ranks}")
        selected = planning.parse_gpus(args.gpus or "0")
        if len(selected) != 1 or selected[0] >= len(host.gpus):
            raise UsageError("multi-host ranks each use one GPU; --gpus names this host's")
        local_gpu_index = selected[0]
        rendezvous_host, _ = parse_address(args.rendezvous)
        token_file = (
            str(args.checkpoint_token_file)
            if getattr(args, "checkpoint_token_file", None) is not None
            else configuration.get("preparation.checkpoint_token_file").value
        )
        factory = HostSessionRendezvous if session_factory is None else session_factory
        session = factory(
            args.rendezvous,
            ranks,
            identity=source_identity(),
            topology=local_topology(host.gpus[local_gpu_index]),
            checkpoint_token_file=token_file,
        )
    else:
        if args.gpus:
            gpu_pool = planning.parse_gpus(args.gpus)
            if len(gpu_pool) < max_tp:
                raise UsageError(f"--gpus {args.gpus!r} provides {len(gpu_pool)} GPU(s), fewer than max --tp {max_tp}")
        else:
            if len(host.gpus) < max_tp:
                raise CapacityError(f"host has {len(host.gpus)} visible GPU(s), fewer than max --tp {max_tp}")

    arg_arities = dict(getattr(args, "_option_arities", {}))
    staging_parent = configuration.directory("export_staging") or cache
    staging_parent.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.mkdtemp(prefix=".unified-rebuild-", dir=staging_parent))
    with _unified_sigterm_guard(multi_host) as terminated_signal:
        try:
            if session is not None:
                with phase(progress, "Wait for tensor-parallel hosts") as stage:
                    session.accept(report=stage.update)

            atom_dir = work_dir / "atoms"
            atom_dir.mkdir(parents=True, exist_ok=True)
            child_dirs: list[Path] = []
            ordered_tps = tuple(sorted(tp_sizes, reverse=True))
            cli_compile_workers = getattr(args, "compile_workers", None)
            if cli_compile_workers is not None and cli_compile_workers < 1:
                raise UsageError("--compile-workers must be a positive integer")
            cw_setting = configuration.get("preparation.compile_workers", cli_compile_workers)
            compile_workers = (
                None
                if cw_setting.source == "default" or not cw_setting.value
                else int(cw_setting.value)
            )
            for idx, tp in enumerate(ordered_tps):
                job_label = f"tp{tp}"
                strip_flags = {
                    "--output",
                    "--form",
                    "--tensor-parallel",
                    "--deployment",
                    "--_export-destination",
                }
                extra_args = ["--tensor-parallel", str(tp)]
                if max_concurrency_schedule is not None:
                    strip_flags.add("--max-concurrency")
                    if tp in max_concurrency_schedule:
                        extra_args.extend(["--max-concurrency", str(max_concurrency_schedule[tp])])
                tp_gpus_arg = None if not gpu_pool else ",".join(str(g) for g in gpu_pool[:tp])
                child_tuning_gpus_arg = (
                    None
                    if tp_gpus_arg is None
                    else _child_tuning_gpus_arg(
                        getattr(args, "tuning_gpus", None),
                        tp_gpus_arg,
                        tp,
                        host,
                        compile_workers=compile_workers,
                    )
                )
                child_dir = work_dir / f"{idx:02d}-{job_label}"
                with _unified_child_invocation(
                    raw_argv,
                    arities=arg_arities,
                    child_dir=child_dir,
                    atom_dir=atom_dir,
                    lcm_shards=lcm_shards,
                    strip_flags=strip_flags,
                    extra_args=extra_args,
                    multi_host=multi_host,
                    child_world=tp if multi_host else None,
                    rendezvous_host=rendezvous_host,
                    local_gpu_index=local_gpu_index,
                    tp=tp,
                    tp_gpus_arg=tp_gpus_arg,
                    child_tuning_gpus_arg=child_tuning_gpus_arg,
                    apply_tuning_gpus=True,
                    runner=runner,
                ) as (cmd, child_rendezvous, child_sock):
                    with phase(progress, f"Rebuild {job_label} deployment", live=False) as stage:
                        _run_unified_deployment_child(
                            cmd,
                            job_label=job_label,
                            action="rebuild",
                            child_world=tp if multi_host else None,
                            child_rendezvous=child_rendezvous,
                            child_sock=child_sock,
                            session=session,
                            runner=runner,
                            terminated_signal=terminated_signal,
                        )
                        stage.update(job_label)
                child_dirs.append(child_dir)

            if session is not None:
                session.finish()

            _, installed = _assemble_and_install_unified(
                args,
                configuration,
                child_dirs=child_dirs,
                atom_dir=atom_dir,
                work_dir=work_dir,
                publisher=publisher,
                cache=cache,
                progress=progress,
                destination=destination,
                form=form,
            )
            if destination is not None:
                print(f"Rebuilt core: {destination}")
                return 0
            assert installed is not None
            print(f"Rebuilt cache entry: {installed.entry_path}")
            if repository:
                print(f"Hugging Face target: {repository}")
            return 0
        except BaseException:
            if session is not None:
                session.abort()
            raise
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


def rebuild(args) -> int:
    """Rebuild a signed runtime core for new serving-profile options without the source checkpoint."""
    from ignition.preparation.core_snapshot import export_options
    from ignition.preparation.rebuild_manifest import from_plan
    from ignition.progress import StartupProgress, phase

    session_parent_pid = getattr(args, "session_parent_pid", None)
    if session_parent_pid is not None:
        from ignition.preparation.host_ranks import bind_parent_death_signal

        if not bind_parent_death_signal(int(session_parent_pid)):
            return 1

    ranks = int(getattr(args, "ranks", 1) or 1)
    multi_host = ranks > 1
    _check_host_shape(args)
    _checkpoint_fabric(args)
    if multi_host:
        if getattr(args, "rendezvous", None) is None:
            raise UsageError("--ranks greater than one requires --rendezvous ADDRESS:PORT for the peer hosts")
        if getattr(args, "tuning_gpus", None) is not None:
            raise UsageError("--tuning-gpus applies to local preparation; multi-host ranks retain their sharding")
        if getattr(args, "compile_gpus", None) is not None:
            raise UsageError("--compile-gpus applies to local preparation; multi-host ranks retain their sharding")

    tp_sizes = _parse_tp_sizes(getattr(args, "tp", None))
    if tp_sizes and (
        getattr(args, "deployment", None) is not None
        or getattr(args, "tensor_parallel", None) is not None
    ):
        raise UsageError("--tp cannot be combined with --deployment or --tensor-parallel")
    if len(tp_sizes) > 1:
        return _rebuild_unified(args, tp_sizes)
    if len(tp_sizes) == 1:
        args.tensor_parallel = tp_sizes[0]

    class Progress(StartupProgress):
        def __call__(self, message):
            super().__call__(message)
            if args.verbose:
                self.console.print(f"  {message}", style="dim", highlight=False)

    form = getattr(args, "form", "directory")
    destination = getattr(args, "export_destination", None) or getattr(args, "output", None)
    lcm_shards = getattr(args, "lcm_shards", None)
    lcm_atom_dir = getattr(args, "lcm_atom_dir", None)
    if form == "packed" and destination is None:
        raise UsageError("--form packed requires --output")
    if destination is not None and Path(destination).exists():
        raise UsageError(f"destination already exists: {destination}")

    configuration = Configuration.load(args.config)
    cache = configuration.directory("core_cache")
    profiles = _public_profiles(args, configuration)
    progress = Progress()

    with phase(progress, "Authenticate source core") as stage:
        try:
            importer = PreparedWeightImporter.open(
                args.core,
                profiles=profiles,
                cache=cache,
                deployment=getattr(args, "deployment", None),
                tensor_parallel=getattr(args, "tensor_parallel", None),
                verify_payloads=True,
                load_payloads=True,
            )
        except (ValueError, OSError) as error:
            raise UsageError(str(error)) from error
        stage.update(
            f"{importer.model_identity} · deployment {importer.deployment_id} · TP {importer.tensor_parallel}"
        )

    with importer:
        publisher = _rebuild_publisher(configuration, args, importer)
        model = resolve_rebuild_model(importer)
        if model.recipe.rebuild is None:
            raise UsageError(
                f"recipe {model.recipe.name!r} does not implement prepared-weight rebuild"
            )
        repository = getattr(args, "repo_id", None) or model.recipe.export_repository
        if repository:
            validate_repository(repository)
        if multi_host and ranks != importer.tensor_parallel:
            raise UsageError(
                f"source deployment {importer.deployment_id!r} has tensor_parallel={importer.tensor_parallel}; "
                f"--ranks {ranks} disagrees"
            )
        parameters, explicit_flags = resolve_rebuild_parameters(
            model, importer, args, configuration, multi_host=multi_host, tp_sizes=tp_sizes,
        )
        from ignition.preparation.core_storage import CoreStorage, close_prepared_on_error

        rendezvous = None
        rendezvous_owned = False
        try:
            if multi_host:
                from ignition.preparation.host_ranks import (
                    HostRendezvous,
                    local_topology,
                    source_identity,
                    topology_gpu,
                )

                host = Host.discover()
                selected = planning.parse_gpus(args.gpus or "0")
                if len(selected) != 1 or selected[0] >= len(host.gpus):
                    raise UsageError("multi-host ranks each use one GPU; --gpus names this host's")
                local = (host.gpus[selected[0]],)
                rendezvous = HostRendezvous(
                    args.rendezvous,
                    ranks,
                    identity=source_identity(),
                    topology=local_topology(local[0]),
                    checkpoint_fabric=_checkpoint_fabric(args),
                    checkpoint_token_file=(
                        str(args.checkpoint_token_file)
                        if getattr(args, "checkpoint_token_file", None) is not None
                        else configuration.get("preparation.checkpoint_token_file").value
                    ),
                    b12x_environment=model.recipe.b12x_environment,
                    listener_fd=getattr(args, "rendezvous_fd", None),
                )
                rendezvous_owned = True
                with phase(progress, "Wait for tensor-parallel hosts") as stage:
                    topologies = rendezvous.accept(report=stage.update)
                gpus = tuple(topology_gpu(topology, index) for index, topology in enumerate(topologies))
                plan = planning.plan(
                    model.recipe,
                    model.checkpoint,
                    gpus,
                    selected=tuple(range(len(gpus))),
                    parameters=parameters,
                    reserve_bytes=configuration.reserve_bytes,
                    explicit_flags=explicit_flags,
                    lcm_shards=lcm_shards,
                )
                if plan.world_size != importer.tensor_parallel:
                    raise UsageError(
                        f"planned world size {plan.world_size} disagrees with source deployment "
                        f"tensor_parallel={importer.tensor_parallel}"
                    )
                check_rebuild_gpu_architectures(plan, importer)
                local_gpus = local
            else:
                with phase(progress, "Select GPUs") as stage:
                    host = Host.discover()
                    gpus_arg = select_rebuild_gpus(
                        configuration,
                        model,
                        host,
                        importer=importer,
                        parameters=parameters,
                        explicit_flags=explicit_flags,
                        gpus_arg=args.gpus,
                        lcm_shards=lcm_shards,
                    )
                    tuning_gpus = args.tuning_gpus
                    if args.gpus is None and getattr(args, "export_destination", None) is not None:
                        # Unified children know the source architecture and serving order here.
                        tuning_gpus = _child_tuning_gpus_arg(
                            tuning_gpus, gpus_arg, importer.tensor_parallel, host,
                            compile_workers=parameters.compile_workers,
                        )
                    compile_gpus_arg = getattr(args, "compile_gpus", None)
                    plan = derive(
                        configuration,
                        model,
                        host,
                        gpus=gpus_arg,
                        parameters=parameters,
                        tuning_gpus=tuning_gpus,
                        **({"compile_gpus": compile_gpus_arg} if compile_gpus_arg is not None else {}),
                        explicit_flags=explicit_flags,
                        lcm_shards=lcm_shards,
                    )
                    if plan.world_size != importer.tensor_parallel:
                        raise UsageError(
                            f"planned world size {plan.world_size} disagrees with source deployment "
                            f"tensor_parallel={importer.tensor_parallel}"
                        )
                    check_rebuild_gpu_architectures(plan, importer)
                    indices = planning.format_gpus(gpu.index for gpu in plan.gpus)
                    restricted = "" if host.restriction is None else f" of CUDA_VISIBLE_DEVICES={host.restriction}"
                    parts = [f"GPU{'s' if plan.world_size > 1 else ''} {indices}{restricted}"]
                    parts.extend(plan.parameters.status_parts(plan.parameter_context))
                    if plan.tuning_gpus:
                        parts.append("tuning GPUs " + planning.format_gpus(gpu.index for gpu in plan.tuning_gpus))
                    if plan.compile_gpus:
                        parts.append("compile GPUs " + planning.format_gpus(gpu.index for gpu in plan.compile_gpus))
                    stage.update(" · ".join(parts))
                local_gpus = plan.gpus

            manifest = from_plan(model, plan)
            try:
                importer.validate_preparation_compatibility(
                    manifest,
                    world_size=plan.world_size,
                    architecture=plan.gpus[0].capability,
                )
            except ValueError as error:
                raise UsageError(str(error)) from error

            environment.apply(configuration, local_gpus, plan.recipe.b12x_environment)
            import flare_heliopause

            weight_source = None
            reuse_weights = None
            if getattr(args, "reuse_weights", False):
                try:
                    weight_source = flare_heliopause.export_reuse_weights(
                        str(cache), model.model_id, json.dumps(profiles),
                    )
                    _preflight_weight_reuse(weight_source, model, plan)
                    reuse_weights = json.loads(weight_source.metadata())
                except (ValueError, OSError) as error:
                    raise UsageError(str(error)) from error

            export_cache = None if (destination is not None and reuse_weights is None) else cache
            signals = flare_heliopause.CliSignals()
            signals.__enter__()
            storage = None
            prepared = None
            succeeded = False
            try:
                with export_options(
                    export_cache,
                    no_weights=reuse_weights is not None,
                    reuse_weights=reuse_weights,
                    kernel_cache=configuration.directory("kernel_cache"),
                    reserve_kv_codec_sms=getattr(model.recipe, "page_tokens", 0) > 0,
                    lcm_atom_dir=lcm_atom_dir,
                    lcm_shards=lcm_shards,
                ):
                    try:
                        from ignition.preparation.module_images import ModuleImages
                        from ignition.preparation.tuning_replicas import prepare_recipe
                        import torch

                        recorder = ModuleImages()
                        try:
                            with recorder:
                                torch.cuda.set_device(0)
                                storage = CoreStorage(
                                    world=plan.world_size,
                                    worker_sm_count=plan.worker_sm_count,
                                    local_ranks=1 if multi_host else plan.world_size,
                                )
                                with storage:
                                    rebuild_kwargs = {
                                        "compile_forwards": plan.parameters.compiled_forwards,
                                        "kernel_cache": configuration.directory("kernel_cache"),
                                        "progress": progress,
                                        "retain_graphs": True,
                                        "core_storage": storage,
                                    }
                                    if rendezvous is not None:
                                        rebuild_kwargs["ranks"] = rendezvous
                                        prepared = model.recipe.rebuild(
                                            importer,
                                            plan,
                                            **rebuild_kwargs,
                                        )
                                        rendezvous_owned = False
                                    else:
                                        prepared = prepare_recipe(
                                            model.recipe.rebuild,
                                            importer,
                                            plan,
                                            **rebuild_kwargs,
                                        )
                        except BaseException as error:
                            close_prepared_on_error(prepared, error)
                            raise
                    except FlareError:
                        raise
                    except MemoryError as error:
                        raise CapacityError(f"insufficient memory during model rebuild: {error}") from error
                    except Exception as error:  # noqa: BLE001 - Every other preparation failure maps to one exit code.
                        if args.verbose:
                            traceback.print_exc()
                        raise (
                            _exhausted(error, plan)
                            or PreparationError(f"rebuild failed: {type(error).__name__}: {error}")
                        ) from error

                    with prepared:
                        usage = model.recipe.usage(prepared)
                        _keep_reserve(plan, usage)
                        options = _rebuild_server_options(configuration, model, plan, prepared, manifest)
                        if multi_host:
                            with phase(progress, "Export rebuilt cores", live=False) as stage:
                                try:
                                    result = prepared.export(
                                        destination,
                                        options=options,
                                        export_id=uuid.uuid4().hex,
                                        images=recorder,
                                        storage=storage,
                                        publisher=publisher,
                                        staging=configuration.directory("export_staging"),
                                        progress=progress,
                                        form=form,
                                    )
                                except Exception as error:
                                    if args.verbose:
                                        traceback.print_exc()
                                    raise PreparationError(f"native core export failed: {error}") from error
                                stage.update(
                                    f"{destination if destination is not None else result.entry_path} ({plan.world_size} ranks)"
                                )
                        else:
                            from ignition.preparation.model_core import export_core

                            with phase(progress, "Export rebuilt core", live=False) as stage:
                                try:
                                    result = export_core(
                                        prepared,
                                        recorder,
                                        storage,
                                        destination,
                                        options=options,
                                        publisher=publisher,
                                        progress=progress,
                                        console=progress.console,
                                        staging=configuration.directory("export_staging"),
                                        form=form,
                                    )
                                except Exception as error:
                                    if args.verbose:
                                        traceback.print_exc()
                                    raise PreparationError(f"native core export failed: {error}") from error
                                stage.update(str(destination if destination is not None else result.entry_path))
                    succeeded = True
            finally:
                _finish_cli_storage(prepared, storage, signals, succeeded=succeeded)
        finally:
            if rendezvous_owned and rendezvous is not None:
                with suppress(Exception):
                    rendezvous.abort()

    if destination is not None:
        print(f"Rebuilt core: {destination}")
        return 0
    print(f"Rebuilt cache entry: {result.entry_path}")
    if repository:
        print(f"Hugging Face target: {repository}")
    return 0
