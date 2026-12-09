# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Core rebuild command: validate prepared-weight catalogs and rebuild graphs from signed cores."""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
import shutil
import tempfile
import traceback
from types import UnionType
from typing import Any, Union, get_args, get_origin

from ignition import planning
from ignition.errors import CapacityError, FlareError, PreparationError, UsageError
from ignition.parameters import (
    ParameterContext,
    ParameterGroup,
    ParameterScope,
    _dest_name,
    _is_arg_explicit,
    _is_enabled,
    _value_type,
    defer_adjust_resolved,
    explicit_flags_from_args,
)
from ignition.preparation.protection import License, Publisher
from ignition.preparation.weight_import import (
    CatalogValidationError,
    PreparedCoreCatalog,
    PreparedCoreSource,
    check_weight_scope_compatibility,
)
from ignition.registry import ResolvedModel, current_prog, current_recipes

from . import environment
from .config import Configuration
from .preparation import Host, derive
from .publishing import _public_profiles


def parse_architecture(raw: str | None) -> tuple[int, int] | None:
    """Parse an SM architecture selector such as '12.0' or 'sm12.0'/'12,0' -> (12, 0)."""
    if raw is None:
        return None
    text = raw.strip()
    if text.lower().startswith("sm"):
        text = text[2:]
    sep = "." if "." in text else ("," if "," in text else None)
    if sep is None:
        raise UsageError(f"invalid --architecture {raw!r}; expected MAJOR.MINOR (for example 12.0)")
    parts = text.split(sep)
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise UsageError(f"invalid --architecture {raw!r}; expected MAJOR.MINOR (for example 12.0)")
    return (int(parts[0]), int(parts[1]))


def _find_recipe(name: str):
    for recipe in current_recipes():
        if recipe.name == name:
            return recipe
    return None


def _repos_match(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if Path(left).is_absolute() or Path(right).is_absolute():
        return Path(left).resolve() == Path(right).resolve()
    return left.casefold() == right.casefold()


def _verify_checkpoint_assets_match(
    prepared_core: PreparedCoreSource,
    resolved: ResolvedModel,
    hub_cache: Path,
) -> None:
    """Fail closed if any authenticated core frontend asset is missing or differs in `--checkpoint`.

    Exported cores store logical asset names: `"tokenizer"` maps to `tokenizer.json`
    under `resolved.assets(hub_cache)` (honoring `CheckpointOverlay.assets_subdir`), while
    `"chat_template"` may carry `{%- mark -%}` annotations or `ignition edit` replacements
    that intentionally differ from raw checkpoint files.
    """
    from ignition.preparation.csf_checkpoint import inspect_mxfp4_csf
    from ignition.registry import _csf_container

    asset_dir = resolved.assets(hub_cache)
    if resolved.checkpoint.overlay is None:
        try:
            container = _csf_container(asset_dir)
            if container is not None:
                asset_dir = inspect_mxfp4_csf(asset_dir, container).metadata_path
        except (OSError, ValueError) as exc:
            raise CatalogValidationError(f"invalid --checkpoint {asset_dir}: {exc}") from exc
    for asset in prepared_core.catalog.assets:
        if asset.name == "chat_template":
            continue
        rel_name = "tokenizer.json" if asset.name == "tokenizer" else asset.name
        candidate = asset_dir / rel_name
        if candidate.is_symlink() or not candidate.is_file():
            raise CatalogValidationError(
                f"--checkpoint is missing authenticated source core asset {asset.name!r} "
                f"(expected {rel_name!r} under {asset_dir})"
            )
        expected = prepared_core.read_asset(asset.name)
        actual = candidate.read_bytes()
        if actual != expected:
            raise CatalogValidationError(
                f"--checkpoint asset {rel_name!r} differs from authenticated source core asset {asset.name!r}"
            )


def _resolve_rebuild_checkpoint(
    recipe,
    catalog: PreparedCoreCatalog,
    checkpoint_dir: Path | None,
    *,
    prepared_core: PreparedCoreSource | None = None,
    hub_cache: Path | None = None,
):
    """Resolve and verify a recipe Checkpoint record directly against `catalog`'s signed provenance."""
    repo = catalog.preparation.checkpoint_repository
    rev = catalog.preparation.checkpoint_revision

    declared_checkpoint = next(
        (
            cp
            for cp in recipe.checkpoints
            if _repos_match(cp.repository, repo)
            and (not rev or not cp.revision or cp.revision == rev)
        ),
        None,
    )

    if checkpoint_dir is not None:
        from ignition.registry import resolve

        cache = Path(".") if hub_cache is None else hub_cache
        resolved = resolve(str(checkpoint_dir), cache, recipes=(recipe,))
        if resolved.recipe.name != recipe.name:
            raise UsageError(
                f"checkpoint {checkpoint_dir} matched recipe {resolved.recipe.name!r}, "
                f"expected {recipe.name!r}"
            )
        is_ad_hoc_local_dir = (
            resolved.directory is not None
            and Path(resolved.checkpoint.repository).is_absolute()
            and Path(resolved.checkpoint.repository).resolve() == resolved.directory.resolve()
        )
        if not catalog.preparation.local_checkpoint and repo:
            if not is_ad_hoc_local_dir:
                if not _repos_match(resolved.checkpoint.repository, repo):
                    raise CatalogValidationError(
                        f"--checkpoint {checkpoint_dir} ({resolved.checkpoint.repository}) does not "
                        f"match source core repository ({repo})"
                    )
                if rev and resolved.checkpoint.revision != rev:
                    raise CatalogValidationError(
                        f"--checkpoint {checkpoint_dir} revision ({resolved.checkpoint.revision or 'unpinned'}) "
                        f"does not match source core revision ({rev})"
                    )
            elif (
                declared_checkpoint is not None
                and resolved.checkpoint.architecture != declared_checkpoint.architecture
            ):
                raise CatalogValidationError(
                    f"--checkpoint {checkpoint_dir} architecture ({resolved.checkpoint.architecture!r}) "
                    f"does not match source core checkpoint architecture ({declared_checkpoint.architecture!r})"
                )
        if prepared_core is not None:
            _verify_checkpoint_assets_match(prepared_core, resolved, cache)
        return resolved

    if not catalog.preparation.local_checkpoint:
        for checkpoint in recipe.checkpoints:
            if _repos_match(checkpoint.repository, repo) and (
                not rev or not checkpoint.revision or checkpoint.revision == rev
            ):
                return ResolvedModel(recipe=recipe, checkpoint=checkpoint, directory=None)

    if recipe.checkpoints:
        base = recipe.checkpoints[0]
        synthetic_repo = (
            (catalog.model_identity or base.repository)
            if catalog.preparation.local_checkpoint
            else (repo or base.repository)
        )
        synthetic_rev = "" if catalog.preparation.local_checkpoint else (rev or base.revision)
        synthetic = replace(
            base,
            repository=synthetic_repo,
            revision=synthetic_rev,
            served_model_name=(catalog.served_names[0] if catalog.served_names else base.served_model_name),
        )
        return ResolvedModel(recipe=recipe, checkpoint=synthetic, directory=None)
    raise UsageError(
        f"recipe {recipe.name!r} declares no checkpoints; supply --checkpoint PATH for metadata planning"
    )


def _reparse_for_recipe(args, recipe, checkpoint):
    """Re-parse the full CLI argv once against `recipe.parameters` via the shared dynamic parser."""
    from . import _parse_with_recipe_parser

    raw_argv = getattr(args, "_raw_argv", None)
    if not raw_argv:
        return args
    parsed = _parse_with_recipe_parser(
        raw_argv,
        command="rebuild",
        recipes=current_recipes(),
        prog=current_prog(),
        recipe=recipe,
        checkpoint=checkpoint,
        include_multi_host=False,
        raise_on_unknown=True,
    )
    parsed.command = "rebuild"
    return parsed


def _coerce_manifest_value(vtype: Any, current: Any, candidate: Any) -> tuple[bool, Any]:
    """Match and coerce a signed manifest value to a ParameterGroup field's expected Python type."""
    target_type = vtype if vtype in (bool, int, float, str) else type(current)
    if target_type is bool:
        return (isinstance(candidate, bool), candidate)
    if target_type is int:
        return (type(candidate) is int, candidate)
    if target_type is float:
        if isinstance(candidate, (int, float)) and type(candidate) is not bool:
            return (True, float(candidate))
        return (False, None)
    if target_type is str:
        return (isinstance(candidate, str), candidate)
    return (False, None)


def _allows_omitted_none(dc_field) -> bool:
    if dc_field.default is None:
        return True
    annotation = dc_field.type
    if not isinstance(annotation, str):
        return get_origin(annotation) in (UnionType, Union) and type(None) in get_args(annotation)

    # Postponed recipe annotations are data, not expressions to evaluate. Only
    # an outer nullable type permits omission (list[int | None] does not).
    def nullable(node):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return nullable(node.left) or nullable(node.right)
        if isinstance(node, ast.Subscript):
            name = ast.unparse(node.value)
            if name in ("Optional", "typing.Optional"):
                return True
            if name in ("Union", "typing.Union") and isinstance(node.slice, ast.Tuple):
                return any(nullable(member) for member in node.slice.elts)
        return isinstance(node, ast.Constant) and node.value is None

    try:
        return nullable(ast.parse(annotation, mode="eval").body)
    except SyntaxError:
        return False


def _seed_parameter_group(
    group: ParameterGroup,
    defaults_group: ParameterGroup | None,
    args: Any,
    signed_weight_params: dict[str, Any],
    context: ParameterContext,
    *,
    is_root: bool = False,
) -> ParameterGroup:
    """Recursively seed unpassed weight-scoped fields using `ParameterGroup` metadata.

    Operates on an already-resolved working copy (preserving `context.defaults`
    untouched) and refreshes `context.root` before recursing into subgroups so
    `enabled_attr` and `enabled_fn(group, context)` observe newly seeded values.
    """
    updates: dict[str, Any] = {}
    for dc_field, spec in group._param_fields():
        if not _is_enabled(group, spec, context):
            continue
        if spec.manifest_key is not None:
            key = spec.manifest_key
        elif group.manifest_prefix:
            key = f"{group.manifest_prefix}.{dc_field.name}"
        else:
            key = dc_field.name
        if key not in signed_weight_params:
            continue
        default_value = (
            getattr(defaults_group, dc_field.name)
            if defaults_group is not None and hasattr(defaults_group, dc_field.name)
            else getattr(group, dc_field.name)
        )
        vtype = _value_type(spec, default_value)
        if spec.cli:
            dest = _dest_name(dc_field, spec)
            is_store_true = (spec.negated_flag is not None or vtype is bool) and not spec.boolean_optional
            if _is_arg_explicit(args, dest, is_store_true=is_store_true):
                continue
        current = getattr(group, dc_field.name)
        candidate = signed_weight_params[key]
        if candidate is None:
            if current is not None and spec.omit_none and _allows_omitted_none(dc_field):
                updates[dc_field.name] = None
            continue
        matched, value = _coerce_manifest_value(vtype, current, candidate)
        if matched and value != current:
            updates[dc_field.name] = value

    if updates:
        try:
            current_group = replace(group, **updates)
        except (TypeError, ValueError) as exc:
            raise UsageError(
                f"signed preparation parameter value is incompatible with recipe "
                f"{group.__class__.__name__}: {exc}"
            ) from exc
    else:
        current_group = group
    eval_ctx = replace(context, root=current_group) if is_root else context

    for dc_field, subgroup in current_group._subgroups():
        sub_defaults = None
        if defaults_group is not None and hasattr(defaults_group, dc_field.name):
            candidate_defaults = getattr(defaults_group, dc_field.name)
            if isinstance(candidate_defaults, ParameterGroup):
                sub_defaults = candidate_defaults
        seeded_sub = _seed_parameter_group(
            subgroup,
            sub_defaults,
            args,
            signed_weight_params,
            eval_ctx,
            is_root=False,
        )
        if seeded_sub != subgroup:
            current_group = replace(current_group, **{dc_field.name: seeded_sub})
            if is_root:
                eval_ctx = replace(eval_ctx, root=current_group)

    return current_group


def _apply_subgroup_adjustments(
    root: ParameterGroup,
    node: ParameterGroup,
    context: ParameterContext,
    path: tuple[str, ...] = (),
) -> ParameterGroup:
    """Invoke `adjust_resolved` on every composed subgroup, matching `RecipeParameters.resolve`."""
    for dc_field, _ in node._subgroups():
        child_path = (*path, dc_field.name)
        subgroup: Any = root
        for attr in child_path:
            subgroup = getattr(subgroup, attr, None)
            if not isinstance(subgroup, ParameterGroup):
                subgroup = None
                break
        if subgroup is None:
            continue
        root = subgroup.adjust_resolved(root, replace(context, root=root))
        subgroup_after: Any = root
        for attr in child_path:
            subgroup_after = getattr(subgroup_after, attr, None)
            if not isinstance(subgroup_after, ParameterGroup):
                subgroup_after = None
                break
        if subgroup_after is not None:
            root = _apply_subgroup_adjustments(root, subgroup_after, context, child_path)
    return root


def _finalize_seeded_parameters(parameters: ParameterGroup, context: ParameterContext):
    """Run subgroup then root `adjust_resolved` hooks, normalize single-host, and validate."""
    ctx = replace(context, root=parameters)
    parameters = _apply_subgroup_adjustments(parameters, parameters, ctx)
    parameters = parameters.adjust_resolved(parameters, replace(ctx, root=parameters))
    if getattr(parameters, "multi_host", False):
        parameters = replace(parameters, multi_host=False)
    parameters.validate(replace(ctx, root=parameters))
    return parameters


def _seed_weight_parameters_from_manifest(
    parameters,
    args,
    catalog: PreparedCoreCatalog,
    *,
    context: ParameterContext | None = None,
):
    """Seed unpassed TARGET_WEIGHT / DRAFT_WEIGHT fields from the signed PreparationManifest.

    Seeds to a fixed point so fields gated by `enabled_attr` or `enabled_fn` become
    eligible once their controlling fields are seeded, preserving `context.defaults`
    untouched. Explicitly passed CLI flags always win so conflicting overrides fail closed.
    """
    if not isinstance(parameters, ParameterGroup):
        return parameters
    signed_weight_params: dict[str, Any] = {}
    signed_weight_params.update(catalog.preparation.parameters_by_scope("target_weight"))
    signed_weight_params.update(catalog.preparation.parameters_by_scope("draft_weight"))
    recorded_keys = {item.key for item in catalog.preparation.parameters}

    ctx = context or ParameterContext(
        root=parameters,
        defaults=parameters,
        explicit_flags=explicit_flags_from_args(args),
        command=getattr(args, "command", "rebuild"),
    )
    defaults_root = ctx.defaults if isinstance(ctx.defaults, ParameterGroup) else parameters
    seeded = parameters
    passes = 0
    while passes <= len(signed_weight_params):
        passes += 1
        pass_ctx = replace(ctx, root=seeded)
        # Use the serializer's effective scope: a subgroup can emit weight entries
        # with scopes different from its inherited CLI field declarations.
        for key, scope, _ in seeded.manifest_parameters(pass_ctx):
            if scope in (ParameterScope.TARGET_WEIGHT, ParameterScope.DRAFT_WEIGHT) and key not in recorded_keys:
                signed_weight_params[key] = None
        next_seeded = _seed_parameter_group(
            seeded,
            defaults_root,
            args,
            signed_weight_params,
            pass_ctx,
            is_root=True,
        )
        if next_seeded == seeded:
            break
        seeded = next_seeded
    else:
        raise CatalogValidationError(
            "weight parameter seeding from PreparationManifest did not converge"
        )
    return seeded


def _enforce_publisher_policy(output_publisher: Publisher, catalog: PreparedCoreCatalog) -> Publisher:
    """Prevent dev-to-prod trust escalation and preserve authenticated source license metadata."""
    src_pub = catalog.publisher
    if src_pub is not None:
        if src_pub.development and not output_publisher.development:
            raise UsageError(
                "cannot rebuild a development-signed core directly with a production signing key; "
                "rebuild with a development key and promote via `ignition sign`"
            )
        if src_pub.license_name:
            src_license = License(src_pub.license_name, src_pub.license_link)
            if output_publisher.license is None:
                output_publisher = replace(output_publisher, license=src_license)
            elif output_publisher.license.name == src_license.name and not output_publisher.license.link:
                # Local --checkpoint SPDX licenses omit the Hub URL; preserve the authenticated link.
                output_publisher = replace(output_publisher, license=src_license)
            elif output_publisher.license != src_license:
                raise UsageError(
                    f"rebuilt core license ({output_publisher.license.name!r}) conflicts with "
                    f"authenticated source core license ({src_license.name!r})"
                )
    return output_publisher


def _preserved_preparation_manifest(
    rebuilt_manifest: dict[str, Any],
    source_catalog: PreparedCoreCatalog,
    *,
    used_local_checkpoint: bool = False,
) -> dict[str, Any]:
    """Preserve authenticated source checkpoint provenance on rebuilt cores.

    When `--checkpoint PATH` supplies unverified local files during rebuild, mark
    `local_checkpoint=True` with an empty `checkpoint_revision` so rebuilt metadata
    never claims an unverified Hub revision.
    """
    preserved = dict(rebuilt_manifest)
    src = source_catalog.preparation
    if src.checkpoint_repository:
        preserved["checkpoint_repository"] = src.checkpoint_repository
    if src.local_checkpoint or used_local_checkpoint:
        preserved["local_checkpoint"] = True
        preserved["checkpoint_revision"] = ""
    else:
        preserved["local_checkpoint"] = False
        preserved["checkpoint_revision"] = src.checkpoint_revision
    return preserved


def _print_validation_report(
    catalog: PreparedCoreCatalog,
    *,
    recipe_matched: bool,
    recipe_supports_rebuild: bool,
    as_json: bool,
) -> None:
    unresolved_unavailable = {
        str(rank.rank): list(rank.unavailable)
        for rank in catalog.ranks
        if rank.unavailable
    }
    unresolved_count = sum(len(v) for v in unresolved_unavailable.values())
    summary: dict[str, Any] = catalog.summary()
    summary["catalog_structurally_valid"] = True
    summary["signatures_and_payloads_verified"] = True
    summary["recipe_registered"] = recipe_matched
    summary["recipe_supports_rebuild"] = recipe_supports_rebuild
    summary["unresolved_unavailable"] = unresolved_unavailable
    summary["unresolved_unavailable_count"] = unresolved_count
    if as_json:
        print(json.dumps(summary, indent=2, sort_keys=True))
        return
    arch = ".".join(map(str, catalog.architecture)) if catalog.architecture else "unknown"
    total_views = sum(len(r.views) for r in catalog.ranks)
    print(f"Verified prepared-weight catalog: {catalog.model_identity}")
    print(
        f"  Recipe: {catalog.preparation.recipe} | TP={catalog.tensor_parallel} | "
        f"SM={arch} | Views={total_views} | Unresolved unavailable={unresolved_count}"
    )
    if catalog.engram is not None:
        print(f"  Engram tables: {len(catalog.engram.tables)}")
    if not recipe_matched:
        print("  Recipe importer: not registered in this CLI (structural and digest check only)")
    elif not recipe_supports_rebuild:
        print("  Recipe importer: registered (no Recipe.rebuild handler declared)")
    elif unresolved_count:
        print("  Recipe importer: registered (unavailable inputs are resolved during full rebuild)")
    else:
        print("  Recipe importer: registered and ready")


def rebuild(args) -> int:
    """Validate a signed payload core's prepared-weight catalog and optionally rebuild its graphs."""
    from ignition.cli.serve import _exhausted, _keep_reserve, _publisher, _server_options, _serving_progress
    from ignition.preparation.core_snapshot import export_options
    from ignition.progress import phase

    configuration = Configuration.load(args.config)
    source_path = Path(args.core).expanduser()
    if not source_path.exists():
        raise UsageError(f"source core does not exist: {source_path}")

    validate_only = bool(getattr(args, "validate_only", False))
    destination: Path | None = getattr(args, "output", None)
    if destination is not None:
        destination = Path(destination).expanduser()
        if not validate_only and destination.exists():
            raise UsageError(f"destination already exists: {destination}")

    checkpoint_dir: Path | None = getattr(args, "checkpoint", None)
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir).expanduser()
        if not checkpoint_dir.is_dir():
            raise UsageError(f"--checkpoint directory does not exist: {checkpoint_dir}")

    architecture = parse_architecture(getattr(args, "architecture", None))
    tensor_parallel = getattr(args, "tensor_parallel", None)
    deployment = getattr(args, "deployment", None)
    gpus_arg = getattr(args, "gpus", None)
    if gpus_arg is not None:
        gpu_count = len(planning.parse_gpus(gpus_arg))
        if tensor_parallel is not None and tensor_parallel != gpu_count:
            raise UsageError(
                f"--tensor-parallel {tensor_parallel} disagrees with --gpus {gpus_arg!r} ({gpu_count} GPU(s))"
            )
        if tensor_parallel is None:
            tensor_parallel = gpu_count

    profiles = _public_profiles(args, configuration)
    hub_cache = configuration.directory("hub_cache")

    with PreparedCoreSource.open(
        source_path,
        profiles=profiles,
        tensor_parallel=tensor_parallel,
        architecture=architecture,
        deployment=deployment,
    ) as prepared_core:
        catalog = prepared_core.catalog
        recipe = _find_recipe(catalog.preparation.recipe)

        if recipe is not None:
            model = _resolve_rebuild_checkpoint(
                recipe,
                catalog,
                checkpoint_dir,
                prepared_core=prepared_core,
                hub_cache=hub_cache,
            )
            args = _reparse_for_recipe(args, recipe, model.checkpoint)
            resolve_ctx = ParameterContext(
                recipe=model.recipe,
                checkpoint=model.checkpoint,
                root=model.recipe.parameters,
                defaults=model.recipe.parameters,
                explicit_flags=explicit_flags_from_args(args),
                command=getattr(args, "command", "rebuild"),
                world_size=catalog.tensor_parallel,
            )
            with defer_adjust_resolved(model.recipe.parameters):
                pre_adjust = model.recipe.parameters.resolve(
                    args, configuration, model.checkpoint.alias, resolve_ctx
                )
            if pre_adjust.multi_host:
                pre_adjust = replace(pre_adjust, multi_host=False)
            seed_context = replace(resolve_ctx, root=pre_adjust)
            parameters = _seed_weight_parameters_from_manifest(
                pre_adjust,
                args,
                catalog,
                context=seed_context,
            )
            parameters = _finalize_seeded_parameters(parameters, seed_context)
            check_weight_scope_compatibility(
                catalog,
                recipe=recipe,
                parameters=parameters,
                checkpoint=model.checkpoint,
                world_size=catalog.tensor_parallel,
                source=prepared_core,
            )
        else:
            extra = tuple(getattr(args, "_extra_tokens", ()) or ())
            if extra:
                raise UsageError(f"unrecognized arguments: {' '.join(extra)}")
            if not validate_only:
                raise UsageError(
                    f"no recipe named {catalog.preparation.recipe!r} is registered in this CLI; "
                    "pass --validate-only to validate the prepared-weight catalog without a recipe"
                )
            if checkpoint_dir is not None:
                raise UsageError(f"--checkpoint requires the source recipe {catalog.preparation.recipe!r} "
                                 "to be registered; recipe-free validation checks only the signed core")

        if validate_only:
            _print_validation_report(
                catalog,
                recipe_matched=recipe is not None,
                recipe_supports_rebuild=recipe is not None and recipe.rebuild is not None,
                as_json=bool(getattr(args, "json", False)),
            )
            return 0

        assert recipe is not None
        if recipe.rebuild is None:
            raise UsageError(
                f"recipe {recipe.name!r} does not implement a prepared-weight catalog importer "
                "(Recipe.rebuild); use --validate-only to check the catalog or re-export from checkpoint"
            )

        progress = _serving_progress(bool(getattr(args, "verbose", False)))
        output_publisher = _publisher(
            configuration,
            args,
            model if checkpoint_dir is not None else None,
            hub_cache if checkpoint_dir is not None else None,
        )
        output_publisher = _enforce_publisher_policy(output_publisher, catalog)

        with phase(progress, "Select GPUs") as stage:
            plan = _rebuild_plan(configuration, model, Host.discover(), parameters, args, catalog.tensor_parallel)
            stage.update(f"TP={plan.world_size} · rebuild from {source_path.name}")

        environment.apply(configuration, plan.gpus, plan.recipe.b12x_environment)
        cache = configuration.directory("core_cache") if destination is None else None

        extracted_dir: Path | None = None
        signals = None
        signals_entered = False
        try:
            snapshot_dir = checkpoint_dir
            if snapshot_dir is None and catalog.assets:
                extracted_dir = Path(tempfile.mkdtemp(prefix=".ignition-rebuild-assets-"))
                prepared_core.extract_assets(extracted_dir)
                # Native extraction verifies every payload and creates only safe relative files.
                # Only frontend roles have different names in a checkpoint snapshot.
                filenames = {"tokenizer": "tokenizer.json", "chat_template": "chat_template.jinja"}
                for asset in catalog.assets:
                    if asset.name in filenames:
                        target = extracted_dir / filenames[asset.name]
                        if target.exists():
                            raise CatalogValidationError(f"conflicting snapshot assets for {target.name!r}")
                        (extracted_dir / asset.name).rename(target)
                snapshot_dir = extracted_dir

            import flare_heliopause

            signals = flare_heliopause.CliSignals()
            signals.__enter__()
            signals_entered = True

            with export_options(
                cache,
                no_weights=False,
                reuse_weights=None,
                kernel_cache=configuration.directory("kernel_cache"),
            ):
                try:
                    import torch
                    from ignition.preparation.core_storage import CoreStorage
                    from ignition.preparation.module_images import ModuleImages

                    recorder = ModuleImages()
                    with recorder:
                        if torch.cuda.is_available():
                            torch.cuda.set_device(0)
                        storage = CoreStorage(world=plan.world_size)
                        with storage:
                            prepared = recipe.rebuild(
                                prepared_core,
                                plan,
                                compile_forwards=plan.parameters.compiled_forwards,
                                kernel_cache=configuration.directory("kernel_cache"),
                                progress=progress,
                                retain_graphs=True,
                                core_storage=storage,
                                snapshot=snapshot_dir,
                            )
                except FlareError:
                    raise
                except MemoryError as error:
                    raise CapacityError(f"insufficient memory during core rebuild: {error}") from error
                except Exception as error:  # noqa: BLE001
                    if getattr(args, "verbose", False):
                        traceback.print_exc()
                    raise (
                        _exhausted(error, plan)
                        or PreparationError(f"core rebuild failed: {type(error).__name__}: {error}")
                    ) from error

                with prepared:
                    usage = recipe.usage(prepared)
                    _keep_reserve(plan, usage)
                    options = _server_options(configuration, model, plan)
                    from ignition.preparation.model_core import export_core
                    from ignition.preparation.rebuild_manifest import from_plan

                    with phase(progress, "Export rebuilt core", live=False) as stage:
                        try:
                            options.pop("api_key", None)
                            options["preparation_manifest"] = _preserved_preparation_manifest(
                                from_plan(model, plan),
                                catalog,
                                used_local_checkpoint=checkpoint_dir is not None,
                            )
                            result = export_core(
                                prepared,
                                recorder,
                                storage,
                                destination,
                                options=options,
                                publisher=output_publisher,
                                progress=progress,
                                console=progress.console,
                                staging=configuration.directory("export_staging"),
                            )
                        except Exception as error:  # noqa: BLE001
                            if getattr(args, "verbose", False):
                                traceback.print_exc()
                            raise PreparationError(f"rebuilt core export failed: {error}") from error
                        stage.update(str(destination if destination is not None else result.entry_path))

            if getattr(args, "json", False):
                print(
                    json.dumps(
                        {
                            "rebuilt": True,
                            "destination": str(destination if destination is not None else result.entry_path),
                            "recipe": recipe.name,
                            "tensor_parallel": plan.world_size,
                        },
                        indent=2,
                        sort_keys=True,
                    )
                )
            elif destination is not None:
                print(f"Rebuilt core: {destination}")
            else:
                print(f"Rebuilt cache entry: {result.entry_path}")
            return 0
        finally:
            if signals_entered and signals is not None:
                signals.__exit__(None, None, None)
            if extracted_dir is not None:
                shutil.rmtree(extracted_dir, ignore_errors=True)


def _rebuild_plan(configuration, model, host, parameters, args, tp):
    # A prepared checkpoint has exactly one sharding, even when the raw checkpoint
    # supports several. Leave device order and memory fit to the automatic planner.
    gpus = getattr(args, "gpus", None)
    if gpus is None:
        checkpoint = model.checkpoint
        ranks = checkpoint.ranks or model.recipe.ranks
        if tp not in ranks:
            raise CatalogValidationError(f"{checkpoint.alias} does not support source tensor_parallel={tp}")
        if len(ranks) > 1:
            plain = checkpoint.plain_ranks or model.recipe.plain_ranks or ranks
            checkpoint = replace(checkpoint, ranks={tp: ranks[tp]}, plain_ranks={tp: plain[tp]})
            model = replace(model, checkpoint=checkpoint)
    plan = derive(configuration, model, host, gpus=gpus, parameters=parameters,
                  tuning_gpus=getattr(args, "tuning_gpus", None), explicit_flags=explicit_flags_from_args(args))
    if plan.world_size != tp:
        raise CatalogValidationError(f"selected {plan.world_size} GPU(s), but source core deployment has tensor_parallel={tp}")
    return plan
