# SPDX-License-Identifier: Apache-2.0
"""Identify dependency-closed local tuning work that all tensor-parallel ranks can share."""

from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import asdict, fields, is_dataclass, replace
from hashlib import sha256
from io import BytesIO
import pickle

from b12x.preparation import (
    CandidateResourceIneligibleError,
    FrozenMapping,
    coalesce_requests,
    declaration_key,
    expand_requests,
    is_composite_plan,
    iter_plans,
    plan_compile_jobs,
    plan_memory_requirements,
    plan_variants,
)


def portable_declaration(plan):
    if is_composite_plan(plan):
        return (plan.component_id, plan.composite_semantic_version, plan.capacity_metadata, plan.shared,
                tuple((rows, portable_declaration(child)) for rows, child in plan_variants(plan).items()))
    # Placement does not specify a different kernel on equivalent devices.
    return (*declaration_key(plan)[:-1], getattr(plan, "shared", False))


def local_components(requests):
    """Return whole local components, retaining declaration aliases and request dependencies."""
    links = {request.name: request.name for request in requests}
    def root(name):
        while links[name] != name:
            links[name] = links[links[name]]
            name = links[name]
        return name

    aliases = {}
    for request in requests:
        name = request.name
        for dependency in request.dependencies:
            if dependency not in links:
                raise ValueError(f"unknown preparation dependency {dependency!r} for {name!r}")
            links[root(name)] = root(dependency)
        for plan in iter_plans(request):
            other = aliases.setdefault(declaration_key(plan), name)
            links[root(name)] = root(other)

    groups = {}
    for request in requests:
        groups.setdefault(root(request.name), []).append(request)
    return [tuple(sorted(group, key=lambda request: request.name))
            for group in groups.values() if all(request.collective is None for request in group)]


def component_key(group):
    """Identify the complete request DAG and the declaration bound to every source name."""
    return tuple((r.name, portable_declaration(r.plan), tuple(r.dependencies)) for r in group)


def _device_l2_scope(device):
    """Bind the session device's L2 cache size during tuning contract hooks."""
    try:
        from b12x._lib.utils.l2 import device_l2_cache_bytes_scope
    except ImportError:
        return nullcontext()
    return device_l2_cache_bytes_scope(device.identity, getattr(device, "l2_cache_size", None))


def _canonicalize_compile_jobs(value, identity):
    """Normalize only serialized DeviceIdentity product_name fields in compile job metadata.

    Contract callbacks (``configure``, ``iterate``, memory, and compile-job builders)
    always run against the real session device so product-dependent candidate sets
    or memory layouts are never hidden. Only the display ``product_name`` inside a
    matching serialized ``DeviceIdentity`` is normalized for cross-SKU comparison.
    """
    if identity is None or not is_dataclass(identity) or not hasattr(identity, "product_name"):
        return value
    identity_dict = asdict(identity)
    identity_keys = set(identity_dict)

    def _transform(obj):
        if obj is identity or (
            is_dataclass(obj)
            and type(obj) is type(identity)
            and obj == identity
        ):
            return replace(obj, product_name="canonical")
        if isinstance(obj, Mapping):
            if set(obj.keys()) == identity_keys and all(
                obj[k] == identity_dict[k] for k in identity_keys
            ):
                updated = dict(obj)
                updated["product_name"] = "canonical"
                return FrozenMapping(updated) if isinstance(obj, FrozenMapping) else updated
            changed = False
            items = {}
            for k, v in obj.items():
                nv = _transform(v)
                if nv is not v:
                    changed = True
                items[k] = nv
            if not changed:
                return obj
            return FrozenMapping(items) if isinstance(obj, FrozenMapping) else items
        if isinstance(obj, tuple):
            transformed = tuple(_transform(item) for item in obj)
            if all(a is b for a, b in zip(transformed, obj, strict=True)):
                return obj
            return type(obj)(*transformed) if hasattr(type(obj), "_fields") else transformed
        if isinstance(obj, list):
            transformed = [_transform(item) for item in obj]
            return obj if all(a is b for a, b in zip(transformed, obj, strict=True)) else transformed
        if is_dataclass(obj) and not isinstance(obj, type):
            updates = {}
            for item in fields(obj):
                if not item.init:
                    continue
                old = getattr(obj, item.name)
                new = _transform(old)
                if new is not old:
                    updates[item.name] = new
            return replace(obj, **updates) if updates else obj
        return obj

    return _transform(value)


def materialization_key(session, group):
    """Check the candidate factories and per-candidate memory bounds a sharded race will use.

    Some bindings carry rank-local compressed planes. Equal operator queries are not proof that
    their factories, scratch geometry, or simultaneously resident storage also agree.
    """
    digest = sha256()
    owners = {}
    expanded, _ = expand_requests(group)
    device = session.device
    with _device_l2_scope(device):
        for equivalent in coalesce_requests(expanded):
            plan = equivalent[0].plan
            choice = plan.contract.configure(plan.query, device=device.identity, override=plan.override)
            configs = (choice.pinned,) if choice.pinned is not None else (
                choice.default, *(c for _, c in plan.contract.iterate(choice)))
            seen = set()
            for config in configs:
                payload = plan.contract.config_payload(config)
                if payload in seen:
                    continue
                seen.add(payload)
                # Use the declared memory without imposing this rank's scratch admission limit.
                seen_plans = set()
                footprint = []
                for request in equivalent:
                    bound = request.plan
                    if bound in seen_plans:
                        continue
                    seen_plans.add(bound)
                    try:
                        memory = plan_memory_requirements(bound, config, device)
                    except CandidateResourceIneligibleError:
                        footprint.append(None)
                        continue
                    footprint.append((
                        tuple((s.name, tuple(s.shape), str(s.dtype), s.device.type,
                               None if s.device.index == device.ordinal else s.device.index)
                              for s in memory.scratch),
                        tuple((owners.setdefault(m.key, len(owners)), m.required_nbytes, m.resident_nbytes)
                              for m in memory.persistent),
                    ))
                jobs = () if None in footprint else _canonicalize_compile_jobs(
                    plan_compile_jobs(plan, config, device), device.identity
                )
                declaration = (payload, jobs, tuple(footprint))
                # Compiler metadata is acyclic. Equal arguments can nonetheless
                # have different object sharing across ranks; identity memoization
                # would distinguish such equivalent compiler specifications.
                stream = BytesIO()
                encoding = pickle.Pickler(stream, protocol=5)
                encoding.fast = True
                encoding.dump(declaration)
                digest.update(stream.getbuffer())
    return digest.digest()
