# SPDX-License-Identifier: Apache-2.0
"""Identify dependency-closed local tuning work that all tensor-parallel ranks can share."""

from contextlib import nullcontext
from hashlib import sha256
from io import BytesIO
import pickle

from b12x.preparation import (
    CandidateResourceIneligibleError,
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


def materialization_key(session, group):
    """Check the candidate factories and per-candidate memory bounds a sharded race will use.

    Some bindings carry rank-local compressed planes. Equal operator queries are not proof that
    their factories, scratch geometry, or simultaneously resident storage also agree.
    """
    digest = sha256()
    owners = {}
    expanded, _ = expand_requests(group)
    with _device_l2_scope(session.device):
        for equivalent in coalesce_requests(expanded):
            plan = equivalent[0].plan
            choice = plan.contract.configure(plan.query, device=session.device.identity, override=plan.override)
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
                        memory = plan_memory_requirements(bound, config, session.device)
                    except CandidateResourceIneligibleError:
                        footprint.append(None)
                        continue
                    footprint.append((
                        tuple((s.name, tuple(s.shape), str(s.dtype), s.device.type,
                               None if s.device.index == session.device.ordinal else s.device.index)
                              for s in memory.scratch),
                        tuple((owners.setdefault(m.key, len(owners)), m.required_nbytes, m.resident_nbytes)
                              for m in memory.persistent),
                    ))
                jobs = () if None in footprint else plan_compile_jobs(plan, config, session.device)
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
