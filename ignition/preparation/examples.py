# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Share preparation operands while functional forwards allocate their own values."""

from contextlib import nullcontext
from math import prod

import torch


_POOL = ("declaration_tensor.pool",)
_POOL_EXCLUDE = ("declaration_tensor.pool_exclude",)
_POOL_FACTORY = ("declaration_tensor.pool_factory",)
_POOL_BYTES = ("declaration_tensor.pool_bytes",)
_POOL_FLUSH_BYTES = ("declaration_tensor.pool_flush_bytes",)
_POOL_KEYS = ("declaration_tensor.pool_keys",)


def set_declaration_pool(
    examples,
    pool,
    *,
    exclude_prefixes=(),
    pool_factory=None,
    flush_bytes: int = 64 << 20,
):
    """Route subsequent declaration_tensor allocations into a ScratchPool (except excluded prefixes).

    When ``pool_factory`` is provided, once a pool accumulates ``>= flush_bytes`` of non-excluded
    declaration tensors its physical backing is released immediately via ``pool.release_backing()``
    and a fresh pool is created for subsequent roles, capping peak catalog VRAM at ~flush_bytes.
    """
    if examples is not None and pool is not None:
        examples[_POOL] = pool
        examples[_POOL_EXCLUDE] = tuple(exclude_prefixes)
        if pool_factory is not None:
            examples[_POOL_FACTORY] = pool_factory
            examples[_POOL_BYTES] = 0
            examples[_POOL_FLUSH_BYTES] = int(flush_bytes)


def declaration_tensor(examples, role, shape, dtype, device):
    device = torch.device(device)
    shape = (shape,) if isinstance(shape, int) else tuple(shape)
    if examples is None:
        return torch.zeros(shape, dtype=dtype, device=device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    key = role, shape, dtype, device
    if key not in examples:
        storage_key = role, dtype, device
        storage = examples.get(storage_key)
        elements = prod(shape)
        if storage is None or storage.numel() < elements:
            pool = examples.get(_POOL)
            excluded = examples.get(_POOL_EXCLUDE, ())
            use_pool = pool is not None and not any(role.startswith(p) for p in excluded)
            nbytes = elements * dtype.itemsize
            if use_pool and _POOL_FACTORY in examples:
                acc = examples.get(_POOL_BYTES, 0)
                flush_bytes = examples.get(_POOL_FLUSH_BYTES, 64 << 20)
                if acc > 0 and acc + nbytes >= flush_bytes:
                    # Evict cached tensors backed by the retiring pool and clear `_POOL`
                    # before releasing backing / calling the factory, rotating BEFORE
                    # allocating `storage` so later lookups never return unmapped VMM views
                    # and the returned tensor always resides in an actively backed pool.
                    for stale_key in examples.pop(_POOL_KEYS, ()):
                        examples.pop(stale_key, None)
                    examples.pop(_POOL, None)
                    examples[_POOL_BYTES] = 0
                    pool.release_backing()
                    pool = examples[_POOL_FACTORY]()
                    examples[_POOL] = pool
            ctx = pool if use_pool else nullcontext()
            with ctx:
                storage = examples[storage_key] = torch.zeros(shape, dtype=dtype, device=device)
            if use_pool:
                examples.setdefault(_POOL_KEYS, set()).add(storage_key)
            if use_pool and _POOL_FACTORY in examples:
                examples[_POOL_BYTES] = examples.get(_POOL_BYTES, 0) + storage.nbytes
            stats = examples.setdefault(_ALLOCATIONS, {})
            stats.setdefault(storage_key, []).append(storage.nbytes)
        examples[key] = storage.view(-1)[:elements].view(shape)
        pool_keys = examples.get(_POOL_KEYS)
        if pool_keys is not None and storage_key in pool_keys:
            pool_keys.add(key)
    return examples[key]


_ALLOCATIONS = ("declaration_tensor.allocations",)


def declaration_summary(examples):
    """Bytes behind the shared declaration examples: ``allocated`` (every storage ever made), ``largest`` (the
    largest request per role, what one storage per role would hold) and ``superseded`` = allocated - largest, with
    the roles that grew after a smaller declaration ({role: superseded bytes})."""
    stats = {} if examples is None else examples.get(_ALLOCATIONS, {})
    allocated = sum(sum(sizes) for sizes in stats.values())
    largest = sum(max(sizes) for sizes in stats.values())
    grown = {key[0]: sum(sizes) - max(sizes) for key, sizes in stats.items() if len(sizes) > 1}
    return dict(roles=len(stats), allocated=allocated, largest=largest, superseded=allocated - largest, grown=grown)
