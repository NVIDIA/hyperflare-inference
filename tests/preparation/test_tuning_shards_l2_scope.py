# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""L2 cache capacity scoping for sharded tuning materialization keys."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from b12x._lib.compile_pool import CompileJob
from b12x._lib.scratch import ScratchBufferSpec
from b12x._lib.utils.l2 import resolve_l2_cache_bytes
from b12x.preparation import DetectedDevice, DeviceIdentity, Knob, MemoryRequirements, Plan, TuningContract

from ignition.preparation.tuning_shards import materialization_key


def test_materialization_key_scopes_device_l2_cache_bytes():
    observed_l2: list[int] = []

    def _l2_default(query, device):
        del query
        l2 = resolve_l2_cache_bytes(device)
        observed_l2.append(l2)
        return 1 if l2 <= (32 << 20) else 2

    def _l2_params(query, device):
        del query
        l2 = resolve_l2_cache_bytes(device)
        observed_l2.append(l2)
        return {"width": (1, 2) if l2 <= (32 << 20) else (2, 4)}

    contract = TuningContract(
        component_id="test.l2_sensitive",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"size"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda q: {"size": q},
        encode_config=lambda c: {"width": c},
        decode_config=lambda d: d["width"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=_l2_default,
        knobs=(Knob(name="width", values=(1, 2, 4)),),
        parameters=_l2_params,
    )
    plan = Plan(
        contract=contract,
        query=32,
        _compile_jobs=lambda c, d: (CompileJob.create("example:l2", 32, c),),
        _memory_requirements=lambda c, d: MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="tiles",
                    shape=(32 * c,),
                    dtype=torch.uint8,
                    device=torch.device("cuda", d.ordinal),
                ),
            )
        ),
        _materialize=lambda s, d: s.config,
    )
    req = plan.request(name="l2_proj", prepare_call=lambda s: None, benchmark_call=lambda s: None)

    identity = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell")
    small_l2 = DetectedDevice(0, identity, l2_cache_size=24 << 20)
    large_l2 = DetectedDevice(0, identity, l2_cache_size=128 << 20)

    small_key = materialization_key(SimpleNamespace(device=small_l2), [req])
    small_observed = list(observed_l2)
    observed_l2.clear()

    large_key = materialization_key(SimpleNamespace(device=large_l2), [req])
    large_observed = list(observed_l2)

    assert small_observed and all(v == (24 << 20) for v in small_observed)
    assert large_observed and all(v == (128 << 20) for v in large_observed)
    assert small_key != large_key
    assert small_key == materialization_key(SimpleNamespace(device=small_l2), [req])
    # Scope must not leak after materialization_key returns.
    assert resolve_l2_cache_bytes(identity) == (96 << 20)
