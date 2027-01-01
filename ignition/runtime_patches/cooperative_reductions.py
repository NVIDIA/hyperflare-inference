# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Honor Ignition's active export SM cap in TorchInductor cooperative reductions."""

from functools import update_wrapper

from ignition.errors import PreparationError

from . import _replace


def effective_cooperative_reduction_sm_count(device_props):
    """Return the effective CUDA SM count for Inductor cooperative reduction sizing.

    Clamps CUDA ``DeviceProperties.multi_processor_count`` through
    ``ignition.preparation.kv_codec.effective_device_sm_count`` so cooperative
    reduction split factors and generated ``triton_meta["device"]`` metadata
    respect active export SM caps (such as GPU KV-codec Green Context budgets or
    ``b12x._lib.utils.device.limit_active_sm_count``). Non-CUDA devices or
    missing SM counts are returned unchanged.
    """
    raw_sms = getattr(device_props, "multi_processor_count", None)
    if getattr(device_props, "type", None) != "cuda" or raw_sms is None:
        return raw_sms
    from ignition.preparation.kv_codec import effective_device_sm_count

    index = getattr(device_props, "index", None)
    target_device = index if index is not None else "cuda"
    return effective_device_sm_count(target_device, int(raw_sms))


def fx_graph_active_sm_cap_key(example_inputs) -> tuple[int, ...] | None:
    """Return the active CUDA SM cap(s) affecting Inductor FX-graph compilation.

    Keying ``FxGraphHashDetails`` (used by both ``FxGraphCache`` and
    ``AOTAutogradCache``) on active export SM caps prevents a shared
    ``TORCHINDUCTOR_CACHE_DIR`` populated by uncapped runs from serving stale
    full-SM cooperative reduction kernels to SM-capped exports. Returns ``None``
    when no SM cap is active so uncapped runs with this patch installed share a
    stable cache key before entering and after leaving an SM-cap scope (the
    ``flare_active_sm_cap`` attribute and the patch identity in
    ``torch.compiler.config.cache_key_tag`` still distinguish entries from
    unpatched Inductor caches).
    """
    import torch
    from ignition.preparation.kv_codec import active_sm_cap

    ordinals: set[int | None] = set()
    for inp in example_inputs:
        if isinstance(inp, torch.Tensor) and inp.device.type == "cuda":
            ordinals.add(inp.device.index)
    if not ordinals:
        cap = active_sm_cap(None)
        return (cap,) if cap is not None else None
    caps = sorted({cap for ordinal in ordinals if (cap := active_sm_cap(ordinal)) is not None})
    return tuple(caps) if caps else None


def _patched_device_properties_create(device_properties_cls):
    descriptor = vars(device_properties_cls).get("create")
    if not isinstance(descriptor, classmethod):
        raise PreparationError(
            "runtime patch expected DeviceProperties.create to be a classmethod"
        )
    original_cached = getattr(descriptor.__func__, "_flare_original_cached", descriptor.__func__)
    original_wrapped = getattr(original_cached, "__wrapped__", None)
    if not callable(original_wrapped):
        raise PreparationError(
            "runtime patch expected DeviceProperties.create to wrap a cached function"
        )
    # Validate the upstream implementation shape so PyTorch version drift fails closed.
    _replace(
        original_wrapped,
        (
            ("@classmethod\n@functools.cache\n", ""),
            (
                "    try:\n"
                "        multi_processor_count = props.multi_processor_count\n",
                "    try:\n"
                "        multi_processor_count = props.multi_processor_count\n",
            ),
        ),
    )

    clamped_cache = {}

    def create(cls, device):
        props = original_cached(cls, device)
        effective_sms = effective_cooperative_reduction_sm_count(props)
        if effective_sms is not None and effective_sms != props.multi_processor_count:
            key = (props, effective_sms)
            clamped = clamped_cache.get(key)
            if clamped is None:
                clamped = props._replace(multi_processor_count=effective_sms)
                clamped_cache[key] = clamped
            return clamped
        return props

    update_wrapper(create, original_wrapped)
    create._flare_original_cached = original_cached
    if hasattr(original_cached, "cache_clear"):
        def _cache_clear():
            clamped_cache.clear()
            original_cached.cache_clear()

        create.cache_clear = _cache_clear
    if hasattr(original_cached, "cache_info"):
        create.cache_info = original_cached.cache_info
    return classmethod(create)


def replacements():
    from torch._inductor.codecache import FxGraphHashDetails
    from torch._inductor.heuristics.triton_codegen.reduction import ReductionHeuristic
    from torch._inductor.runtime.hints import DeviceProperties

    device_properties_create = _patched_device_properties_create(DeviceProperties)
    get_cooperative_configs = _replace(
        ReductionHeuristic.get_cooperative_configs,
        (
            (
                '    target = last_power_of_2(triton_meta["device"].multi_processor_count)\n',
                "    from ignition.runtime_patches.cooperative_reductions import (\n"
                "        effective_cooperative_reduction_sm_count,\n"
                "    )\n"
                "    target = last_power_of_2(\n"
                '        effective_cooperative_reduction_sm_count(triton_meta["device"])\n'
                "    )\n",
            ),
        ),
        allow_applied=True,
    )
    fx_graph_hash_init = _replace(
        FxGraphHashDetails.__init__,
        (
            (
                "    self.compile_on_one_rank = _coor_enabled()\n",
                "    self.compile_on_one_rank = _coor_enabled()\n"
                "    from ignition.runtime_patches.cooperative_reductions import (\n"
                "        fx_graph_active_sm_cap_key,\n"
                "    )\n"
                "    self.flare_active_sm_cap = fx_graph_active_sm_cap_key(example_inputs)\n",
            ),
        ),
        allow_applied=True,
    )
    return [
        (DeviceProperties, "create", device_properties_create),
        (ReductionHeuristic, "get_cooperative_configs", get_cooperative_configs),
        (FxGraphHashDetails, "__init__", fx_graph_hash_init),
    ]
