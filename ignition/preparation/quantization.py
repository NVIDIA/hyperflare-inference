# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Supported checkpoint projection and expert quantization declarations."""

from collections.abc import Mapping

_MODELOPT_OR_MXFP8_ERROR = "expected modelopt MIXED_PRECISION or mxfp8 with unquantized KV"


def _compile_exclusions(patterns):
    if isinstance(patterns, (str, bytes)):
        raise ValueError("mxfp8 excluded modules must be a list of module names")
    exact = set()
    normalized = []
    for pattern in patterns:
        if not isinstance(pattern, str) or not pattern:
            raise ValueError(f"mxfp8 excluded module entry must be a nonempty string, got {pattern!r}")
        if any(not part for part in pattern.split(".")):
            raise ValueError(f"mxfp8 excluded module entry must not contain empty dot segments, got {pattern!r}")
        normalized.append(pattern)
        exact.add(pattern)
    return tuple(normalized), frozenset(exact)


class MXFP8QuantizedLayers:
    """Immutable per-prefix quantization view for native Hugging Face MXFP8 checkpoints.

    Every non-excluded module prefix resolves to E4M3 weights with per-32 UE8M0
    block scales stored under ``weight_scale_inv``. Exclusions from
    ``modules_to_not_convert`` or ``ignored_layers`` match exact module names
    and dotted parent module prefixes.
    """

    __slots__ = ("_modules_to_not_convert", "_exact")
    __iter__ = None
    weight_scale_name = "weight_scale_inv"

    def __init__(self, modules_to_not_convert=()):
        normalized, exact = _compile_exclusions(modules_to_not_convert)
        self._modules_to_not_convert = normalized
        self._exact = exact

    @property
    def modules_to_not_convert(self) -> tuple[str, ...]:
        return self._modules_to_not_convert

    def is_excluded(self, prefix: str) -> bool:
        """Return True when ``prefix`` or any dotted parent module is excluded."""
        if not isinstance(prefix, str) or not prefix:
            return False
        candidate = prefix
        while True:
            if candidate in self._exact:
                return True
            if "." not in candidate:
                return False
            candidate = candidate.rsplit(".", 1)[0]

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and bool(key) and not self.is_excluded(key)

    def __getitem__(self, key: str) -> dict[str, object]:
        if not isinstance(key, str) or not key or self.is_excluded(key):
            raise KeyError(key)
        return {"quant_algo": "MXFP8", "group_size": 32, "weight_block_size": [1, 32]}

    def get(self, key: object, default=None):
        if not isinstance(key, str) or not key or self.is_excluded(key):
            return default
        return {"quant_algo": "MXFP8", "group_size": 32, "weight_block_size": [1, 32]}

    def __bool__(self) -> bool:
        return True

    def __eq__(self, other: object) -> bool:
        if isinstance(other, MXFP8QuantizedLayers):
            return self._exact == other._exact
        return NotImplemented

    def __repr__(self) -> str:
        return f"MXFP8QuantizedLayers(modules_to_not_convert={len(self._modules_to_not_convert)})"


def _mxfp8_quantized_layers(quant: Mapping) -> MXFP8QuantizedLayers:
    if quant.get("kv_cache_quant_algo") is not None or quant.get("kv_cache_scheme") is not None:
        raise ValueError(_MODELOPT_OR_MXFP8_ERROR)
    if quant.get("fmt") not in (None, "e4m3"):
        raise ValueError(f"unsupported mxfp8 fmt {quant.get('fmt')!r}; expected 'e4m3'")
    if quant.get("scale_fmt") not in (None, "ue8m0"):
        raise ValueError(f"unsupported mxfp8 scale_fmt {quant.get('scale_fmt')!r}; expected 'ue8m0'")
    block = quant.get("weight_block_size")
    if (not isinstance(block, list) or len(block) != 2
            or any(type(dim) is not int for dim in block) or block != [1, 32]):
        raise ValueError(f"unsupported mxfp8 weight_block_size {block!r}; expected [1, 32]")
    if quant.get("activation_scheme") != "dynamic":
        raise ValueError(
            f"unsupported mxfp8 activation_scheme {quant.get('activation_scheme')!r}; expected 'dynamic'"
        )
    group = quant.get("group_size")
    if group is not None and (type(group) is not int or group != 32):
        raise ValueError(f"unsupported mxfp8 group_size {group!r}; expected 32")
    if quant.get("quant_algo") not in (None, "MXFP8"):
        raise ValueError(f"unsupported mxfp8 quant_algo {quant.get('quant_algo')!r}")
    if quant.get("weight_scale_encoding") is not None:
        raise ValueError(f"unsupported mxfp8 weight_scale_encoding {quant.get('weight_scale_encoding')!r}")
    modules = quant.get("modules_to_not_convert")
    ignored = quant.get("ignored_layers")
    if modules is not None and ignored is not None:
        raise ValueError("mxfp8 config must not declare both modules_to_not_convert and ignored_layers")
    raw_excluded = modules if modules is not None else ignored
    if raw_excluded is None:
        raw_excluded = ()
    elif not isinstance(raw_excluded, (list, tuple)):
        raise ValueError("mxfp8 excluded modules must be a list of module names")
    return MXFP8QuantizedLayers(raw_excluded)


def quantized_layers(config):
    quant = config.get("quantization_config")
    if not isinstance(quant, Mapping):
        raise ValueError(_MODELOPT_OR_MXFP8_ERROR)
    method = quant.get("quant_method")
    if method == "mxfp8":
        return _mxfp8_quantized_layers(quant)
    if (method not in ("modelopt", "modelopt_mixed")
            or quant.get("quant_algo") != "MIXED_PRECISION"
            or quant.get("kv_cache_quant_algo") is not None):
        raise ValueError(_MODELOPT_OR_MXFP8_ERROR)
    layers = quant.get("quantized_layers")
    if not isinstance(layers, Mapping):
        raise ValueError("missing quantized_layers mapping")
    return layers


def weight_scale_name(layers):
    """Return the checkpoint scale tensor suffix declared for ``layers``."""
    if isinstance(layers, MXFP8QuantizedLayers):
        return MXFP8QuantizedLayers.weight_scale_name
    return "weight_scale"


def linear_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing quantized_layers declaration")
    algo = entry.get("quant_algo")
    if algo == "FP8_PB_WO":
        if (entry.get("weight_block_size") != [128, 128] or entry.get("group_size") is not None
                or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: unsupported block-FP8 quantization {entry!r}")
        return "block_fp8"
    if algo in ("IQ2_XXS", "Q8_0"):
        group, payload = (256, 66) if algo == "IQ2_XXS" else (32, 34)
        if (entry.get("group_size") != group or entry.get("block_payload_bytes") != payload
                or entry.get("packing") != "ggml" or entry.get("weight_scale_encoding") is not None):
            raise ValueError(f"{prefix}: invalid {algo} block encoding {entry!r}")
        return algo.lower()
    if algo == "FP8" and entry.get("group_size") is None and entry.get("weight_scale_encoding") is None:
        return "tensor_fp8"
    group = {"MXFP8": 32, "MXFP4": 32, "NVFP4": 16, "W4A16_NVFP4": 16}.get(algo)
    declared_group = entry.get("group_size")
    block = entry.get("weight_block_size")
    if algo == "MXFP8" and block == [1, 32] and declared_group is None:
        declared_group = 32
    if (group is None or declared_group != group
            or (block is not None and block != [1, group])):
        raise ValueError(f"{prefix}: unsupported linear quantization {entry!r}")
    if entry.get("weight_scale_encoding") is not None:
        raise ValueError(f"{prefix}: dense projections require ordinary block scales")
    return algo.lower() if algo in ("MXFP8", "MXFP4") else "nvfp4"


def projection_group_format(layers, prefixes):
    if not prefixes:
        raise ValueError("projection group must be nonempty")
    formats = [linear_format(layers, prefix) for prefix in prefixes]
    if len(set(formats)) != 1:
        raise ValueError("fused projections must use the same quantization format")
    return formats[0]


def expert_format(layers, prefix):
    entry = layers.get(prefix)
    if not isinstance(entry, Mapping):
        raise ValueError(f"{prefix}: missing expert quantization declaration")
    if entry.get("weight_scale_encoding") in ("csf", "csf_32x2_v1"):
        if entry.get("quant_algo") == "NVFP4" and entry.get("group_size") == 16:
            return "nvfp4_csf", "a4"
        raise ValueError(f"{prefix}: unsupported compressed expert scales")
    fmt = linear_format(layers, prefix)
    if fmt in ("iq2_xxs", "q8_0"):
        return fmt, "a16"
    if fmt == "mxfp8":
        return fmt, "a8"
    if fmt not in ("nvfp4", "mxfp4"):
        raise ValueError(f"{prefix}: expected FP4 or GGML block-quantized experts")
    mode = "a16" if entry["quant_algo"] == "W4A16_NVFP4" else "a8" if fmt == "mxfp4" else "a4"
    return fmt, mode
