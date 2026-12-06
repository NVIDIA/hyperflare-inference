# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bind single-device compiled forwards to a tensor-parallel rank's CUDA ordinal."""

import ast
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import replace

import torch

_DEVICE = ContextVar("flare_compiled_device", default=None)
_FREEZE_TUNING = ContextVar("flare_compiled_tuning_winners", default=False)

# Non-backtracking marker scan for generated Inductor modules: matches only triple-quoted
# string openers (so string bodies are skipped without regex backtracking) and the five
# call prefixes that carry CUDA device ordinals or nested Triton kernel sources.
_DEVICE_MARKERS = re.compile(
    r"(?P<tstr>'''|\"\"\")"
    r"|(?P<triton>\basync_compile\.triton\s*\()"
    r"|(?P<call>\b(?:torch\.cuda\.(?:set_device|_DeviceGuard)|get_raw_stream|DeviceProperties)\s*\()"
)
_TRITON_ASSIGN_MARKERS = re.compile(
    r"(?P<tstr>'''|\"\"\")"
    r"|(?P<triton>\basync_compile\.triton\s*\()"
)
_LINE_GUARD = re.compile(
    r"#[^\n]*"
    r"|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\""
)
_SKIP_EXPR = re.compile(
    r"#[^\n]*"
    r"|'''|\"\"\""
    r"|'(?:\\.|[^'\\\n])*'|\"(?:\\.|[^\"\\\n])*\""
    r"|[()]"
)


@contextmanager
def bind_device(device, *, freeze_tuning=False):
    if type(freeze_tuning) is not bool:
        raise TypeError("freeze_tuning must be a boolean")
    token = _DEVICE.set(torch.device(device))
    tuning_token = _FREEZE_TUNING.set(freeze_tuning)
    try:
        yield
    finally:
        _FREEZE_TUNING.reset(tuning_token)
        _DEVICE.reset(token)


def restore_device(kind, index):
    target = _DEVICE.get()
    return target if kind == "cuda" and target is not None else torch.device(kind, index)


def restore_prepared_device(kind, state):
    value = object.__new__(kind)
    target = _DEVICE.get()
    if target is not None:
        state["ordinal"] = target.index
        if isinstance(state.get("uuid"), str):
            state["uuid"] = str(torch.cuda.get_device_properties(target).uuid).strip()
    value.__dict__.update(state)
    return value


def _line_comment_or_string_end(source, pos):
    line_start = source.rfind("\n", 0, pos) + 1
    for match in _LINE_GUARD.finditer(source, line_start):
        if match.start() >= pos:
            return None
        if match.end() > pos:
            return match.end()
    return None


def _find_triple_string_end(source, start, quote):
    pos = start + 3
    while True:
        idx = source.find(quote, pos)
        if idx < 0:
            raise SyntaxError("unterminated triple-quoted string in compiled forward source")
        backslashes = 0
        cursor = idx - 1
        while cursor >= start + 3 and source[cursor] == "\\":
            backslashes += 1
            cursor -= 1
        if backslashes % 2 == 0:
            return idx + 3
        pos = idx + 1


def _find_call_end(source, open_paren):
    depth = 1
    pos = open_paren + 1
    n = len(source)
    while pos < n:
        match = _SKIP_EXPR.search(source, pos)
        if match is None:
            break
        token = match.group(0)
        if token in ("'''", '"""'):
            pos = _find_triple_string_end(source, match.start(), token)
            continue
        if token == "(":
            depth += 1
        elif token == ")":
            depth -= 1
            if depth == 0:
                return match.end()
        pos = match.end()
    raise SyntaxError("unclosed call in compiled forward source")


def _line_byte_offsets(source):
    offsets, offset = [], 0
    for line in source.splitlines(keepends=True):
        offsets.append(offset)
        offset += len(line.encode())
    return offsets


def _iter_triton_assignments(source):
    """Yield `(target_name, kernel_source)` for every `name = async_compile.triton(...)` assignment."""
    if "async_compile.triton" not in source:
        return
    pos, n = 0, len(source)
    while pos < n:
        match = _TRITON_ASSIGN_MARKERS.search(source, pos)
        if match is None:
            break
        if match.lastgroup == "tstr":
            guard_end = _line_comment_or_string_end(source, match.start())
            if guard_end is not None:
                pos = guard_end
                continue
            pos = _find_triple_string_end(source, match.start(), match.group(0))
            continue
        guard_end = _line_comment_or_string_end(source, match.start())
        if guard_end is not None:
            pos = guard_end
            continue
        if match.start() > 0 and source[match.start() - 1] == ".":
            pos = match.end()
            continue
        line_start = source.rfind("\n", 0, match.start()) + 1
        call_end = _find_call_end(source, match.end() - 1)
        stmt = source[line_start:call_end].lstrip()
        parsed = ast.parse(stmt).body
        if (len(parsed) == 1 and isinstance(parsed[0], ast.Assign)
                and isinstance(parsed[0].value, ast.Call)
                and ast.unparse(parsed[0].value.func) == "async_compile.triton"):
            node = parsed[0]
            if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name):
                raise ValueError("unsupported generated Inductor kernel assignment")
            yield node.targets[0].id, ast.literal_eval(node.value.args[1])
        pos = call_end


def _device_source(source, original, target, kernel_keys=None):
    if (
        "async_compile.triton" not in source
        and "set_device" not in source
        and "_DeviceGuard" not in source
        and "get_raw_stream" not in source
        and "DeviceProperties" not in source
    ):
        return source
    parts, pos, n = [], 0, len(source)
    orig_str, target_str = str(original), str(target)
    while pos < n:
        match = _DEVICE_MARKERS.search(source, pos)
        if match is None:
            parts.append(source[pos:])
            break
        kind = match.lastgroup
        if kind == "tstr":
            guard_end = _line_comment_or_string_end(source, match.start())
            if guard_end is not None:
                parts.append(source[pos:guard_end])
                pos = guard_end
                continue
            end = _find_triple_string_end(source, match.start(), match.group(0))
            parts.append(source[pos:end])
            pos = end
            continue
        call_start = match.start()
        guard_end = _line_comment_or_string_end(source, call_start)
        if guard_end is not None:
            parts.append(source[pos:guard_end])
            pos = guard_end
            continue
        if call_start > 0 and source[call_start - 1] == ".":
            parts.append(source[pos:match.end()])
            pos = match.end()
            continue
        open_paren = match.end() - 1
        # Fast path for single-integer device calls such as `get_raw_stream(0)`.
        if kind == "call" and not source.startswith("DeviceProperties", call_start):
            close = source.find(")", open_paren + 1)
            if close > open_paren:
                inner = source[open_paren + 1:close].strip()
                if inner.isdigit() and "(" not in inner and "\n" not in inner:
                    if inner != orig_str:
                        raise ValueError(
                            f"unsupported compiled CUDA device binding: {source[call_start:close + 1]}"
                        )
                    if original == target:
                        parts.append(source[pos:close + 1])
                    else:
                        arg_start = source.index(inner, open_paren + 1, close)
                        parts.append(source[pos:arg_start])
                        parts.append(target_str)
                        parts.append(source[arg_start + len(inner):close + 1])
                    pos = close + 1
                    continue
        call_end = _find_call_end(source, open_paren)
        call_src = source[call_start:call_end]
        node = ast.parse(call_src, mode="eval").body
        if not isinstance(node, ast.Call):
            parts.append(source[pos:call_end])
            pos = call_end
            continue
        if kind == "triton":
            from torch._inductor.async_compile import CompiledTritonKernels

            kernel = node.args[1]
            rebound = _device_source(kernel.value, original, target)
            if kernel_keys is not None:
                kernel_keys[CompiledTritonKernels.key(kernel.value)] = CompiledTritonKernels.key(rebound)
            offsets = _line_byte_offsets(call_src)
            data = call_src.encode()
            start = offsets[kernel.lineno - 1] + kernel.col_offset
            end = offsets[kernel.end_lineno - 1] + kernel.end_col_offset
            rebuilt = (data[:start] + repr(rebound).encode() + data[end:]).decode()
        else:
            name = ast.unparse(node.func)
            offsets = _line_byte_offsets(call_src)
            replacements = []
            if name in ("torch.cuda.set_device", "torch.cuda._DeviceGuard", "get_raw_stream"):
                if len(node.args) != 1 or not isinstance(node.args[0], ast.Constant) or node.args[0].value != original:
                    raise ValueError(f"unsupported compiled CUDA device binding: {ast.unparse(node)}")
                arg = node.args[0]
                replacements.append((
                    offsets[arg.lineno - 1] + arg.col_offset,
                    offsets[arg.end_lineno - 1] + arg.end_col_offset,
                    target_str.encode(),
                ))
            elif name == "DeviceProperties":
                for keyword in node.keywords:
                    if keyword.arg == "index":
                        if not isinstance(keyword.value, ast.Constant) or keyword.value.value != original:
                            raise ValueError("compiled kernel spans multiple CUDA devices")
                        val = keyword.value
                        replacements.append((
                            offsets[val.lineno - 1] + val.col_offset,
                            offsets[val.end_lineno - 1] + val.end_col_offset,
                            target_str.encode(),
                        ))
            data = call_src.encode()
            sub, sub_off = [], 0
            for start, end, value in sorted(replacements):
                sub.extend((data[sub_off:start], value))
                sub_off = end
            sub.append(data[sub_off:])
            rebuilt = b"".join(sub).decode()
        parts.append(source[pos:call_start])
        parts.append(rebuilt)
        pos = call_end
    return "".join(parts)


def _freeze_tuning_winners(bundle):
    """Preserve completed compile-time selections while rebuilding launchers.

    Torch rechecks a serialized static winner as a one-config cache entry and
    can reopen occupancy search when it rebuilds launchers. Prepared forwards
    retain the selected config; all search and optional refinement must finish
    before serialization.
    """
    # Torch loads duplicate cache keys in list order. Only the final snapshot
    # for each key is effective; preceding snapshots can predate autotuning.
    entries = {entry.cache_key: entry for entry in bundle.static_autotuners}
    for entry in entries.values():
        kernel = entry.kernel
        if len(kernel.compile_results) != 1 or not kernel.is_statically_launchable():
            raise ValueError(f"compiled kernel {entry.kernel_name} has unresolved tuning candidates")
        result, = kernel.compile_results
        config = result.config
        if hasattr(result, '_flare_config_state'):
            config.__dict__.clear()
            config.__dict__.update(result._flare_config_state)
        metadata = kernel.inductor_meta
        if (metadata.get("coordinate_descent_tuning", False)
                and kernel._should_coordesc_tune
                and not getattr(config, "found_by_coordesc", False)):
            raise ValueError(f"compiled kernel {entry.kernel_name} has pending coordinate-descent tuning")
        if (metadata.get("combo_tuning_groups")
                and not getattr(config, "found_by_combo_autotune", False)):
            raise ValueError(f"compiled kernel {entry.kernel_name} has pending combo tuning")
        kernel.inductor_meta = {**metadata, "dynamic_scale_rblock": False,
                                "coordinate_descent_tuning": False}
        kernel.__dict__.pop("_could_rblock_scale", None)
    bundle.static_autotuners[:] = entries.values()


def relocate_inductor(entry, original, *, freeze_tuning=False):
    target = _DEVICE.get()
    relocate = target is not None and target != original
    freeze_tuning = freeze_tuning or _FREEZE_TUNING.get()
    if not relocate and not freeze_tuning:
        return
    from torch._inductor.codecache import code_hash
    from torch._inductor.output_code import CompiledFxGraph
    from torch.utils._ordered_set import OrderedSet

    graph = entry.compiled_fw.result
    if entry.compiled_bw is not None or not isinstance(graph, CompiledFxGraph):
        raise ValueError("device binding requires a compiled inference forward")
    if graph.device_idxs != OrderedSet((original.index,)):
        raise ValueError("compiled forward must use one CUDA device")
    if freeze_tuning and graph._triton_bundle is not None:
        _freeze_tuning_winners(graph._triton_bundle)
    if not relocate:
        return
    kernel_keys = {}
    graph.source_code = _device_source(graph.source_code, original.index, target.index, kernel_keys)
    graph.cache_key = code_hash(graph.source_code)
    graph.device_idxs = OrderedSet((target.index,))
    if bundle := graph._triton_bundle:
        autotuners = []
        for entry_kernel in bundle.static_autotuners:
            kernel = entry_kernel.kernel
            kernel.device_props = kernel.device_props._replace(index=target.index)
            kernel.triton_meta["device"] = target.index
            for result in kernel.compile_results:
                result.compile_meta["device"] = target.index
            autotuners.append(replace(entry_kernel, cache_key=kernel_keys[entry_kernel.cache_key]))
        graph._triton_bundle = replace(bundle,
            kernel_artifacts=[replace(item, device=target.index) for item in bundle.kernel_artifacts],
            static_autotuners=autotuners)
