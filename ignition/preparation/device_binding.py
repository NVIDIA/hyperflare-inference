# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bind single-device compiled forwards to a tensor-parallel rank's CUDA ordinal."""

import ast
import inspect
import re
import symtable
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
            _, source_arg = _triton_call_args(node.value)
            yield node.targets[0].id, source_arg.value
        pos = call_end


def _device_source(source, original, target, kernel_keys=None):
    if kernel_keys is not None:
        _validate_async_compile_ast(ast.parse(source), source)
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

            _, kernel = _triton_call_args(node)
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


def _triton_call_args(call):
    """Return (kernel_name_str, source_code_ast_node) of an async_compile.triton call."""
    from torch._inductor.async_compile import AsyncCompile

    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
        raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(call)}")
    keywords = {}
    for kw in call.keywords:
        if kw.arg in keywords:
            raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(call)}")
        keywords[kw.arg] = kw.value
    try:
        bound = inspect.signature(AsyncCompile.triton).bind(None, *call.args, **keywords)
    except TypeError as error:
        raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(call)}") from error
    name_arg = bound.arguments.get("kernel_name")
    source_arg = bound.arguments.get("source_code")
    if not (isinstance(name_arg, ast.Constant) and isinstance(name_arg.value, str)):
        raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(call)}")
    if not (isinstance(source_arg, ast.Constant) and isinstance(source_arg.value, str)):
        raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(call)}")
    return name_arg.value, source_arg


def _is_allowed_async_compile_method(attr):
    if attr.startswith("_"):
        return False
    from torch._inductor.async_compile import AsyncCompile

    for cls in AsyncCompile.__mro__:
        if attr in cls.__dict__:
            return callable(getattr(AsyncCompile, attr))
    return False


def _validate_async_compile_ast(tree, source, *, _table=None):
    """Fail closed on unsupported static async_compile forms in generated Inductor modules.

    Validates PyTorch Inductor's canonical top-level AsyncCompile / async_compile.triton
    structure against static AST/symtable rebinding; arbitrary dynamic metaprogramming
    (such as exec() or globals() mutation) is outside this trusted-artifact check.
    """
    direct_receivers = set()
    direct_constructors = set()
    direct_triton_calls = set()
    allowed_stores = {}
    allowed_imports = set()
    allowed_dels = set()
    protected = {"async_compile", "AsyncCompile"}
    for stmt in tree.body:
        if (isinstance(stmt, ast.ImportFrom)
                and stmt.level == 0 and stmt.module == "torch._inductor.async_compile"):
            for alias in stmt.names:
                if alias.name == "AsyncCompile" and alias.asname is None:
                    allowed_imports.add(alias)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                if isinstance(target, ast.Name) and target.id == "async_compile":
                    allowed_dels.add(target)
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            target = stmt.targets[0]
            if (target.id == "async_compile"
                    and isinstance(stmt.value, ast.Call)
                    and isinstance(stmt.value.func, ast.Name)
                    and stmt.value.func.id == "AsyncCompile"):
                if "async_compile" in allowed_stores:
                    raise ValueError(
                        "unsupported generated Inductor kernel compilation: duplicate target 'async_compile'"
                    )
                allowed_stores["async_compile"] = target
                direct_constructors.add(stmt.value.func)
            elif (isinstance(stmt.value, ast.Call)
                  and isinstance(stmt.value.func, ast.Attribute)
                  and isinstance(stmt.value.func.value, ast.Name)
                  and stmt.value.func.value.id == "async_compile"
                  and stmt.value.func.attr == "triton"):
                if target.id in protected:
                    raise ValueError(
                        f"unsupported generated Inductor kernel compilation: duplicate target {target.id!r}"
                    )
                allowed_stores[target.id] = target
                protected.add(target.id)
                direct_triton_calls.add(stmt.value)

    def _check_comp_walrus(expr):
        if expr is None:
            return
        if isinstance(expr, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            _check_rebind(expr)
            return
        if isinstance(expr, ast.NamedExpr):
            _check_rebind(expr.target)
            _check_comp_walrus(expr.value)
            return
        for child in ast.iter_child_nodes(expr):
            _check_comp_walrus(child)

    def _check_rebind(node):
        if node is None:
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in protected:
                raise ValueError(
                    f"unsupported generated Inductor kernel compilation: rebound target {node.name!r}"
                )
            for expr in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults, node.returns,
                         *getattr(node, "type_params", ())):
                _check_rebind(expr)
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                _check_rebind(arg.annotation)
            if node.args.vararg is not None:
                _check_rebind(node.args.vararg.annotation)
            if node.args.kwarg is not None:
                _check_rebind(node.args.kwarg.annotation)
            return
        if isinstance(node, ast.ClassDef):
            if node.name in protected:
                raise ValueError(
                    f"unsupported generated Inductor kernel compilation: rebound target {node.name!r}"
                )
            for expr in (*node.decorator_list, *node.bases, *getattr(node, "type_params", ())):
                _check_rebind(expr)
            for kw in node.keywords:
                _check_rebind(kw.value)
            return
        if isinstance(node, ast.Lambda):
            for expr in (*node.args.defaults, *node.args.kw_defaults):
                _check_rebind(expr)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            _check_rebind(node.generators[0].iter)
            for child in ast.iter_child_nodes(node):
                if child is node.generators[0]:
                    for if_expr in child.ifs:
                        _check_comp_walrus(if_expr)
                else:
                    _check_comp_walrus(child)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            if node.id in protected and node is not allowed_stores.get(node.id):
                raise ValueError(
                    f"unsupported generated Inductor kernel compilation: rebound target {node.id!r}"
                )
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
            if node.id in protected and node not in allowed_dels:
                raise ValueError(
                    f"unsupported generated Inductor kernel compilation: rebound target {node.id!r}"
                )
        elif isinstance(node, ast.alias):
            if node.name == "*":
                raise ValueError("unsupported generated Inductor kernel compilation: wildcard import")
            bound = node.asname or node.name.split(".")[0]
            if bound in protected and node not in allowed_imports:
                raise ValueError(
                    f"unsupported generated Inductor kernel compilation: rebound target {bound!r}"
                )
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)) and node.name in protected:
            raise ValueError(
                f"unsupported generated Inductor kernel compilation: rebound target {node.name!r}"
            )
        elif isinstance(node, ast.MatchMapping) and node.rest in protected:
            raise ValueError(
                f"unsupported generated Inductor kernel compilation: rebound target {node.rest!r}"
            )
        for child in ast.iter_child_nodes(node):
            _check_rebind(child)

    for stmt in tree.body:
        _check_rebind(stmt)

    table = _table if _table is not None else symtable.symtable(source, "<generated>", "exec")

    def _check_nested_global_writes(scope):
        for child in scope.get_children():
            for symbol in child.get_symbols():
                if (symbol.is_global()
                        and (symbol.is_assigned() or symbol.is_imported())
                        and symbol.get_name() in protected):
                    raise ValueError(
                        f"unsupported generated Inductor kernel compilation: rebound target {symbol.get_name()!r}"
                    )
            _check_nested_global_writes(child)

    _check_nested_global_writes(table)

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module == "torch._inductor.async_compile":
                for alias in node.names:
                    if alias.name in ("triton", "*") or (alias.name == "AsyncCompile" and alias.asname):
                        raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(node)}")
            elif any(alias.name in ("async_compile", "AsyncCompile") for alias in node.names):
                raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(node)}")
            elif node.module and node.module.endswith("async_compile"):
                raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(node)}")
        elif isinstance(node, ast.Import):
            if any(alias.name.endswith(".async_compile") or alias.name == "async_compile" for alias in node.names):
                raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(node)}")
        elif isinstance(node, ast.Attribute) and node.attr in ("AsyncCompile", "async_compile"):
            raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(node)}")
        elif (isinstance(node, ast.Call)
              and isinstance(node.func, ast.Attribute)
              and isinstance(node.func.value, ast.Name)
              and node.func.value.id == "async_compile"):
            if not _is_allowed_async_compile_method(node.func.attr):
                raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(node)}")
            direct_receivers.add(node.func.value)
            if node.func.attr == "triton":
                _triton_call_args(node)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "async_compile"
                and node.func.attr == "triton"
                and node not in direct_triton_calls):
            raise ValueError(f"unsupported generated Inductor kernel compilation: {ast.unparse(node)}")
        if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
            continue
        if node.id == "async_compile" and node not in direct_receivers:
            raise ValueError("unsupported generated Inductor kernel compilation: indirect async_compile reference")
        if node.id == "AsyncCompile" and node not in direct_constructors:
            raise ValueError("unsupported generated Inductor kernel compilation: unsupported AsyncCompile binding")


def _class_global_reads(tree, table):
    """Collect names read in class bodies before an unconditional class-body binding."""
    reads = set()
    free_by_class = {}

    def _collect_class_free(scope):
        if scope.get_type() == "class":
            free_by_class[(scope.get_lineno(), scope.get_name())] = frozenset(
                sym.get_name() for sym in scope.get_symbols() if sym.is_free()
            )
        for child in scope.get_children():
            _collect_class_free(child)

    _collect_class_free(table)

    def _collect_target_stores(target, out):
        if isinstance(target, ast.Name) and isinstance(target.ctx, ast.Store):
            out.add(target.id)
        elif isinstance(target, (ast.Tuple, ast.List, ast.Starred)):
            for child in ast.iter_child_nodes(target):
                _collect_target_stores(child, out)

    def _discard_unbinds(node, bound):
        if node is None or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Del):
            bound.discard(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.discard(node.name)
        for child in ast.iter_child_nodes(node):
            _discard_unbinds(child, bound)

    def _visit_def_header(node, bound, *, in_comp=False):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for expr in (*node.decorator_list, *node.args.defaults, *node.args.kw_defaults, node.returns,
                         *getattr(node, "type_params", ())):
                _visit_expr(expr, bound, in_comp=in_comp)
            for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                _visit_expr(arg.annotation, bound, in_comp=in_comp)
            if node.args.vararg is not None:
                _visit_expr(node.args.vararg.annotation, bound, in_comp=in_comp)
            if node.args.kwarg is not None:
                _visit_expr(node.args.kwarg.annotation, bound, in_comp=in_comp)
        elif isinstance(node, ast.ClassDef):
            for expr in (*node.decorator_list, *node.bases, *getattr(node, "type_params", ())):
                _visit_expr(expr, bound, in_comp=in_comp)
            for kw in node.keywords:
                _visit_expr(kw.value, bound, in_comp=in_comp)
        elif isinstance(node, ast.Lambda):
            for expr in (*node.args.defaults, *node.args.kw_defaults):
                _visit_expr(expr, bound, in_comp=in_comp)

    def _visit_delete_target(target, bound):
        if isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                _visit_delete_target(elt, bound)
        else:
            _visit_expr(target, bound)
            if isinstance(target, ast.Name):
                bound.discard(target.id)

    def _visit_expr(node, bound, *, in_comp=False):
        if node is None:
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            _visit_def_header(node, bound, in_comp=in_comp)
            return
        if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            _visit_expr(node.generators[0].iter, bound, in_comp=in_comp)
            comp_bound = set(bound) if in_comp else set()
            for index, gen in enumerate(node.generators):
                if index > 0:
                    _visit_expr(gen.iter, comp_bound, in_comp=True)
                _visit_expr(gen.target, comp_bound, in_comp=True)
                _collect_target_stores(gen.target, comp_bound)
                for if_expr in gen.ifs:
                    _visit_expr(if_expr, comp_bound, in_comp=True)
            if isinstance(node, ast.DictComp):
                _visit_expr(node.key, comp_bound, in_comp=True)
                _visit_expr(node.value, comp_bound, in_comp=True)
            else:
                _visit_expr(node.elt, comp_bound, in_comp=True)
            return
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id not in bound and node.id not in current_free:
                reads.add(node.id)
            return
        for child in ast.iter_child_nodes(node):
            _visit_expr(child, bound, in_comp=in_comp)

    def _visit_stmt(stmt, bound):
        if isinstance(stmt, ast.Assign):
            _visit_expr(stmt.value, bound)
            for target in stmt.targets:
                _visit_expr(target, bound)
                _collect_target_stores(target, bound)
        elif isinstance(stmt, ast.AnnAssign):
            if not isinstance(stmt.target, ast.Name):
                _visit_expr(stmt.target, bound)
            _visit_expr(stmt.annotation, bound)
            _visit_expr(stmt.value, bound)
            if isinstance(stmt.target, ast.Name) and stmt.value is not None:
                bound.add(stmt.target.id)
        elif isinstance(stmt, ast.AugAssign):
            _visit_expr(stmt.target, bound)
            _visit_expr(stmt.value, bound)
            if isinstance(stmt.target, ast.Name):
                if stmt.target.id not in bound and stmt.target.id not in current_free:
                    reads.add(stmt.target.id)
                bound.add(stmt.target.id)
        elif isinstance(stmt, ast.Delete):
            for target in stmt.targets:
                _visit_delete_target(target, bound)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            _visit_def_header(stmt, bound)
            bound.add(stmt.name)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            for alias in stmt.names:
                if alias.name != "*":
                    bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            _visit_expr(stmt.iter, bound)
            _discard_unbinds(stmt, bound)
            body_bound = set(bound)
            _visit_expr(stmt.target, body_bound)
            _collect_target_stores(stmt.target, body_bound)
            for inner in stmt.body:
                _visit_stmt(inner, body_bound)
            else_bound = set(bound)
            for inner in stmt.orelse:
                _visit_stmt(inner, else_bound)
        elif isinstance(stmt, ast.While):
            _discard_unbinds(stmt, bound)
            _visit_expr(stmt.test, bound)
            body_bound = set(bound)
            for inner in stmt.body:
                _visit_stmt(inner, body_bound)
            else_bound = set(bound)
            for inner in stmt.orelse:
                _visit_stmt(inner, else_bound)
        elif isinstance(stmt, ast.If):
            _visit_expr(stmt.test, bound)
            then_bound = set(bound)
            for inner in stmt.body:
                _visit_stmt(inner, then_bound)
            else_bound = set(bound)
            for inner in stmt.orelse:
                _visit_stmt(inner, else_bound)
            _discard_unbinds(stmt, bound)
            bound.update(then_bound & else_bound)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            body_bound = set(bound)
            for item in stmt.items:
                _visit_expr(item.context_expr, body_bound)
                if item.optional_vars is not None:
                    _visit_expr(item.optional_vars, body_bound)
                    _collect_target_stores(item.optional_vars, body_bound)
            for inner in stmt.body:
                _visit_stmt(inner, body_bound)
            _discard_unbinds(stmt, bound)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            body_bound = set(bound)
            for inner in stmt.body:
                _visit_stmt(inner, body_bound)
            orelse_bound = set(body_bound)
            for inner in stmt.orelse:
                _visit_stmt(inner, orelse_bound)
            handler_entry = set(bound)
            for inner in stmt.body:
                _discard_unbinds(inner, handler_entry)
            normal_exits = [orelse_bound]
            for handler in stmt.handlers:
                _visit_expr(handler.type, handler_entry)
                handler_bound = set(handler_entry)
                if handler.name:
                    handler_bound.add(handler.name)
                for inner in handler.body:
                    _visit_stmt(inner, handler_bound)
                if handler.name:
                    handler_bound.discard(handler.name)
                normal_exits.append(handler_bound)
                if isinstance(stmt, ast.TryStar):
                    _discard_unbinds(handler, handler_entry)
            after_try_except = set.intersection(*normal_exits)
            finally_entry = set(bound)
            for branch in (stmt.body, stmt.handlers, stmt.orelse):
                for inner in branch:
                    _discard_unbinds(inner, finally_entry)
            finally_bound = set(finally_entry)
            for inner in stmt.finalbody:
                _visit_stmt(inner, finally_bound)
            post_bound = set(after_try_except)
            for inner in stmt.finalbody:
                _discard_unbinds(inner, post_bound)
            post_bound.update(finally_bound)
            bound.clear()
            bound.update(post_bound)
        elif isinstance(stmt, ast.Match):
            _visit_expr(stmt.subject, bound)
            for case in stmt.cases:
                _visit_expr(case.pattern, bound)
                case_bound = set(bound)
                for pat in ast.walk(case.pattern):
                    if isinstance(pat, (ast.MatchAs, ast.MatchStar)) and pat.name:
                        case_bound.add(pat.name)
                    elif isinstance(pat, ast.MatchMapping) and pat.rest:
                        case_bound.add(pat.rest)
                _visit_expr(case.guard, case_bound)
                for inner in case.body:
                    _visit_stmt(inner, case_bound)
            _discard_unbinds(stmt, bound)
        else:
            _discard_unbinds(stmt, bound)
            _visit_expr(stmt, bound)

    current_free = frozenset()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            current_free = free_by_class.get((node.lineno, node.name), frozenset())
            bound = set()
            for stmt in node.body:
                _visit_stmt(stmt, bound)
    return reads


def _module_global_names(table, tree):
    names = set()

    def walk(scope):
        is_module = scope.get_type() == "module"
        for symbol in scope.get_symbols():
            if (is_module or symbol.is_global()) and (
                symbol.is_referenced() or symbol.is_assigned() or symbol.is_imported()
            ):
                names.add(symbol.get_name())
        for child in scope.get_children():
            walk(child)

    walk(table)
    names.update(_class_global_reads(tree, table))
    return names


def _source_kernel_refs(source, *, include_keys=False):
    """Collect module-level kernel names, async_compile.triton names, and optionally cache keys."""
    if include_keys:
        from torch._inductor.async_compile import CompiledTritonKernels

    tree = ast.parse(source)
    table = symtable.symtable(source, "<generated>", "exec")
    _validate_async_compile_ast(tree, source, _table=table)
    names = _module_global_names(table, tree)
    keys = set() if include_keys else None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "async_compile.triton":
            kernel_name, source_arg = _triton_call_args(node)
            names.add(kernel_name)
            if include_keys:
                keys.add(CompiledTritonKernels.key(source_arg.value))
    return (names, keys) if include_keys else names


def _needs_relocate_or_freeze(original, freeze_tuning):
    target = _DEVICE.get()
    return (target is not None and target != original) or freeze_tuning or _FREEZE_TUNING.get()


def _filter_static_autotuners(bundle, source, bound_keys=None):
    # Epilogue-fusion benchmarking bundles template candidates that final code never names;
    # only static autotuners still named in the generated module require an async_compile binding.
    entries = () if bundle is None else bundle.static_autotuners
    if not entries:
        if bound_keys is None and ("async_compile" in source or "AsyncCompile" in source):
            _, bound_keys = _source_kernel_refs(source, include_keys=True)
        if bound_keys:
            raise ValueError(
                "compiled forward is missing static Inductor kernels: "
                + ", ".join(sorted(bound_keys))
            )
        return []
    referenced_names = None
    if bound_keys is None:
        referenced_names, bound_keys = _source_kernel_refs(source, include_keys=True)
    # Torch loads duplicate cache keys in list order (last snapshot wins); keep only the
    # effective snapshot per bound key while validating every unbound entry against source refs.
    retained = {}
    for entry_kernel in entries:
        if entry_kernel.cache_key in bound_keys:
            retained.pop(entry_kernel.cache_key, None)
            retained[entry_kernel.cache_key] = entry_kernel
            continue
        if referenced_names is None:
            referenced_names = _source_kernel_refs(source)
        if entry_kernel.kernel_name in referenced_names:
            raise ValueError(
                "compiled forward has unbound static Inductor kernels: "
                f"{entry_kernel.kernel_name} ({entry_kernel.cache_key})"
            )
    missing = [key for key in bound_keys if key not in retained]
    if missing:
        raise ValueError(
            "compiled forward is missing static Inductor kernels: "
            + ", ".join(sorted(missing))
        )
    return list(retained.values())


def _freeze_tuning_winners(bundle):
    """Preserve completed compile-time selections while rebuilding launchers.

    Torch rechecks a serialized static winner as a one-config cache entry and
    can reopen occupancy search when it rebuilds launchers. Prepared forwards
    retain the selected config; all search and optional refinement must finish
    before serialization.
    """
    # Torch loads duplicate cache keys in list order. Only the final snapshot
    # for each key is effective; preceding snapshots can predate autotuning.
    entries = {}
    for entry in bundle.static_autotuners:
        entries.pop(entry.cache_key, None)
        entries[entry.cache_key] = entry
    validated = []
    for entry in entries.values():
        kernel = entry.kernel
        if len(kernel.compile_results) != 1 or not kernel.is_statically_launchable():
            raise ValueError(f"compiled kernel {entry.kernel_name} has unresolved tuning candidates")
        result, = kernel.compile_results
        config = result.config
        config_state = result._flare_config_state if hasattr(result, "_flare_config_state") else None
        metadata = kernel.inductor_meta
        found_by_coordesc = (
            config_state.get("found_by_coordesc", getattr(type(config), "found_by_coordesc", False))
            if config_state is not None
            else getattr(config, "found_by_coordesc", False)
        )
        found_by_combo = (
            config_state.get("found_by_combo_autotune", getattr(type(config), "found_by_combo_autotune", False))
            if config_state is not None
            else getattr(config, "found_by_combo_autotune", False)
        )
        if (metadata.get("coordinate_descent_tuning", False)
                and kernel._should_coordesc_tune
                and not found_by_coordesc):
            raise ValueError(f"compiled kernel {entry.kernel_name} has pending coordinate-descent tuning")
        if (metadata.get("combo_tuning_groups")
                and not found_by_combo):
            raise ValueError(f"compiled kernel {entry.kernel_name} has pending combo tuning")
        validated.append((kernel, config, config_state, metadata))
    for kernel, config, config_state, metadata in validated:
        if config_state is not None:
            config.__dict__.clear()
            config.__dict__.update(config_state)
        kernel.inductor_meta = {**metadata, "dynamic_scale_rblock": False,
                                "coordinate_descent_tuning": False}
        kernel.__dict__.pop("_could_rblock_scale", None)
    bundle.static_autotuners[:] = entries.values()


def relocate_inductor(entry, original, *, freeze_tuning=False):
    if not _needs_relocate_or_freeze(original, freeze_tuning):
        return
    target = _DEVICE.get()
    relocate = target is not None and target != original
    freeze_tuning = freeze_tuning or _FREEZE_TUNING.get()
    from torch._inductor.codecache import code_hash
    from torch._inductor.output_code import CompiledFxGraph
    from torch.utils._ordered_set import OrderedSet

    graph = entry.compiled_fw.result
    if entry.compiled_bw is not None or not isinstance(graph, CompiledFxGraph):
        raise ValueError("device binding requires a compiled inference forward")
    if graph.device_idxs != OrderedSet((original.index,)):
        raise ValueError("compiled forward must use one CUDA device")
    if not relocate:
        bundle = graph._triton_bundle
        retained = _filter_static_autotuners(bundle, graph.source_code)
        if bundle is not None:
            retained_bundle = replace(bundle, static_autotuners=retained)
            _freeze_tuning_winners(retained_bundle)
            graph._triton_bundle = retained_bundle
        return
    kernel_keys = {}
    rebound_source = _device_source(graph.source_code, original.index, target.index, kernel_keys)
    bundle = graph._triton_bundle
    retained = _filter_static_autotuners(bundle, rebound_source, kernel_keys)
    if bundle is not None and freeze_tuning:
        frozen_bundle = replace(bundle, static_autotuners=retained)
        _freeze_tuning_winners(frozen_bundle)
        retained = frozen_bundle.static_autotuners
    graph.source_code = rebound_source
    graph.cache_key = code_hash(rebound_source)
    graph.device_idxs = OrderedSet((target.index,))
    if bundle:
        autotuners = []
        for entry_kernel in retained:
            kernel = entry_kernel.kernel
            kernel.device_props = kernel.device_props._replace(index=target.index)
            kernel.triton_meta["device"] = target.index
            for result in kernel.compile_results:
                result.compile_meta["device"] = target.index
            autotuners.append(replace(entry_kernel, cache_key=kernel_keys[entry_kernel.cache_key]))
        graph._triton_bundle = replace(bundle,
            kernel_artifacts=[replace(item, device=target.index) for item in bundle.kernel_artifacts],
            static_autotuners=autotuners)
