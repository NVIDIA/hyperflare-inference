# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for wrapped Triton kernel constexpr argument completeness.

PyTorch's ``torch._higher_order_ops.triton_kernel_wrap.generate_ttir`` requires
every parameter in ``kernel.arg_names`` (including defaulted ``tl.constexpr``
parameters) to be supplied at the ``wrap_triton`` call site. Omitting any
defaulted parameter raises ``ValueError`` inside ``identify_accessed_tensors``
and causes Inductor functionalization to assume every input tensor is mutated.
"""

from __future__ import annotations

import logging
import os
import sys
from types import SimpleNamespace

import pytest
import torch
import triton
from torch._higher_order_ops import triton_kernel_wrap
from torch._higher_order_ops.triton_kernel_wrap import (
    generate_ttir,
    get_mutated_tensors,
    identify_accessed_tensors,
    kernel_side_table,
)
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx
from triton.backends.compiler import GPUTarget
from triton.runtime.autotuner import Autotuner

from ignition.components import sampling as sampling_mod
from ignition.components.completion import (
    EMITTED_COUNT_FIELD,
    TOKEN_FIELD,
    CompletionOutputs,
)
from ignition.components.grammar_delivery import GrammarDeliveryState, mailbox_words
from ignition.components.sampling import DeviceRequestState, PreparedSampling
from ignition.components.state import StateLayout
from ignition.components.state_transfer import PreparedStateTransfer, StateCommands
from ignition.preparation import triton as triton_prep
from ignition.preparation.compilation import _mutated_tensors


@pytest.fixture(autouse=True)
def _isolate_kernel_side_table():
    names = ("id_to_kernel", "kernel_to_id", "constant_args")
    with kernel_side_table.lock:
        saved = {name: getattr(kernel_side_table, name).copy() for name in names}
        for name in names:
            setattr(kernel_side_table, name, {})
    try:
        yield
    finally:
        with kernel_side_table.lock:
            for name, table in saved.items():
                setattr(kernel_side_table, name, table)


class _OfflineCudaDriver:
    def get_current_target(self):
        return GPUTarget("cuda", 120, 32)


def _install_offline_cuda_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.environ.get("TRITON_INTERPRET") == "1":
        pytest.skip("TTIR generation is disabled under TRITON_INTERPRET=1")
    monkeypatch.setattr(triton.runtime.driver, "_active", _OfflineCudaDriver())


class _StubCompiled:
    def __getitem__(self, grid):
        return lambda *args: None


def _unwrap_jit(kernel):
    return kernel.fn if isinstance(kernel, Autotuner) else kernel


def _assert_triton_nodes_analyze_cleanly(
    traced,
    expected_writes_by_kernel: dict[str, set[str]],
    caplog: pytest.LogCaptureFixture,
) -> list[tuple[str, dict]]:
    nodes = [
        node
        for node in traced.graph.nodes
        if node.op == "call_function"
        and node.target is torch.ops.higher_order.triton_kernel_wrapper_mutation
    ]
    assert nodes, "expected at least one triton_kernel_wrapper_mutation node in traced graph"

    recorded: list[tuple[str, dict]] = []
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=triton_kernel_wrap.log.name):
        for node in nodes:
            kernel_idx = node.kwargs["kernel_idx"]
            constant_args_idx = node.kwargs["constant_args_idx"]
            tma_meta = node.kwargs["tma_descriptor_metadata"]
            kernel = kernel_side_table.get_kernel(kernel_idx)
            constant_args = kernel_side_table.get_constant_args(constant_args_idx)
            val_kwargs = torch.fx.map_arg(node.kwargs["kwargs"], lambda arg: arg.meta["val"])
            combined = {**val_kwargs, **constant_args}

            raw_kernel = _unwrap_jit(kernel)
            fn_name = raw_kernel.fn.__name__

            # Exercise PyTorch's real TTIR generation and read/write analysis directly.
            ttir_module, _ = generate_ttir(kernel, dict(combined), tma_meta)
            assert ttir_module is not None

            missing = [name for name in raw_kernel.arg_names if name not in combined]
            assert not missing, f"{fn_name} omitted kernel parameters at wrap_triton site: {missing}"

            accesses = identify_accessed_tensors(kernel, dict(combined), tma_meta)
            writes = {dep.name for dep in accesses.read_writes.writes if isinstance(val_kwargs.get(dep.name), torch.Tensor)}
            mutated_names = set(get_mutated_tensors(kernel_idx, constant_args_idx, val_kwargs, tma_meta))
            assert writes == mutated_names
            assert writes == expected_writes_by_kernel[fn_name], (
                f"{fn_name}: expected mutated tensors {expected_writes_by_kernel[fn_name]}, got {writes}"
            )

            # Verify Ignition's own compilation._mutated_tensors agrees on the exact FX nodes.
            expected_nodes = [node.kwargs["kwargs"][name] for name in sorted(expected_writes_by_kernel[fn_name])]
            actual_nodes = _mutated_tensors(node)
            assert len(actual_nodes) == len(expected_nodes)
            assert set(actual_nodes) == set(expected_nodes)

            recorded.append((fn_name, dict(combined)))

    fallback_warnings = [
        rec.getMessage()
        for rec in caplog.records
        if "Encountered an exception in identify_accessed_tensors" in rec.getMessage()
    ]
    assert not fallback_warnings, f"identify_accessed_tensors fell back to all-mutated: {fallback_warnings}"
    return recorded


def test_prepared_sampling_grammar_commit_triton_wrap_passes_all_constexpr_args(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_offline_cuda_driver(monkeypatch)
    monkeypatch.setattr(triton_prep, "warmup_triton", lambda *args, **kwargs: _StubCompiled())
    monkeypatch.setitem(sys.modules, "flashinfer", SimpleNamespace(sampling=SimpleNamespace()))
    monkeypatch.setattr(
        sampling_mod,
        "probability_filter_workspace",
        lambda rows, vocab, device: torch.empty((1024,), dtype=torch.uint8, device=device),
    )

    with FakeTensorMode():
        device = torch.device("cuda:0")
        cap, vocab, rows, commit_cap = 4, 128, 2, 8
        state = DeviceRequestState.allocate(device, vocab_size=vocab, capacity=cap)
        gd = GrammarDeliveryState(
            mailbox=SimpleNamespace(
                device_view=torch.zeros((mailbox_words(cap, commit_cap),), dtype=torch.int64, device=device)
            ),
            row_mask_index=torch.full((8,), -1, dtype=torch.int32, device=device),
            masks=torch.full((8, 4), -1, dtype=torch.int32, device=device),
            last_commit_seq=torch.zeros((cap,), dtype=torch.int64, device=device),
            last_emitted_count=torch.zeros((cap,), dtype=torch.int32, device=device),
            last_emitted_tokens=torch.full((cap, commit_cap), -1, dtype=torch.int64, device=device),
            ready=SimpleNamespace(cuda_event=1),
            max_lanes=cap,
            max_packed_rows=8,
            mask_words=4,
            commit_token_capacity=commit_cap,
            single_row_offsets=torch.zeros((cap,), dtype=torch.int32, device=device),
            single_row_counts=torch.ones((cap,), dtype=torch.int32, device=device),
        )
        logits = torch.zeros((rows, vocab), dtype=torch.float32, device=device)
        slots = torch.zeros((rows,), dtype=torch.int32, device=device)
        epochs = torch.ones((rows,), dtype=torch.int64, device=device)
        live = torch.ones((1,), dtype=torch.int32, device=device)
        completion = CompletionOutputs.allocate((2, cap, 16 + commit_cap), device=device)
        frame = torch.zeros((1,), dtype=torch.int32, device=device)
        sequence = torch.ones((1,), dtype=torch.int64, device=device)

        sampler = PreparedSampling(
            logits, state, slots, epochs, live, completion, frame, sequence, grammar_delivery=gd
        )
        # Skip only FlashInfer runtime calls inside prepare(); exercise real _compile() for all Triton ops.
        monkeypatch.setattr(sampler, "_filter_scores", lambda *args, **kwargs: None)
        sampler.prepare()

        expected_writes = {
            "_scores_row_masks": {"Scores"},
            "_sampling_metadata": {"PackedK", "PackedMinP", "PackedOffset", "PackedP", "PackedSeed"},
            "_sanitize_scores": {"Scores"},
            "_normalize_probs": {"Probability"},
            "_complete": {"Counter", "Counts", "Error", "Generated", "Pending", "Records", "Status"},
            "_record_single_token_grammar_commit": {
                "LastCommitSeq",
                "LastEmittedCount",
                "LastEmittedTokens",
            },
        }

        def direct_step():
            sampler._scores()
            sampler._metadata()
            sampler._sanitize()
            sampler._normalize()
            sampler._complete()
            sampler._grammar_commit()

        traced_direct = make_fx(direct_step, tracing_mode="fake", _allow_non_fake_inputs=True)()
        direct_calls = _assert_triton_nodes_analyze_cleanly(traced_direct, expected_writes, caplog)
        commit_calls = [consts for name, consts in direct_calls if name == "_record_single_token_grammar_commit"]
        assert len(commit_calls) == 1
        assert commit_calls[0]["EMITTED_COUNT_OFFSET"] == EMITTED_COUNT_FIELD
        assert commit_calls[0]["TOKEN_OFFSET"] == TOKEN_FIELD

        # Functional mode replaces row operands at run time via launch_triton; verify it preserves all args too.
        sampler.functional(session=None, dynamic_inputs=True)
        row_inputs = {"slots": slots, "generations": epochs, "live_rows": live, "sample_enabled": torch.ones((rows,), dtype=torch.int32, device=device)}

        def functional_commit():
            sampler._launch_with_scratch(sampler._grammar_commit, {}, row_inputs)

        traced_func = make_fx(functional_commit, tracing_mode="fake", _allow_non_fake_inputs=True)()
        func_calls = _assert_triton_nodes_analyze_cleanly(traced_func, expected_writes, caplog)
        assert len(func_calls) == 1
        assert func_calls[0][0] == "_record_single_token_grammar_commit"
        assert func_calls[0][1]["EMITTED_COUNT_OFFSET"] == EMITTED_COUNT_FIELD
        assert func_calls[0][1]["TOKEN_OFFSET"] == TOKEN_FIELD


def test_prepared_state_transfer_copy_pages_triton_wrap_passes_all_constexpr_args(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_offline_cuda_driver(monkeypatch)
    monkeypatch.setattr(triton_prep, "warmup_triton", lambda *args, **kwargs: _StubCompiled())

    with FakeTensorMode():
        device = torch.device("cuda:0")
        cap = 4
        layout = StateLayout.from_specs([
            ("consumed_tokens", (1,), torch.int64),
            ("target_page", (128,), torch.uint8),
            ("draft_page", (256,), torch.uint8),
        ])
        backing = torch.zeros((cap + 2, layout.row_bytes), dtype=torch.uint8, device=device)

        def _region(name):
            region = layout.region(name)
            return backing[:, region.offset : region.offset + region.nbytes].view(region.dtype).view(
                backing.shape[0], *region.shape
            )

        pool = SimpleNamespace(
            layout=layout,
            backing=backing,
            memory_capacity=torch.tensor([cap + 2, 4], dtype=torch.int64, device=device),
            region=_region,
        )
        commands = StateCommands.allocate(device, capacity=cap)
        monkeypatch.setattr(commands.num_ops, "item", lambda: 0)
        tables = torch.zeros((cap, 4), dtype=torch.int32, device=device)
        trailing_tables = torch.zeros((cap, 4), dtype=torch.int32, device=device)
        pages = torch.zeros((4, 128), dtype=torch.uint8, device=device)
        trailing_pages = torch.zeros((4, 128), dtype=torch.uint8, device=device)
        state_rows = torch.zeros((cap, 8), dtype=torch.int64, device=device)
        requests = DeviceRequestState.allocate(device, vocab_size=128, capacity=cap)

        transfer = PreparedStateTransfer(
            pool,
            commands,
            tables,
            pages=[("target_page", pages)],
            page_tokens=16,
            state_rows=state_rows,
            requests=requests,
            trailing_pages=[("draft_page", trailing_pages)],
            trailing_tables=trailing_tables,
        )
        transfer.prepare()

        expected_writes = {
            "_validate": {"Errors"},
            "_validate_trailing": {"Errors"},
            "_copy_rows": {"Backing"},
            "_copy_pages": {"Backing"},
        }

        def transfer_step():
            transfer.validate()
            transfer.apply()

        traced = make_fx(transfer_step, tracing_mode="fake", _allow_non_fake_inputs=True)()
        calls = _assert_triton_nodes_analyze_cleanly(traced, expected_writes, caplog)
        copy_page_parts = [consts["DRAFT_PART"] for name, consts in calls if name == "_copy_pages"]
        assert copy_page_parts == [-1, 0, 1]
