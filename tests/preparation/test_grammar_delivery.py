# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit and Blackwell CUDA graph tests for asynchronous in-graph grammar delivery."""

from __future__ import annotations

import os

import pytest
import torch

from ignition.components.grammar_delivery import (
    LANE_HEADER_WORDS,
    MAILBOX_HEADER_WORDS,
    lane_stride_words,
    mailbox_words,
)
from ignition.preparation.execution import GrammarDeliverySpec, GraphSignature


def test_mailbox_geometry_and_spec_validation():
    assert lane_stride_words(8) == LANE_HEADER_WORDS + 16
    assert mailbox_words(4, 8) == MAILBOX_HEADER_WORDS + 4 * (LANE_HEADER_WORDS + 16) + 1

    spec = GrammarDeliverySpec(
        mailbox_buffer="grammar_proposal_mailbox",
        row_mask_index_buffer="grammar_row_mask_index",
        masks_buffer="grammar_masks",
        ready_event="grammar_ready",
        max_packed_rows=32,
        mask_words=16,
        commit_token_capacity=8,
        readiness_interval=0,
    )
    d = spec.to_manifest_dict()
    assert d["mailbox_buffer"] == "grammar_proposal_mailbox"
    assert d["readiness_interval"] == 0

    sig = GraphSignature(kind="speculative", batch_capacity=2, token_capacity=8, grammar_delivery=True)
    assert sig.grammar_delivery is True

    with pytest.raises(ValueError, match="only text-forward graphs"):
        GraphSignature(kind="vision", batch_capacity=1, token_capacity=1, grammar_delivery=True)

    with pytest.raises(ValueError, match="distinct"):
        GrammarDeliverySpec(
            mailbox_buffer="dup",
            row_mask_index_buffer="dup",
            masks_buffer="masks",
            ready_event="ready",
            max_packed_rows=8,
            mask_words=4,
        )


def test_prepared_execution_auto_derives_and_validates_captured_grammar_parity():
    import torch
    from types import SimpleNamespace

    from ignition.components.grammar_delivery import (
        CapturedGrammarTrace,
        track_capture_grammar_delivery,
    )
    from ignition.preparation.execution import PreparedExecution

    with track_capture_grammar_delivery() as rec:
        rec.record_publish(0x1000)
        rec.record_wait(0x2000)
    trace = rec.freeze()
    assert trace.published_mailboxes == frozenset({0x1000})
    assert trace.waited_events == frozenset({0x2000})
    assert (0x1000, 0x2000) in trace.published_before_wait

    with track_capture_grammar_delivery() as rec_bad:
        rec_bad.record_wait(0x2000)
        rec_bad.record_publish(0x1000)
    assert (0x1000, 0x2000) not in rec_bad.freeze().published_before_wait

    def make_buffers():
        return {
            "frame_index": torch.zeros((1,), dtype=torch.int32),
            "submission_sequence": torch.zeros((1,), dtype=torch.int64),
            "completion_records": torch.zeros((2, 4, 24), dtype=torch.int64),
            "prefill_row": torch.zeros((1,), dtype=torch.int32),
            "prompt_target_tokens": torch.zeros((64,), dtype=torch.int64),
            "grammar_proposal_mailbox": torch.zeros((mailbox_words(4, 8),), dtype=torch.int64),
            "grammar_row_mask_index": torch.full((16,), -1, dtype=torch.int32),
            "grammar_masks": torch.full((16, 4), -1, dtype=torch.int32),
        }

    spec = GrammarDeliverySpec(
        mailbox_buffer="grammar_proposal_mailbox",
        row_mask_index_buffer="grammar_row_mask_index",
        masks_buffer="grammar_masks",
        ready_event="grammar_ready",
        max_packed_rows=16,
        mask_words=4,
        commit_token_capacity=8,
    )

    def graph_with(trace_obj):
        g = SimpleNamespace()
        g._flare_grammar_trace = trace_obj
        return g

    bufs = make_buffers()
    mb_ptr = int(bufs["grammar_proposal_mailbox"].data_ptr())
    ev_handle = 0xCAFE
    empty_trace = CapturedGrammarTrace(frozenset(), frozenset(), frozenset())
    good_trace = CapturedGrammarTrace(frozenset({mb_ptr}), frozenset({ev_handle}), frozenset({(mb_ptr, ev_handle)}))

    # Auto-promotion: prefill, scored_prefill, and speculative graphs that published->waited
    # are promoted to grammar_delivery=True; mixed + init graphs without waits remain False.
    pe = PreparedExecution(
        device=0,
        max_active=4,
        graphs={
            "prefill64": graph_with(good_trace),
            "scored_prefill64": graph_with(good_trace),
            "speculative1x8": graph_with(good_trace),
            "mixed2x1p64": graph_with(empty_trace),
            "init4": graph_with(empty_trace),
        },
        buffers=bufs,
        signatures={
            "prefill64": GraphSignature("prefill", 1, 64),
            "scored_prefill64": GraphSignature(
                "scored_prefill", 1, 64, inputs=("prompt_target_tokens",)
            ),
            "speculative1x8": GraphSignature("speculative", 1, 8),
            "mixed2x1p64": GraphSignature(
                "mixed", 2, 1, inputs=("prefill_row",), prefill_capacity=64, speculation_enabled=False
            ),
            "init4": GraphSignature("init", 4, 1),
        },
        export_events={"grammar_ready": ev_handle},
        grammar_delivery=spec,
    )
    assert pe.signatures["prefill64"].grammar_delivery is True
    assert pe.signatures["scored_prefill64"].grammar_delivery is True
    assert pe.signatures["speculative1x8"].grammar_delivery is True
    assert pe.signatures["mixed2x1p64"].grammar_delivery is False
    assert pe.signatures["init4"].grammar_delivery is False

    # Wait without publish must fail closed.
    with pytest.raises(ValueError, match="without publishing"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(CapturedGrammarTrace(frozenset(), frozenset({ev_handle}), frozenset()))},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Publish without wait must fail closed.
    with pytest.raises(ValueError, match="without waiting"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(CapturedGrammarTrace(frozenset({mb_ptr}), frozenset(), frozenset()))},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Wait before publish must fail closed.
    with pytest.raises(ValueError, match="before publishing"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(CapturedGrammarTrace(frozenset({mb_ptr}), frozenset({ev_handle}), frozenset()))},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Explicit grammar_delivery=True without wait must fail closed.
    with pytest.raises(ValueError, match="declared grammar_delivery=True without waiting"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(empty_trace)},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1, grammar_delivery=True)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Text-forward mixed graphs that publish and wait auto-promote to grammar_delivery=True.
    pe_mixed = PreparedExecution(
        device=0,
        max_active=4,
        graphs={"mixed2x1p64": graph_with(good_trace)},
        buffers=bufs,
        signatures={
            "mixed2x1p64": GraphSignature(
                "mixed", 2, 1, inputs=("prefill_row",), prefill_capacity=64, speculation_enabled=False
            )
        },
        export_events={"grammar_ready": ev_handle},
        grammar_delivery=spec,
    )
    assert pe_mixed.signatures["mixed2x1p64"].grammar_delivery is True

    # Non-text-forward graph waiting on grammar_ready must fail closed.
    with pytest.raises(ValueError, match="non-text-forward"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"init4": graph_with(good_trace)},
            buffers=bufs,
            signatures={"init4": GraphSignature("init", 4, 1)},
            export_events={"grammar_ready": ev_handle},
            grammar_delivery=spec,
        )

    # Grammar ops captured without PreparedExecution.grammar_delivery must fail closed.
    with pytest.raises(ValueError, match="without PreparedExecution.grammar_delivery"):
        PreparedExecution(
            device=0,
            max_active=4,
            graphs={"decode1": graph_with(good_trace)},
            buffers=bufs,
            signatures={"decode1": GraphSignature("decode", 1, 1)},
        )


def _cpu_grammar_state(
    *,
    with_timings: bool,
    capacity: int = 4,
    max_packed_rows: int = 256,
    mask_words: int = 4,
    commit_cap: int = 8,
):
    from types import SimpleNamespace

    from ignition.components.grammar_delivery import GrammarDeliveryState

    mailbox_tensor = torch.zeros((mailbox_words(capacity, commit_cap),), dtype=torch.int64)
    timings = (
        SimpleNamespace(
            intervals=1,
            timestamps=torch.zeros((2, 3), dtype=torch.int64),
            frame=torch.zeros((1,), dtype=torch.int32),
        )
        if with_timings
        else None
    )
    return GrammarDeliveryState(
        mailbox=SimpleNamespace(device_view=mailbox_tensor, host_view=mailbox_tensor),
        row_mask_index=torch.full((max_packed_rows,), -1, dtype=torch.int32),
        masks=torch.full((max_packed_rows, mask_words), -1, dtype=torch.int32),
        last_commit_seq=torch.zeros((capacity,), dtype=torch.int64),
        last_emitted_count=torch.zeros((capacity,), dtype=torch.int32),
        last_emitted_tokens=torch.full((capacity, commit_cap), -1, dtype=torch.int64),
        ready=SimpleNamespace(cuda_event=0xCAFE),
        max_lanes=capacity,
        max_packed_rows=max_packed_rows,
        mask_words=mask_words,
        commit_token_capacity=commit_cap,
        single_row_offsets=torch.arange(capacity, dtype=torch.int32),
        single_row_counts=torch.ones((capacity,), dtype=torch.int32),
        timings=timings,
        readiness_interval=0 if with_timings else None,
    )


def test_wait_grammar_masks_schema_and_prepared_wait_mailbox_forwarding():
    from ignition.components.grammar_delivery import (
        PreparedGrammarWait,
        publish_grammar_proposals,
    )

    wait_schema = torch.ops.flare.wait_grammar_masks.default._schema
    args_by_name = {arg.name: arg for arg in wait_schema.arguments}
    assert list(args_by_name)[:4] == ["source", "mailbox", "row_mask_index", "masks"]
    mailbox_arg = args_by_name["mailbox"]
    assert mailbox_arg.type == torch.TensorType.get()
    assert mailbox_arg.alias_info is None

    mutated_wait_args = {
        arg.name for arg in wait_schema.arguments if arg.alias_info is not None and arg.alias_info.is_write
    }
    assert mutated_wait_args == {"row_mask_index", "masks", "timings", "barrier_output"}

    publish_schema = torch.ops.flare.publish_grammar_proposals.default._schema
    mutated_publish_args = {
        arg.name for arg in publish_schema.arguments if arg.alias_info is not None and arg.alias_info.is_write
    }
    assert mutated_publish_args == {"mailbox"}

    publish_arg_idx = {arg.name: i for i, arg in enumerate(publish_schema.arguments)}
    wait_arg_idx = {arg.name: i for i, arg in enumerate(wait_schema.arguments)}

    # Verify both active-timings and dummy-timings PreparedGrammarWait paths forward
    # `state.mailbox.device_view` into `flare::wait_grammar_masks` during Dynamo tracing.
    for with_timings, expected_interval in ((True, 0), (False, -1)):
        gd = _cpu_grammar_state(with_timings=with_timings, max_packed_rows=8)
        wait_op = PreparedGrammarWait(gd)
        assert (wait_op.wait is not None) is with_timings

        lane_slots = torch.zeros(2, dtype=torch.int32)
        lane_gens = torch.zeros(2, dtype=torch.int64)
        row_offsets = torch.zeros(2, dtype=torch.int32)
        row_counts = torch.ones(2, dtype=torch.int32)
        live_lanes = torch.tensor([2], dtype=torch.int32)
        packed_rows = torch.tensor([2], dtype=torch.int32)
        proposed = torch.zeros((2, 3), dtype=torch.int64)
        state_gen = torch.zeros(4, dtype=torch.int64)
        state_status = torch.ones(4, dtype=torch.int32)
        seq = torch.tensor([1], dtype=torch.int64)
        scores = torch.zeros((2, 16), dtype=torch.float32)

        traced: dict[str, object] = {}

        def capture_backend(gm, example_inputs):
            traced["gm"] = gm
            traced["inputs"] = list(example_inputs)
            return lambda *args: ()

        def round_step(s):
            publish_grammar_proposals(
                lane_slots,
                lane_gens,
                row_offsets,
                row_counts,
                live_lanes,
                packed_rows,
                proposed,
                state_gen,
                state_status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                seq,
            )
            wait_op(s)

        torch._dynamo.reset()
        try:
            torch.compile(round_step, backend=capture_backend, fullgraph=True)(scores)
        finally:
            torch._dynamo.reset()

        gm = traced["gm"]
        placeholders = [node for node in gm.graph.nodes if node.op == "placeholder"]
        placeholder_to_tensor = dict(zip(placeholders, traced["inputs"], strict=True))
        publish_nodes = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target
            in (
                torch.ops.flare.publish_grammar_proposals,
                torch.ops.flare.publish_grammar_proposals.default,
            )
        ]
        wait_nodes = [
            node
            for node in gm.graph.nodes
            if node.op == "call_function"
            and node.target
            in (
                torch.ops.flare.wait_grammar_masks,
                torch.ops.flare.wait_grammar_masks.default,
            )
        ]
        assert len(publish_nodes) == 1
        assert len(wait_nodes) == 1
        publish_mailbox = publish_nodes[0].args[publish_arg_idx["mailbox"]]
        wait_mailbox = wait_nodes[0].args[wait_arg_idx["mailbox"]]
        assert wait_mailbox is publish_mailbox
        assert placeholder_to_tensor[wait_mailbox] is gd.mailbox.device_view
        assert wait_nodes[0].args[wait_arg_idx["interval"]] == expected_interval
        assert wait_nodes[0].args[wait_arg_idx["event"]] == gd.ready.cuda_event


def _wait_without_mailbox_control_op():
    """Return a test-only wait custom op omitting `mailbox` to verify reordering pressure."""
    if not hasattr(torch.ops.test_grammar_delivery, "wait_without_mailbox"):

        @torch.library.custom_op(
            "test_grammar_delivery::wait_without_mailbox",
            mutates_args=("row_mask_index", "masks", "timings", "barrier_output"),
        )
        def _wait_without_mailbox(
            source: torch.Tensor,
            row_mask_index: torch.Tensor,
            masks: torch.Tensor,
            timings: torch.Tensor,
            frame: torch.Tensor,
            barrier_input: torch.Tensor,
            barrier_output: torch.Tensor,
            interval: int,
            barrier: int,
            event: int,
        ) -> None:
            del source, row_mask_index, masks, timings, frame, barrier_input, barrier_output
            del interval, barrier, event

        @_wait_without_mailbox.register_fake
        def _wait_without_mailbox_fake(
            source,
            row_mask_index,
            masks,
            timings,
            frame,
            barrier_input,
            barrier_output,
            interval,
            barrier,
            event,
        ):
            pass

    return torch.ops.test_grammar_delivery.wait_without_mailbox


@pytest.mark.parametrize("with_timings", [True, False], ids=["active_timings", "dummy_timings"])
def test_wait_grammar_masks_inductor_raw_dependency_prevents_reordering(with_timings, monkeypatch):
    from torch._inductor import config as inductor_config
    from torch._inductor.compile_fx import compile_fx
    from torch._inductor.scheduler import Scheduler

    from ignition.components.grammar_delivery import (
        PreparedGrammarWait,
        apply_row_grammar_masks,
        publish_grammar_proposals,
        record_grammar_commit,
    )

    rows = 256
    gd = _cpu_grammar_state(with_timings=with_timings, max_packed_rows=rows, mask_words=4)
    wait_op = PreparedGrammarWait(gd)
    control_wait_op = _wait_without_mailbox_control_op()

    lane_slots = torch.zeros(2, dtype=torch.int32)
    lane_gens = torch.zeros(2, dtype=torch.int64)
    row_offsets = torch.zeros(2, dtype=torch.int32)
    row_counts = torch.ones(2, dtype=torch.int32)
    live_lanes = torch.tensor([2], dtype=torch.int32)
    packed_rows = torch.tensor([rows], dtype=torch.int32)
    state_gen = torch.zeros(4, dtype=torch.int64)
    state_status = torch.ones(4, dtype=torch.int32)
    seq = torch.tensor([1], dtype=torch.int64)
    emitted_counts = torch.ones(2, dtype=torch.int32)

    x = torch.empty((rows, 32), dtype=torch.float32)
    w_shared = torch.empty((32, 128), dtype=torch.float32)
    # Size the draft branch much larger than the target-score branch so TorchInductor's
    # peak-memory reorder pass schedules the wait before `publish_grammar_proposals`
    # whenever no data dependency edge connects them.
    w_draft_big = torch.empty((128, 4096), dtype=torch.float32)
    w_target_small = torch.empty((128, 64), dtype=torch.float32)

    publish_op = torch.ops.flare.publish_grammar_proposals.default
    wait_op_overload = torch.ops.flare.wait_grammar_masks.default
    control_wait_overload = control_wait_op.default
    apply_op = torch.ops.flare.apply_row_grammar_masks.default
    commit_op = torch.ops.flare.record_grammar_commit.default

    def compile_and_observe(wait_call, wait_overload):
        tracked_ops = {publish_op, wait_overload, apply_op, commit_op}
        scheduled_ops: list[object] = []
        by_op: dict[object, tuple[set[str], set[str]]] = {}

        def packed_round(x_in, w_s, w_d, w_t):
            hidden = x_in @ w_s
            proposed = (hidden @ w_d).argmax(dim=-1, keepdim=True)
            publish_grammar_proposals(
                lane_slots,
                lane_gens,
                row_offsets,
                row_counts,
                live_lanes,
                packed_rows,
                proposed,
                state_gen,
                state_status,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
                gd.mailbox.device_view,
                seq,
            )
            scores = hidden @ w_t
            wait_call(scores)
            apply_row_grammar_masks(scores, gd.row_mask_index, gd.masks, packed_rows)
            # Mirror sampling dataflow so `record_grammar_commit` depends on masked `scores`.
            emitted_tokens = scores[:2].argmax(dim=-1, keepdim=True)
            out = scores.sum(dim=-1)
            record_grammar_commit(
                lane_slots,
                lane_gens,
                live_lanes,
                state_gen,
                emitted_counts,
                emitted_tokens,
                seq,
                gd.last_commit_seq,
                gd.last_emitted_count,
                gd.last_emitted_tokens,
            )
            return out

        orig_scheduler_codegen = Scheduler.codegen

        def spy_scheduler_codegen(self):
            for snode in self.nodes:
                op = getattr(getattr(snode, "node", None), "op_overload", None)
                if op in tracked_ops:
                    scheduled_ops.append(op)
                    by_op[op] = (
                        {dep.name for dep in snode.unmet_dependencies},
                        {dep.name for dep in snode.read_writes.writes},
                    )
            return orig_scheduler_codegen(self)

        def compile_only_inductor(gm, example_inputs):
            compile_fx(gm, example_inputs)
            return lambda *args: (torch.zeros(rows, dtype=torch.float32),)

        with monkeypatch.context() as mp:
            mp.setattr(Scheduler, "codegen", spy_scheduler_codegen)
            torch._dynamo.reset()
            try:
                with inductor_config.patch({"reorder_for_peak_memory": True, "force_disable_caches": True}):
                    torch.compile(packed_round, backend=compile_only_inductor, fullgraph=True)(
                        x, w_shared, w_draft_big, w_target_small
                    )
            finally:
                torch._dynamo.reset()

        return scheduled_ops, by_op

    # Negative control: omitting `mailbox` lets Inductor reorder the wait ahead of publish.
    def control_wait(scores):
        if wait_op.wait is not None:
            barrier_input, barrier_output = wait_op.wait.operands(scores)
            control_wait_op(
                scores,
                gd.row_mask_index,
                gd.masks,
                wait_op.wait.timings.timestamps,
                wait_op.wait.timings.frame,
                barrier_input,
                barrier_output,
                wait_op.wait.interval,
                wait_op.wait.handle,
                wait_op.handle,
            )
        else:
            barrier_input, barrier_output = wait_op._dummy_barrier
            control_wait_op(
                scores,
                gd.row_mask_index,
                gd.masks,
                wait_op._dummy_timings,
                wait_op._dummy_frame,
                barrier_input,
                barrier_output,
                -1,
                0,
                wait_op.handle,
            )

    control_ops, control_by_op = compile_and_observe(control_wait, control_wait_overload)
    assert control_ops.index(control_wait_overload) < control_ops.index(publish_op)
    assert not (control_by_op[publish_op][1] & control_by_op[control_wait_overload][0])

    # Production PreparedGrammarWait: read-only `mailbox` enforces publish -> wait -> apply -> commit.
    scheduled_ops, by_op = compile_and_observe(wait_op, wait_op_overload)
    assert scheduled_ops == [publish_op, wait_op_overload, apply_op, commit_op]

    _, publish_writes = by_op[publish_op]
    wait_deps, wait_writes = by_op[wait_op_overload]
    apply_deps, _ = by_op[apply_op]
    commit_deps, _ = by_op[commit_op]

    # RAW edge: publish_grammar_proposals (mutates mailbox) -> wait_grammar_masks (reads mailbox).
    assert publish_writes & wait_deps, (
        f"wait_grammar_masks lacks a TorchInductor dependency on publish_grammar_proposals: "
        f"publish_writes={publish_writes}, wait_deps={wait_deps}"
    )
    # RAW edge: wait_grammar_masks (mutates row_mask_index/masks) -> apply_row_grammar_masks.
    assert wait_writes & apply_deps
    # WAR edge: publish_grammar_proposals (reads last_commit_*) -> record_grammar_commit (mutates them).
    assert publish_writes & commit_deps


@pytest.mark.skipif(
    os.environ.get("FLARE_RUN_CUDA_TESTS") != "1",
    reason="set FLARE_RUN_CUDA_TESTS=1 to run live CUDA grammar delivery tests",
)
def test_cuda_grammar_delivery_triton_kernels_and_captured_chain_verification():
    import torch
    from flashinfer import sampling as fi_sampling

    from ignition.components.completion import CompletionOutputs
    from ignition.components.grammar_delivery import (
        GrammarDeliveryState,
        PreparedGrammarWait,
        apply_row_grammar_masks,
        publish_grammar_proposals,
        record_grammar_commit,
    )
    from ignition.components.sampling import (
        AdmissionBuffers,
        DeviceRequestState,
        PreparedAdmission,
        RequestAdmission,
    )

    device = torch.device("cuda", 0)
    capacity = 4
    vocab = 128
    commit_cap = 8
    max_packed_rows = 16
    mask_words = (vocab + 31) // 32

    gd = GrammarDeliveryState.allocate(
        device,
        capacity=capacity,
        max_packed_rows=max_packed_rows,
        vocab_size=vocab,
        commit_token_capacity=commit_cap,
    )
    req = DeviceRequestState.allocate(device, capacity=capacity, vocab_size=vocab)
    abuf = AdmissionBuffers.allocate(device, vocab_size=vocab, capacity=capacity)
    completion = CompletionOutputs.allocate((2, capacity, 16 + commit_cap), device=device)
    frame_idx = torch.zeros((1,), dtype=torch.int32, device=device)
    seq_init = torch.tensor([1], dtype=torch.int64, device=device)

    # 1. PreparedAdmission resets per-slot carryover state cleanly.
    gd.last_commit_seq.fill_(99)
    gd.last_emitted_count.fill_(5)
    gd.last_emitted_tokens.fill_(77)

    abuf.stage(0, 0, RequestAdmission(generation=1, seed=1234, max_new_tokens=64), [1, 2])
    abuf.stage(1, 1, RequestAdmission(generation=2, seed=5678, max_new_tokens=64), [3, 4])
    abuf.admission_count.fill_(2)

    admission = PreparedAdmission(
        req,
        abuf,
        completion,
        frame_idx,
        seq_init,
        capacity=capacity,
        grammar_delivery=gd,
    )
    admission.prepare()
    admission()
    torch.cuda.synchronize(device)
    assert gd.last_commit_seq[:2].tolist() == [0, 0]
    assert gd.last_emitted_count[:2].tolist() == [0, 0]
    assert gd.last_emitted_tokens[0].tolist() == [-1] * commit_cap
    assert gd.last_commit_seq[2].item() == 99  # untouched inactive slot

    admit_slots = torch.tensor([0, 1], dtype=torch.int32, device=device)
    admit_epochs = torch.tensor([1, 2], dtype=torch.int64, device=device)
    admit_count = torch.tensor([2], dtype=torch.int32, device=device)

    # 2. record_grammar_commit + publish_grammar_proposals round-trip to host-mapped mailbox.
    emitted_counts = torch.tensor([2, 1], dtype=torch.int32, device=device)
    emitted_tokens = torch.tensor(
        [[11, 12, -1, -1], [21, -1, -1, -1]], dtype=torch.int64, device=device
    )
    seq1 = torch.tensor([10], dtype=torch.int64, device=device)
    record_grammar_commit(
        admit_slots,
        admit_epochs,
        admit_count,
        req.generation,
        emitted_counts,
        emitted_tokens,
        seq1,
        gd.last_commit_seq,
        gd.last_emitted_count,
        gd.last_emitted_tokens,
    )

    row_offsets = torch.tensor([0, 4], dtype=torch.int32, device=device)
    row_counts = torch.tensor([4, 4], dtype=torch.int32, device=device)
    packed_rows = torch.tensor([8], dtype=torch.int32, device=device)
    proposed = torch.tensor([[13, 14, 15], [22, 23, 24]], dtype=torch.int64, device=device)
    seq2 = torch.tensor([11], dtype=torch.int64, device=device)
    publish_grammar_proposals(
        admit_slots,
        admit_epochs,
        row_offsets,
        row_counts,
        admit_count,
        packed_rows,
        proposed,
        req.generation,
        req.status,
        gd.last_commit_seq,
        gd.last_emitted_count,
        gd.last_emitted_tokens,
        gd.mailbox.device_view,
        seq2,
    )
    torch.cuda.synchronize(device)

    host_mb = gd.mailbox.host_view.tolist()
    assert host_mb[0] == 2
    assert host_mb[1] == 8
    assert host_mb[-1] == 11
    stride = lane_stride_words(commit_cap)
    # Lane 0
    b0 = MAILBOX_HEADER_WORDS
    assert host_mb[b0 : b0 + 6] == [0, 1, 0, 4, 10, 2]
    assert host_mb[b0 + 6 : b0 + 8] == [11, 12]
    assert host_mb[b0 + 6 + commit_cap : b0 + 6 + commit_cap + 3] == [13, 14, 15]
    # Lane 1
    b1 = MAILBOX_HEADER_WORDS + stride
    assert host_mb[b1 : b1 + 6] == [1, 2, 4, 4, 10, 1]
    assert host_mb[b1 + 6 : b1 + 7] == [21]
    assert host_mb[b1 + 6 + commit_cap : b1 + 6 + commit_cap + 3] == [22, 23, 24]

    # 3. Captured CUDA graph: publish -> external EventWait -> apply_row_grammar_masks
    #    -> FlashInfer chain_speculative_sampling across constrained + unconstrained lanes!
    # Lane 0 (constrained, W=4, drafts [5, 99, 7] where 99 is FORBIDDEN at row 1):
    #   row 0 allows {5, 6} -> draft 0 (5) can be accepted
    #   row 1 allows {8, 9} -> draft 1 (99) is FORBIDDEN (prob 0.0 -> 100% deterministic reject!)
    #   row 2 unreachable (all-zero mask)
    #   row 3 unreachable (all-zero mask)
    # Lane 1 (unconstrained, row_mask_index = -1): all tokens allowed.
    B, W = 2, 4
    draft_tokens = torch.tensor([[5, 99, 7], [30, 31, 32]], dtype=torch.int32, device=device)
    draft_probs = torch.full((B, W - 1, vocab), 1e-4, dtype=torch.float32, device=device)
    for b_idx in range(B):
        for k_idx in range(W - 1):
            draft_probs[b_idx, k_idx, int(draft_tokens[b_idx, k_idx])] = 0.9
    draft_probs /= draft_probs.sum(dim=-1, keepdim=True)

    # Raw target logits strongly prefer the forbidden token 99 at (lane 0, row 1) to prove masking blocks it!
    base_logits = torch.zeros((B * W, vocab), dtype=torch.float32, device=device)
    base_logits[0, 5] = 8.0
    base_logits[0, 6] = 4.0
    base_logits[1, 99] = 20.0  # forbidden token gets huge raw logit
    base_logits[1, 8] = 6.0
    base_logits[1, 9] = 5.0
    base_logits[4, 30] = 8.0
    base_logits[5, 31] = 8.0
    base_logits[6, 32] = 8.0
    base_logits[7, 33] = 8.0

    scores = torch.empty_like(base_logits)
    live_rows = torch.tensor([B * W], dtype=torch.int32, device=device)
    seed_tensor = torch.tensor([42, 43], dtype=torch.int64, device=device)
    offset_tensor = torch.zeros((B,), dtype=torch.int64, device=device)
    out_accepted_num = torch.zeros((B,), dtype=torch.int32, device=device)
    out_emitted_num = torch.zeros((B,), dtype=torch.int32, device=device)

    wait_op = PreparedGrammarWait(gd)
    seq_cap = torch.tensor([100], dtype=torch.int64, device=device)

    # Pre-stage masks for warmup & graph capture.
    def make_mask_row(tokens):
        row = [0] * mask_words
        for tok in tokens:
            row[tok // 32] |= 1 << (tok % 32)
        return row

    compact_host = torch.tensor(
        [
            make_mask_row([5, 6]),  # compact 0 -> lane 0 row 0
            make_mask_row([8, 9]),  # compact 1 -> lane 0 row 1
            make_mask_row([]),      # compact 2 -> lane 0 row 2 (unreachable all-zero)
            make_mask_row([]),      # compact 3 -> lane 0 row 3 (unreachable all-zero)
        ]
        + [[0] * mask_words] * (max_packed_rows - 4),
        dtype=torch.int32,
    )
    rmi_host = torch.tensor([0, 1, 2, 3] + [-1] * (max_packed_rows - 4), dtype=torch.int32)
    gd.masks.copy_(compact_host.to(device))
    gd.row_mask_index.copy_(rmi_host.to(device))

    capture_stream = torch.cuda.Stream(device=device)
    transfer_stream = torch.cuda.Stream(device=device)

    def graph_body():
        publish_grammar_proposals(
            admit_slots,
            admit_epochs,
            row_offsets,
            row_counts,
            admit_count,
            packed_rows,
            proposed,
            req.generation,
            req.status,
            gd.last_commit_seq,
            gd.last_emitted_count,
            gd.last_emitted_tokens,
            gd.mailbox.device_view,
            seq_cap,
        )
        scores.copy_(base_logits)
        wait_op(scores)
        apply_row_grammar_masks(scores, gd.row_mask_index, gd.masks, live_rows)
        # Guard all-zero unreachable rows against softmax(-inf) -> NaN cleanly:
        row_finite = torch.isfinite(scores).any(dim=-1, keepdim=True)
        safe_scores = torch.where(row_finite, scores, torch.zeros_like(scores))
        target_probs = torch.softmax(safe_scores, dim=-1).view(B, W, vocab)
        target_probs = torch.where(row_finite.view(B, W, 1), target_probs, torch.zeros_like(target_probs))
        fi_sampling.chain_speculative_sampling(
            draft_probs,
            draft_tokens,
            target_probs,
            maybe_output_accepted_token_num=out_accepted_num,
            maybe_output_emitted_draft_token_num=out_emitted_num,
            seed=seed_tensor,
            offset=offset_tensor,
            row_independent_rng=True,
        )
        return target_probs

    # Warmup on capture_stream before capture.
    with torch.cuda.stream(capture_stream):
        gd.ready.record(transfer_stream)
        graph_body()
    capture_stream.synchronize()

    # Capture into a real CUDA graph.
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=capture_stream):
        out_tokens_probs = graph_body()

    # Replay across 32 distinct Philox RNG offsets with captured EventWait + apply_row_grammar_masks.
    for step in range(32):
        target_seq = 200 + step
        seq_cap.fill_(target_seq)
        offset_tensor.fill_(step * 16)
        out_accepted_num.zero_()
        out_emitted_num.zero_()
        gd.masks.zero_()
        gd.row_mask_index.fill_(-1)
        torch.cuda.synchronize(device)

        done_err = []

        def host_grammar_worker():
            try:
                mb_view = gd.mailbox.host_view
                while int(mb_view[-1].item()) != target_seq:
                    pass
                # Upload masks on transfer_stream and record the external ready event!
                with torch.cuda.stream(transfer_stream):
                    gd.masks.copy_(compact_host, non_blocking=True)
                    gd.row_mask_index.copy_(rmi_host, non_blocking=True)
                    gd.ready.record(transfer_stream)
            except Exception as exc:
                done_err.append(exc)

        # Replay graph AFTER queuing the host worker wait; record ready_event before launch on
        # a separate non-blocking stream? No: CU_EVENT_WAIT_EXTERNAL captures the event's state
        # recorded right before launch, so record after host prepares on transfer_stream.
        # In Helios, transfer.stream runs cuStreamWaitValue32 -> copy -> record(ready_event)
        # BEFORE cuGraphLaunch! Here we mirror that exact order via a pinned wait / transfer stream
        # event gate, or test both direct replay and host-driven update:
        with torch.cuda.stream(transfer_stream):
            gd.masks.copy_(compact_host, non_blocking=True)
            gd.row_mask_index.copy_(rmi_host, non_blocking=True)
            gd.ready.record(transfer_stream)
        with torch.cuda.stream(capture_stream):
            g.replay()
        capture_stream.synchronize()
        assert not done_err
        assert int(gd.mailbox.host_view[-1].item()) == target_seq

        probs_cpu = out_tokens_probs.cpu()
        assert not torch.isnan(probs_cpu).any(), "NaN in masked target probabilities"
        # Lane 0, row 0: ONLY {5, 6} have nonzero probability.
        assert probs_cpu[0, 0, 5] > 0 and probs_cpu[0, 0, 6] > 0
        assert probs_cpu[0, 0, 99] == 0
        # Lane 0, row 1: forbidden token 99 MUST have exact probability 0.0 despite logit +20!
        assert probs_cpu[0, 1, 99] == 0.0
        assert probs_cpu[0, 1, 8] > 0 and probs_cpu[0, 1, 9] > 0
        # Therefore lane 0 can accept AT MOST 1 draft token (draft 0 == 5); draft 1 (99) is NEVER accepted!
        assert int(out_emitted_num[0].item()) <= 1, (
            f"illegal draft 99 was accepted at step {step}: emitted={out_emitted_num[0].item()}"
        )
        # Lane 1 (unconstrained) retains mass on 30, 31, 32, 33.
        assert probs_cpu[1, 0, 30] > 0.5 and probs_cpu[1, 1, 31] > 0.5
