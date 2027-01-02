# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Publish graph-produced row requests before an external table consumer waits."""

import torch
import triton
import triton.language as tl
from b12x.preparation import PreparedCall
from b12x.preparation.types import plan_from_handle, require_prepared
from b12x.sequence import ple_embedding

from ignition.preparation.tuning import declare
from ignition.components.readiness import PreparedReadinessWait, wait_for_readiness


@triton.jit
def _copy_requests(ids, live_rows, mailbox, N: tl.constexpr, BLOCK: tl.constexpr, HAS_LIMIT: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    if HAS_LIMIT:
        limit = tl.load(live_rows).to(tl.int64)
        active = (row < N) & (row < limit)
    else:
        active = row < N
    tl.store(mailbox + row, tl.load(ids + row, active, other=-1), active)


@triton.jit
def _publish(mailbox, live_rows, sequence, FLAG: tl.constexpr, HAS_COUNT: tl.constexpr):
    if HAS_COUNT:
        tl.store(mailbox + (FLAG - 1), tl.load(live_rows).to(tl.int64))
    value = tl.load(sequence)
    tl.atomic_xchg(mailbox + FLAG, value, sem="release", scope="sys")


@torch.library.custom_op("flare::publish_embedding_requests", mutates_args=("mailbox",))
def publish_requests(ids: torch.Tensor, mailbox: torch.Tensor, sequence: torch.Tensor) -> None:
    _copy_requests[(triton.cdiv(ids.numel(), 256),)](ids, mailbox, mailbox, ids.numel(), 256, False)
    _publish[(1,)](mailbox, mailbox, sequence, mailbox.numel() - 1, False)


@publish_requests.register_fake
def _publish_requests_fake(ids, mailbox, sequence):
    pass


@torch.library.custom_op("flare::publish_advisory_embedding_requests", mutates_args=("mailbox",))
def publish_advisory_requests(ids: torch.Tensor, live_rows: torch.Tensor, mailbox: torch.Tensor, sequence: torch.Tensor) -> None:
    n = ids.numel()
    _copy_requests[(triton.cdiv(n, 256),)](ids, live_rows, mailbox, n, 256, True)
    _publish[(1,)](mailbox, live_rows, sequence, mailbox.numel() - 1, True)


@publish_advisory_requests.register_fake
def _publish_advisory_requests_fake(ids, live_rows, mailbox, sequence):
    pass


@torch.library.custom_op("flare::ple_requests", mutates_args=("ids", "requests", "mailbox"))
def _requests(token_ids: torch.Tensor, query_start: torch.Tensor, history: torch.Tensor,
              num_seqs: torch.Tensor, num_tokens: torch.Tensor, multipliers: torch.Tensor,
              primes: torch.Tensor, offsets: torch.Tensor, ids: torch.Tensor,
              requests: torch.Tensor, mailbox: torch.Tensor, sequence: torch.Tensor,
              plan: int) -> None:
    state = require_prepared(plan_from_handle(plan), "sequence.ple_embedding", ids.device)
    state.hash_state.run_tensors(token_ids, query_start, history, num_seqs, num_tokens,
        multipliers, primes, offsets, ids, requests, token_count=ids.shape[0])
    _copy_requests[(triton.cdiv(ids.numel(), 256),)](ids, mailbox, mailbox, ids.numel(), 256, False)
    _publish[(1,)](mailbox, mailbox, sequence, mailbox.numel() - 1, False)


@_requests.register_fake
def _requests_fake(token_ids, query_start, history, num_seqs, num_tokens, multipliers,
                   primes, offsets, ids, requests, mailbox, sequence, plan):
    pass


@torch.library.custom_op("flare::ple_advisory_requests", mutates_args=("ids", "requests", "mailbox"))
def _advisory_requests(token_ids: torch.Tensor, query_start: torch.Tensor, history: torch.Tensor,
                       num_seqs: torch.Tensor, num_tokens: torch.Tensor, multipliers: torch.Tensor,
                       primes: torch.Tensor, offsets: torch.Tensor, ids: torch.Tensor,
                       requests: torch.Tensor, live_rows: torch.Tensor, mailbox: torch.Tensor,
                       sequence: torch.Tensor, plan: int) -> None:
    state = require_prepared(plan_from_handle(plan), "sequence.ple_embedding", ids.device)
    state.hash_state.run_tensors(token_ids, query_start, history, num_seqs, num_tokens,
        multipliers, primes, offsets, ids, requests, token_count=ids.shape[0])
    n = ids.numel()
    _copy_requests[(triton.cdiv(n, 256),)](ids, live_rows, mailbox, n, 256, True)
    _publish[(1,)](mailbox, live_rows, sequence, mailbox.numel() - 1, True)


@_advisory_requests.register_fake
def _advisory_requests_fake(token_ids, query_start, history, num_seqs, num_tokens, multipliers,
                            primes, offsets, ids, requests, live_rows, mailbox, sequence, plan):
    pass


def _ple_lookup_planes(
    mode: str,
    weight: torch.Tensor,
    scales: torch.Tensor | None,
    scale: torch.Tensor | None,
    *,
    heads: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Validate and reinterpret staged PLE lookup planes for `mode`.

    `scale` is the per-tensor global scale tensor for `fp8_e4m3_per_tensor` and
    `nvfp4_group16`. For `exl3_ngram_4bit`, it is the GPU-resident FP16/BF16
    `head_bias` tensor forwarded as `b12x.sequence.ple_embedding`'s
    `weight_scale` argument while the wire `EngramTable.global_scale` remains 0;
    the weight must be a 2-D `uint8` tensor with rows of
    `2 + embedding_width / 2` bytes and the `head_bias` shape must be
    `(heads, embedding_width)` with positive `heads` when `heads` is provided,
    or otherwise have a positive head count and matching width.
    `bf16` requires `scale` to be `None`.
    """
    if mode == "bf16":
        if scales is not None or scale is not None:
            raise ValueError("bf16 PLE lookup does not accept scales or global scale")
        return weight.view(torch.bfloat16), None, None
    if mode == "fp8_e4m3_per_tensor":
        if scales is not None:
            raise ValueError("fp8_e4m3_per_tensor PLE lookup does not accept a scales plane")
        if scale is None:
            raise ValueError("fp8_e4m3_per_tensor PLE lookup requires a global scale tensor")
        return weight.view(torch.float8_e4m3fn), scale, None
    if mode == "exl3_ngram_4bit":
        if scales is not None:
            raise ValueError("exl3_ngram_4bit PLE lookup does not accept a scales plane")
        if weight.ndim != 2 or weight.dtype != torch.uint8:
            raise ValueError(
                f"exl3_ngram_4bit PLE lookup requires a 2-D uint8 weight tensor, got shape "
                f"{tuple(weight.shape)} and dtype {weight.dtype}"
            )
        row_bytes = weight.shape[1]
        if row_bytes < 4 or (row_bytes - 2) % 2 != 0:
            raise ValueError(
                f"exl3_ngram_4bit PLE lookup requires an even row width >= 4 bytes "
                f"(2 + embedding_width / 2 with embedding_width divisible by four), got {row_bytes}"
            )
        embedding_width = 2 * (row_bytes - 2)
        if scale is None:
            raise ValueError("exl3_ngram_4bit PLE lookup requires a head_bias tensor")
        if scale.dtype not in (torch.float16, torch.bfloat16):
            raise ValueError(
                f"exl3_ngram_4bit PLE lookup requires a float16 or bfloat16 head_bias tensor, got {scale.dtype}"
            )
        if scale.ndim != 2:
            raise ValueError(
                f"exl3_ngram_4bit PLE lookup requires a 2-D head_bias tensor, got shape {tuple(scale.shape)}"
            )
        if heads is not None:
            if heads <= 0:
                raise ValueError(
                    f"exl3_ngram_4bit PLE lookup requires heads > 0, got {heads}"
                )
            if tuple(scale.shape) != (heads, embedding_width):
                raise ValueError(
                    f"exl3_ngram_4bit PLE lookup requires head_bias shape "
                    f"({heads}, {embedding_width}), got {tuple(scale.shape)}"
                )
        elif scale.shape[0] <= 0 or scale.shape[1] != embedding_width:
            raise ValueError(
                f"exl3_ngram_4bit PLE lookup requires head_bias shape "
                f"(heads, {embedding_width}) with heads > 0, got {tuple(scale.shape)}"
            )
        return weight.view(torch.int16), scale, None
    if mode == "nvfp4_group16":
        if scales is None:
            raise ValueError("nvfp4_group16 PLE lookup requires a scales plane")
        if scale is None:
            raise ValueError("nvfp4_group16 PLE lookup requires a global scale tensor")
        return weight, scales.view(torch.float8_e4m3fn), scale
    raise ValueError(f"unsupported PLE quant_mode {mode!r}")


@torch.library.custom_op("flare::staged_ple", mutates_args=("out", "timings", "barrier_output"))
def _lookup(source: torch.Tensor, weight: torch.Tensor, scales: torch.Tensor | None,
            scale: torch.Tensor | None, ids: torch.Tensor, count: torch.Tensor, out: torch.Tensor,
            timings: torch.Tensor, frame: torch.Tensor, barrier_input: torch.Tensor,
            barrier_output: torch.Tensor, barrier: int, plan: int, event: int) -> None:
    wait_for_readiness(source, event, timings, frame, 0, barrier_input, barrier_output, barrier)
    state = require_prepared(plan_from_handle(plan), "sequence.ple_embedding", out.device)
    if state.query.quant_mode == "exl3_ngram_4bit" and ids.ndim != 2:
        raise ValueError(
            f"exl3_ngram_4bit PLE lookup requires a 2-D ids tensor, got shape {tuple(ids.shape)}"
        )
    lookup_weight, lookup_scale, lookup_scale_2 = _ple_lookup_planes(
        state.query.quant_mode, weight, scales, scale,
        heads=ids.shape[1] if ids.ndim == 2 else None,
    )
    state.run_lookup(lookup_weight, lookup_scale, lookup_scale_2, ids, count, out,
                     token_count=out.shape[0])


@_lookup.register_fake
def _lookup_fake(source, weight, scales, scale, ids, count, out, timings, frame,
                 barrier_input, barrier_output, barrier, plan, event):
    pass


class PreparedPLELookup:
    def __init__(self, table, metadata, output, caps, *, session, name, barrier=None):
        self.metadata, self.output = metadata, output
        self.geometry, self.scale = table.geometry, table.scale
        self.mailbox, self.sequence = table.mailbox.device_view, table.sequence
        tokens, heads = output.shape[0], table.layout.caps.head_count
        self.ids = table.hashes[:tokens]
        self.requests = torch.empty(tokens, dtype=torch.int32, device=output.device)
        self.weights = table.weights[:tokens * heads]
        self.scales = None if table.scales is None else table.scales[:tokens * heads]
        self.handle = table.ready.cuda_event
        self.wait = PreparedReadinessWait(table.timings, 0, barrier=barrier)
        geometry = table.geometry
        lookup_weight, lookup_scale, lookup_scale_2 = _ple_lookup_planes(
            caps.quant_mode, self.weights, self.scales, table.scale, heads=heads
        )
        self.plan = ple_embedding.plan(caps, geometry=geometry.geometry,
            prime_sizes=geometry.prime_sizes, table_offsets=geometry.table_offsets,
            multipliers=geometry.multipliers,
            invocation=ple_embedding.invocation_from_tensors(weight=lookup_weight,
                weight_scale=lookup_scale, weight_scale_2=lookup_scale_2,
                token_ids=metadata.token_ids, query_start_loc=metadata.query_start_loc,
                committed_history=metadata.committed_history, num_seqs=metadata.num_seqs,
                num_tokens=metadata.num_tokens, prime_sizes=geometry.prime_sizes,
                table_offsets=geometry.table_offsets, multipliers=geometry.multipliers, out=output))
        declare(session, (self.plan.request(name=name, prepare_call=lambda state: PreparedCall(
            run=lambda: state.run_lookup(lookup_weight, lookup_scale, lookup_scale_2,
                self.ids, metadata.num_tokens, output, token_count=tokens),
            owners=(table, self.requests))),))

    def functional(self, *, session):
        self.output_shape = tuple(self.output.shape)
        self.output_dtype = self.output.dtype
        self.metadata = self.output = self.requests = None
        self.wait.functional(session=session)
        return self

    def publish(self, metadata=None):
        m, g = self.metadata if metadata is None else metadata, self.geometry
        requests = self.requests
        if requests is None:
            requests = torch.empty(self.ids.shape[0], dtype=torch.int32, device=self.ids.device)
        _requests(m.token_ids, m.query_start_loc, m.committed_history, m.num_seqs, m.num_tokens,
            g.multipliers, g.prime_sizes, g.table_offsets,
            self.ids, requests, self.mailbox, self.sequence, self.plan.handle)

    def publish_lookahead(self, token_ids, query_start, history, num_seqs, num_tokens, live_rows, mailbox):
        """Hash an upcoming prompt window during graph capture and publish to an advisory mailbox."""
        g = self.geometry
        ids = torch.empty_like(self.ids)
        requests = torch.empty(self.ids.shape[0], dtype=torch.int32, device=self.ids.device)
        _advisory_requests(token_ids, query_start, history, num_seqs, num_tokens,
            g.multipliers, g.prime_sizes, g.table_offsets,
            ids, requests, live_rows, mailbox, self.sequence, self.plan.handle)

    def __call__(self, source, metadata=None):
        metadata = self.metadata if metadata is None else metadata
        output = self.output
        barrier_input, barrier_output = self.wait.operands(source)
        if output is None:
            output = torch.empty(self.output_shape, dtype=self.output_dtype, device=source.device)
        _lookup(source, self.weights, self.scales, self.scale, self.ids,
                metadata.num_tokens, output, self.wait.timings.timestamps, self.wait.timings.frame,
                barrier_input, barrier_output, self.wait.handle, self.plan.handle, self.handle)
        return output
