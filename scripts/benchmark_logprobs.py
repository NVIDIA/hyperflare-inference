# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Measure gated logprob reductions, mixed-graph merges, and 258-vs-42 memory costs.

Run from the repository root:
    python -m scripts.benchmark_logprobs --device cuda:0 --vocabulary 248320 --repeats 3
    python -m scripts.benchmark_logprobs --mode memory
"""

import argparse
import json
import math

import torch
import triton
import triton.language as tl
from triton.testing import do_bench_cudagraph

from ignition.components.completion import (
    COMPLETION_FRAMES, CompletionOutputs, EMITTED_COUNT_FIELD, LOGPROB_FIELDS,
    MAX_LOGPROB_TOKEN_IDS, MAX_TOP_LOGPROBS, VECTOR_TOKENS_FIELD,
)
from ignition.components.logprobs import (
    _MERGE_COPY_BLOCK, PreparedLogprobs, _merge,
)

LEGACY_LOGPROB_FIELDS = 2 * (1 + MAX_TOP_LOGPROBS)


@triton.jit
def _legacy_merge_ungated(Output, Prompt, Decode, Counts, PromptSlot, Frame,
                          SLOTS: tl.constexpr, FIELDS: tl.constexpr, TOKENS: tl.constexpr,
                          TOP: tl.constexpr, BLOCK: tl.constexpr):
    slot, col = tl.program_id(0), tl.program_id(1)
    field = tl.arange(0, BLOCK)
    width = tl.maximum(TOP, tl.load(Counts + slot))
    mask = field < 2 * (1 + width)
    offset = ((tl.load(Frame) * SLOTS + slot) * TOKENS + col) * FIELDS + field
    if slot == tl.load(PromptSlot):
        value = tl.load(Prompt + offset, mask, other=0)
    else:
        value = tl.load(Decode + offset, mask, other=0)
    tl.store(Output + offset, value, mask)


def memory_cost_report(slots, tokens, private_roles=2):
    """Exact byte accounting comparing 258-field vs 42-field completion_logprobs layouts."""
    elements_per_output = COMPLETION_FRAMES * slots * tokens
    output_258 = elements_per_output * LOGPROB_FIELDS * 4
    output_42 = elements_per_output * LEGACY_LOGPROB_FIELDS * 4
    total_device_258 = output_258 * (1 + private_roles)
    total_device_42 = output_42 * (1 + private_roles)
    input_ids_device = slots * (MAX_LOGPROB_TOKEN_IDS + 1) * 4
    input_ids_staging = COMPLETION_FRAMES * input_ids_device
    pinned_readback_258 = output_258
    pinned_readback_42 = output_42
    count_h2d = slots * 4
    count_peer_wire = slots * 4 + 24
    return dict(
        mode="memory",
        slots=slots,
        tokens=tokens,
        private_roles=private_roles,
        fields_wide=LOGPROB_FIELDS,
        fields_narrow=LEGACY_LOGPROB_FIELDS,
        persistent_output_bytes_258=output_258,
        persistent_output_bytes_42=output_42,
        device_outputs_total_bytes_258=total_device_258,
        device_outputs_total_bytes_42=total_device_42,
        device_outputs_delta_bytes=total_device_258 - total_device_42,
        device_id_inputs_bytes=input_ids_device,
        host_pinned_readback_bytes_258=pinned_readback_258,
        host_pinned_readback_bytes_42=pinned_readback_42,
        host_pinned_delta_bytes=(pinned_readback_258 - pinned_readback_42) + input_ids_staging,
        count_h2d_bytes=count_h2d,
        count_peer_wire_bytes=count_peer_wire,
    )


def request_counts(rows):
    return tuple(dict.fromkeys((0, 1, rows)))


def verify_reduction(outputs, logits, run):
    """Require independently normalized chosen/top pairs and identical sparse payloads."""
    rows, width, vocab = logits.shape
    outputs.requested.fill_(1)
    outputs.logprobs.fill_(-99)
    records = outputs.records.clone()
    run()
    dense = outputs.logprobs[0].clone()
    k = min(vocab, MAX_TOP_LOGPROBS)
    for row in range(rows):
        scores = logits[row].float().log_softmax(-1)
        top = scores.argsort(dim=-1, descending=True, stable=True)[:, :k]
        chosen = records[0, row, VECTOR_TOKENS_FIELD:VECTOR_TOKENS_FIELD + width, None]
        ids = torch.cat((chosen, top), dim=-1)
        pairs = dense[row, :, :2 * (1 + k)]
        torch.testing.assert_close(pairs[:, ::2], ids.int(), rtol=0, atol=0)
        torch.testing.assert_close(pairs[:, 1::2].contiguous().view(torch.float32),
                                   scores.gather(-1, ids), rtol=0, atol=1e-5)
    for count in request_counts(rows):
        outputs.requested.zero_()
        outputs.requested[:count] = 1
        outputs.logprobs.fill_(-99)
        run()
        torch.testing.assert_close(outputs.logprobs[0, :count], dense[:count], rtol=0, atol=0)
        if (outputs.logprobs[0, count:] != -99).any() or (outputs.logprobs[1] != -99).any():
            raise AssertionError("unrequested slot or inactive frame was written")
        torch.testing.assert_close(outputs.records, records, rtol=0, atol=0)


def benchmark_reduction(rows, width, vocab, repeats, device):
    outputs = CompletionOutputs.allocate((2, rows, VECTOR_TOKENS_FIELD + width), device=device)
    outputs.records[0, :, 0] = 1
    chosen = torch.arange(rows * width, device=device).reshape(rows, width) % vocab
    outputs.records[0, :, EMITTED_COUNT_FIELD] = width
    outputs.records[0, :, VECTOR_TOKENS_FIELD:] = chosen
    generator = torch.Generator(device=device).manual_seed(0)
    logits = torch.randn((rows, width, vocab), dtype=torch.bfloat16, device=device, generator=generator)
    slots = torch.arange(rows, dtype=torch.int32, device=device)
    epochs = torch.ones(rows, dtype=torch.int64, device=device)
    live = torch.tensor([rows], dtype=torch.int32, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    reduction = PreparedLogprobs(logits, outputs, slots, epochs, live, frame)
    reduction.prepare()
    verify_reduction(outputs, logits, reduction)

    for trial in range(repeats):
        counts = request_counts(rows)
        for count in (reversed(counts) if trial % 2 else counts):
            outputs.requested.zero_()
            outputs.requested[:count] = 1
            elapsed = do_bench_cudagraph(reduction, rep=30)
            print(json.dumps(dict(
                mode="reduction", rows=rows, width=width, vocabulary=vocab, requested_slots=count,
                device=str(device), gpu=torch.cuda.get_device_name(device), dtype=str(logits.dtype),
                trial=trial, microseconds=elapsed * 1000, scratch_bytes=sum(math.prod(shape) * torch.empty((), dtype=dtype).element_size() for shape, dtype in reduction.layout.values()),
            )), flush=True)


def benchmark_merge(slots, tokens, repeats, device):
    outputs = CompletionOutputs.allocate((2, slots, VECTOR_TOKENS_FIELD + tokens), device=device)
    prompt, decode = outputs.private(), outputs.private()
    values = torch.arange(prompt.logprobs.numel(), dtype=torch.int32, device=device).reshape_as(prompt.logprobs)
    prompt.logprobs.copy_(values)
    decode.logprobs.copy_(-1 - values)
    prompt_slot = torch.tensor(0, dtype=torch.int32, device=device)
    frame = torch.zeros(1, dtype=torch.int32, device=device)
    marker = torch.zeros(1, dtype=torch.int32, device=device)

    def base():
        marker.add_(1)

    def legacy_ungated():
        base()
        _legacy_merge_ungated[(slots, tokens)](
            outputs.logprobs, prompt.logprobs, decode.logprobs, outputs.token_id_counts,
            prompt_slot, frame, slots, LOGPROB_FIELDS, tokens, MAX_TOP_LOGPROBS, _MERGE_COPY_BLOCK,
        )

    def gated():
        base()
        _merge[(slots, tokens)](
            outputs.logprobs, prompt.logprobs, decode.logprobs, outputs.requested,
            outputs.token_id_counts, prompt_slot, frame, slots, LOGPROB_FIELDS,
            tokens, MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS, _MERGE_COPY_BLOCK,
        )

    def width42_triton():
        base()
        _legacy_merge_ungated[(slots, tokens)](
            narrow_out, narrow_prompt, narrow_decode, outputs.token_id_counts,
            prompt_slot, frame, slots, LEGACY_LOGPROB_FIELDS, tokens, MAX_TOP_LOGPROBS, _MERGE_COPY_BLOCK,
        )

    narrow_out = torch.zeros((2, slots, tokens, LEGACY_LOGPROB_FIELDS), dtype=torch.int32, device=device)
    narrow_prompt = prompt.logprobs[..., :LEGACY_LOGPROB_FIELDS].contiguous()
    narrow_decode = decode.logprobs[..., :LEGACY_LOGPROB_FIELDS].contiguous()

    scenarios = (
        ("off", 0, 0),
        ("on_natural_1slot", 1, 0),
        ("on_natural_all", slots, 0),
        ("on_explicit128_1slot", 1, MAX_LOGPROB_TOKEN_IDS),
    )
    for _, count, explicit in scenarios:
        outputs.requested.zero_()
        outputs.requested[:count] = 1
        outputs.token_id_counts.zero_()
        outputs.token_id_counts[:count] = explicit
        outputs.logprobs.fill_(-999999)
        legacy_ungated()
        expected = outputs.logprobs.clone()
        if not explicit:
            narrow_out.fill_(-999999)
            width42_triton()
            torch.testing.assert_close(narrow_out, expected[..., :LEGACY_LOGPROB_FIELDS])
        expected[0, count:].fill_(-999999)
        outputs.logprobs.fill_(-999999)
        gated()
        torch.testing.assert_close(outputs.logprobs, expected, rtol=0, atol=0)
    for trial in range(repeats):
        order = ("base", "legacy_258", "width42_triton", "gated_258")
        if trial % 2 == 1:
            order = tuple(reversed(order))
        for name, active_slots, explicit_count in (reversed(scenarios) if trial % 2 else scenarios):
            outputs.requested.zero_()
            outputs.token_id_counts.zero_()
            if active_slots > 0:
                outputs.requested[:active_slots] = 1
                if explicit_count > 0:
                    outputs.token_id_counts[:active_slots] = explicit_count
            for variant in order:
                if variant == "width42_triton" and explicit_count > 0:
                    continue
                fn = {
                    "base": base,
                    "legacy_258": legacy_ungated,
                    "width42_triton": width42_triton,
                    "gated_258": gated,
                }[variant]
                elapsed = do_bench_cudagraph(fn, rep=50)
                print(json.dumps(dict(
                    mode="merge", slots=slots, tokens=tokens, scenario=name, variant=variant,
                    requested_slots=active_slots, explicit_ids_per_request=explicit_count,
                    device=str(device), gpu=torch.cuda.get_device_name(device),
                    trial=trial, microseconds=elapsed * 1000,
                )), flush=True)


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return number


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=torch.device, default=None, help="CUDA device, e.g. cuda:0")
    parser.add_argument("--vocabulary", type=positive_int, default=248320)
    parser.add_argument("--repeats", type=positive_int, default=3)
    parser.add_argument("--mode", choices=("reduction", "merge", "memory", "all"), default="all")
    args = parser.parse_args()
    if args.mode in ("memory", "all"):
        for slots in (4, 16, 32, 64):
            for tokens in (1, 8, 16):
                print(json.dumps(memory_cost_report(slots, tokens)), flush=True)
    if args.mode == "memory":
        raise SystemExit(0)
    if args.device is None or args.device.type != "cuda" or args.device.index is None:
        parser.error("--device must select a CUDA index, e.g. cuda:0")
    torch.cuda.set_device(args.device)
    if args.mode in ("merge", "all"):
        for slots in (4, 16, 32, 64):
            for tokens in (1, 8, 16):
                benchmark_merge(slots, tokens, args.repeats, args.device)
    if args.mode in ("reduction", "all"):
        for width in (1, 6):
            for rows in (1, 8, 16):
                benchmark_reduction(rows, width, args.vocabulary, args.repeats, args.device)
