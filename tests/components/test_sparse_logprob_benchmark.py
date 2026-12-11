# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Execute the benchmark's numerical gate with CPU tensors and Triton's interpreter."""
import os

import pytest
import torch

from ignition.components.completion import (
    CompletionOutputs,
    EMITTED_COUNT_FIELD,
    LOGPROB_FIELDS,
    MAX_LOGPROB_TOKEN_IDS,
    MAX_TOP_LOGPROBS,
    VECTOR_TOKENS_FIELD,
)
from ignition.components.logprobs import PreparedLogprobs, _MERGE_COPY_BLOCK, _merge
from scripts.benchmark_logprobs import benchmark_merge, verify_reduction


@pytest.fixture
def unsigned_interpreter_constants(monkeypatch):
    # Triton 3.8 constructs unsigned all-ones with -1, which NumPy 2 rejects.
    import triton
    import numpy as np
    from triton.runtime import interpreter

    if not triton.__version__.startswith('3.8.') or int(np.__version__.split('.')[0]) < 2:
        return
    original = interpreter.InterpreterBuilder.get_all_ones_value

    def get_all_ones_value(self, type):
        np_type = interpreter._get_np_dtype(type)
        if np.issubdtype(np_type, np.unsignedinteger):
            return interpreter.TensorHandle(np.full(1, np.iinfo(np_type).max, dtype=np_type), type.scalar)
        return original(self, type)

    monkeypatch.setattr(interpreter.InterpreterBuilder, 'get_all_ones_value', get_all_ones_value)


@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') != '1', reason='requires the Triton interpreter')
def test_sparse_reduction_matches_dense_and_fp32(unsigned_interpreter_constants):
    rows, width, vocab = 4, 2, 65
    outputs = CompletionOutputs.allocate((2, rows, VECTOR_TOKENS_FIELD + width), device='cpu')
    outputs.records[0, :, 0] = 1
    outputs.records[0, :, EMITTED_COUNT_FIELD] = width
    outputs.records[0, :, VECTOR_TOKENS_FIELD:] = torch.arange(rows * width).reshape(rows, width)
    logits = torch.randn((rows, width, vocab), generator=torch.Generator().manual_seed(845))
    reduction = PreparedLogprobs(logits, outputs, torch.arange(rows, dtype=torch.int32),
        torch.ones(rows, dtype=torch.int64), torch.tensor([rows], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32))

    def run():
        for kernel, args, grid, warps in reduction._preparation:
            kernel[grid](*args, num_warps=warps)

    verify_reduction(outputs, logits, run)


@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') != '1', reason='requires the Triton interpreter')
def test_sparse_merge_matches_ungated_on_requested_slots():
    # Zero repetitions runs every reference gate without entering CUDA timing.
    benchmark_merge(4, 3, 0, torch.device('cpu'))


@pytest.mark.skipif(os.environ.get('TRITON_INTERPRET') != '1', reason='requires the Triton interpreter')
def test_sparse_merge_clamps_overflow_negative_and_skips_unrequested_prompt():
    slots, tokens = 4, 2
    output = torch.full((2, slots, tokens, LOGPROB_FIELDS), -8, dtype=torch.int32)
    prompt = torch.full((2, slots, tokens, LOGPROB_FIELDS), 12, dtype=torch.int32)
    decode = torch.full((2, slots, tokens, LOGPROB_FIELDS), 22, dtype=torch.int32)
    # Slot 0: decode with overflowing count=999 -> clamped to LOGPROB_FIELDS (258),
    #         must not corrupt adjacent slot 1.
    # Slot 1: prompt slot with requested=0 and count=128 -> skipped completely.
    # Slot 2: decode with negative count=-1 -> clamped to 0 (natural top-20 = 42 fields).
    # Slot 3: decode with count=35 -> copies 72 fields, leaves [72:] untouched.
    requested = torch.tensor([1, 0, 1, 1], dtype=torch.int32)
    counts = torch.tensor([999, 128, -1, 35], dtype=torch.int32)
    prompt_slot = torch.tensor(1, dtype=torch.int32)
    frame = torch.tensor([1], dtype=torch.int32)

    _merge[(slots, tokens)](
        output, prompt, decode, requested, counts, prompt_slot, frame,
        slots, LOGPROB_FIELDS, tokens, MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS,
        _MERGE_COPY_BLOCK,
    )

    assert torch.all(output[0] == -8)
    assert torch.all(output[1, 0, :, :LOGPROB_FIELDS] == 22)
    assert torch.all(output[1, 1] == -8)
    assert torch.all(output[1, 2, :, :42] == 22)
    assert torch.all(output[1, 2, :, 42:] == -8)
    assert torch.all(output[1, 3, :, :72] == 22)
    assert torch.all(output[1, 3, :, 72:] == -8)

    # Also verify a requested prompt slot routes from Prompt (not Decode) and clamps count=999.
    output.fill_(-8)
    requested.copy_(torch.tensor([0, 1, 0, 0], dtype=torch.int32))
    counts.copy_(torch.tensor([0, 999, 0, 0], dtype=torch.int32))
    _merge[(slots, tokens)](
        output, prompt, decode, requested, counts, prompt_slot, frame,
        slots, LOGPROB_FIELDS, tokens, MAX_TOP_LOGPROBS, MAX_LOGPROB_TOKEN_IDS,
        _MERGE_COPY_BLOCK,
    )
    assert torch.all(output[0] == -8)
    assert torch.all(output[1, 0] == -8)
    assert torch.all(output[1, 1, :, :LOGPROB_FIELDS] == 12)
    assert torch.all(output[1, 2] == -8)
    assert torch.all(output[1, 3] == -8)
