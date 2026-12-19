# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Execute the benchmark's numerical gate with CPU tensors and Triton's interpreter."""
import os

import pytest
import torch

from ignition.components.completion import CompletionOutputs, EMITTED_COUNT_FIELD, VECTOR_TOKENS_FIELD
from ignition.components.logprobs import PreparedLogprobs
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
