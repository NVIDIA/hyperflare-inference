# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""AOT forward guards treat indexed selector handle collections as unbacked values."""

import torch

from ignition.preparation import aot


class _SelectorHandleStage:
    def __init__(self, handle):
        self.value = torch.ones(2, dtype=torch.float32)
        self.selector_handles = (handle, handle + 1)

    def __call__(self):
        return self.value * self.selector_handles[0] + self.selector_handles[1]


def test_aot_forward_treats_indexed_selector_handles_as_unbacked():
    first = _SelectorHandleStage(3)
    second = _SelectorHandleStage(11)
    compiled = aot.aot_forward(first, options={"compile_threads": 1})
    guards = compiled._artifacts.guard_manager
    assert guards.check({"forward": first})
    assert guards.check({"forward": second})
    torch.testing.assert_close(compiled(first), torch.full((2,), 7.0))
    torch.testing.assert_close(compiled(second), torch.full((2,), 23.0))
