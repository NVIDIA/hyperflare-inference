# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared pytest fixtures for Ignition tests."""

import pytest

from ignition.cli.environment import ALLOC_CONF_VARS


@pytest.fixture(autouse=True)
def _clear_pytorch_alloc_conf_env(monkeypatch):
    """Isolate tests from ambient host PyTorch allocator settings."""
    for name in ALLOC_CONF_VARS:
        monkeypatch.delenv(name, raising=False)
