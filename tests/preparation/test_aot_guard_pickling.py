# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""AOT guard serialization rebuilds namedtuple classes that their module does not bind."""

import io
import json
import pickle
from collections import namedtuple

import pytest
import torch
import triton.compiler.compiler
from triton.compiler.compiler import CompiledKernel

from ignition.preparation import aot
from ignition.preparation.aot import _GuardPickler, aot_forward

ModuleTuple = namedtuple("ModuleTuple", ("phase", "rank"))


class KernelSource:
    """Stand-in for a Triton source; CompiledKernel stores it without reading it."""


def _compiled_kernel(directory):
    """A Triton kernel with synthetic metadata, so the test needs no device.

    CompiledKernel builds its metadata class inside __init__, which is the class
    pickle cannot resolve.
    """
    directory.mkdir(parents=True, exist_ok=True)
    metadata = {"name": "mono", "num_warps": 4, "num_ctas": 1, "shared": 0,
                "target": {"backend": "cuda", "arch": 120, "warp_size": 32}}
    (directory / "mono.json").write_text(json.dumps(metadata))
    (directory / "mono.cubin").write_bytes(b"\x7fELF")
    group = {"mono.json": directory / "mono.json", "mono.cubin": directory / "mono.cubin"}
    return CompiledKernel(KernelSource(), group, "mono")


def _guard_roundtrip(value):
    buffer = io.BytesIO()
    _GuardPickler({}, {}, {}, buffer).dump(value)
    return pickle.loads(buffer.getvalue())


class KernelForward:
    """A prepared forward that reads the launch metadata of the kernel it holds."""

    def __init__(self, metadata):
        self.value = torch.ones(2)
        self.metadata = metadata

    def __call__(self):
        return self.value * self.metadata.num_warps


def _restored_guard_manager(forward, directory):
    from torch._dynamo import package

    artifact = aot_forward(forward, options={"compile_threads": 1})
    path = directory / "forward.bin"
    artifact.save_compiled_function(str(path))
    with path.open("rb") as file:
        state = package.load_guards_state(pickle.load(file)["guards_state"])
    return package.load_guard_manager(state, aot._execute.__code__, aot._execute.__globals__)


def test_triton_kernel_metadata_class_is_absent_from_its_module(tmp_path):
    metadata = _compiled_kernel(tmp_path / "kernel").metadata
    metadata_class = type(metadata)
    assert metadata_class.__module__ == "triton.compiler.compiler"
    assert metadata_class.__qualname__ == "KernelMetadata"
    assert not hasattr(triton.compiler.compiler, "KernelMetadata")
    with pytest.raises(pickle.PicklingError, match="KernelMetadata"):
        pickle.dumps(metadata)


def test_guard_serialization_rebuilds_unbound_kernel_metadata(tmp_path):
    metadata = _compiled_kernel(tmp_path / "kernel").metadata
    restored = _guard_roundtrip(metadata)
    assert type(restored).__name__ == "KernelMetadata"
    assert type(restored)._fields == type(metadata)._fields
    assert restored == metadata


def test_guard_serialization_preserves_module_level_namedtuple_classes():
    restored = _guard_roundtrip(ModuleTuple("prefill", 0))
    assert type(restored) is ModuleTuple
    assert restored == ModuleTuple("prefill", 0)


def test_aot_forward_serializes_guards_of_a_forward_reading_kernel_metadata(tmp_path):
    # Writing the forward cache raised PicklingError for this forward before the pickler
    # rebuilt the metadata class. The rebuilt class carries the name and field order, not
    # the identity of the class Triton created, so the restored type guard on the metadata
    # value rejects a forward that reads kernel metadata and the forward recompiles, which
    # is what torch's rebuilding of local-scope namedtuples leads to as well.
    forward = KernelForward(_compiled_kernel(tmp_path / "kernel").metadata)
    manager = _restored_guard_manager(forward, tmp_path)
    assert not manager.check_verbose({"forward": KernelForward(forward.metadata)}).result
