# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for core Ignition adapter contract, VMM windowing, and CLI extension primitives."""

from __future__ import annotations

import pytest
import torch

from ignition.cli import parse_args
from ignition.preparation import contract as contract_mod
from ignition.preparation.core_storage import (
    AliasedFixedVaGuard,
    CoreStorage,
    choose_disjoint_device_window,
)
from ignition.preparation.execution import GraphSignature, PreparedExecution


def test_choose_disjoint_device_window_avoids_occupied_and_host():
    occupied_allocs = [{"name": "device-0", "address": 0x800_0000_0000, "nbytes": 40 << 30}]
    occupied_res = [{"address": 0x800_0000_0000, "nbytes": 1 << 40}]
    base, extent = choose_disjoint_device_window(occupied_allocs, occupied_res)
    assert base == 0xA00_0000_0000
    assert extent == CoreStorage.RESERVATION_BYTES

    base2, _ = choose_disjoint_device_window(
        occupied_allocs,
        occupied_res + [{"address": 0xA00_0000_0000, "nbytes": 1 << 40}],
    )
    assert base2 == 0x900_0000_0000

    # Multi-rank world=4 skips 10 TiB because [10 TiB, 14 TiB) collides with HOST_BASE (12 TiB),
    # and skips 12..16 TiB host reservations for 4 ranks.
    base_tp4, extent_tp4 = choose_disjoint_device_window(occupied_allocs, occupied_res, world=4)
    assert extent_tp4 == CoreStorage.RESERVATION_BYTES
    assert base_tp4 >= CoreStorage.HOST_BASE + 4 * CoreStorage.HOST_RESERVATION_BYTES

    # Integrated SM87 (Jetson Orin) selects a disjoint window inside [48 GiB, 96 GiB).
    orin_base, orin_extent = choose_disjoint_device_window(
        [{"name": "device-0", "address": 0x0C00000000, "nbytes": 8 << 30}],
        [{"address": 0x0C00000000, "nbytes": 16 << 30}],
        world=1,
        sm=(8, 7),
        integrated=True,
    )
    assert orin_extent == (1 << 30)
    assert 0x0C00000000 + (16 << 30) <= orin_base
    assert orin_base + orin_extent <= 0x1800000000


def test_patch_graph_contract_and_signature_validation():
    from ignition.preparation import runtime_core_pb2 as pb

    inputs = contract_mod.patch_inputs()
    assert set(inputs) == {"adapter_scale"}
    assert inputs["adapter_scale"]["source"] == pb.ADAPTER_SCALE
    assert inputs["adapter_scale"]["indexing"] == pb.SCALAR

    signatures = {
        "patch_begin_0": GraphSignature(kind="patch_begin", batch_capacity=1, token_capacity=1, inputs=()),
        "patch_accumulate_0": GraphSignature(
            kind="patch_accumulate", batch_capacity=1, token_capacity=1, inputs=("adapter_scale",)
        ),
        "patch_commit_0": GraphSignature(kind="patch_commit", batch_capacity=1, token_capacity=1, inputs=()),
    }
    contracts = contract_mod.graph_contracts(
        signatures,
        {
            "patch_begin": {},
            "patch_accumulate": contract_mod.patch_inputs(),
            "patch_commit": {},
        },
        continuation=None,
        patch_targets={
            "patch_begin_0": "layer.0.weight",
            "patch_accumulate_0": "layer.0.weight",
            "patch_commit_0": "layer.0.weight",
        },
    )
    assert {c["graph"]: c["patch_target"] for c in contracts} == {
        "patch_begin_0": "layer.0.weight",
        "patch_accumulate_0": "layer.0.weight",
        "patch_commit_0": "layer.0.weight",
    }

    with pytest.raises(ValueError, match="batch_capacity == 1"):
        GraphSignature(kind="patch_accumulate", batch_capacity=2, token_capacity=1, inputs=())

    from ignition.preparation import adapter_server_config

    mc = contract_mod.model_contract(
        vocabulary=0,
        input_vocabulary=0,
        page_tokens=0,
        graphs=contracts,
        frontend=None,
    )
    span = {
        "allocation": "device-0",
        "fixed_va": 0x800_0000_0000,
        "byte_offset": 0,
        "byte_length": 4096,
        "base_payload_sha256": "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=",
    }
    cfg = adapter_server_config(
        adapter_name="llm-lora-r16",
        base_model_identity="org/base-llm",
        source_base_core_id="ab" * 32,
        model_contract=mc,
        adapter_base_spans=[span],
        default_scale=0.5,
        staging_buffer="adapter_staging",
    )
    assert cfg["model_id"] == "llm-lora-r16"
    assert cfg["adapter"]["base_model_identity"] == "org/base-llm"
    assert cfg["adapter"]["default_scale"] == 0.5
    assert cfg["adapter"]["staging_buffer"] == "adapter_staging"
    assert len(cfg["adapter_base_spans"]) == 1
    with pytest.raises(ValueError, match="finite nonzero"):
        adapter_server_config(
            adapter_name="bad",
            base_model_identity="org/base-llm",
            source_base_core_id=b"\x01" * 32,
            model_contract=mc,
            adapter_base_spans=[span],
            default_scale=0.0,
        )
    with pytest.raises(ValueError, match="32 bytes"):
        adapter_server_config(
            adapter_name="bad",
            base_model_identity="org/base-llm",
            source_base_core_id=b"\x01" * 16,
            model_contract=mc,
            adapter_base_spans=[span],
        )

    with pytest.raises(ValueError, match="cannot be mixed"):
        PreparedExecution(
            device=0,
            graphs={"p": object(), "d": object()},
            buffers={"adapter_scale": torch.ones((1,), dtype=torch.float32)},
            signatures={
                "p": GraphSignature(kind="patch_accumulate", batch_capacity=1, token_capacity=1, inputs=("adapter_scale",)),
                "d": GraphSignature(kind="decode", batch_capacity=1, token_capacity=1, inputs=()),
            },
            max_active=1,
        )

    adapter_exec = PreparedExecution(
        device=0,
        graphs={"p": object()},
        buffers={"adapter_scale": torch.ones((1,), dtype=torch.float32)},
        signatures={
            "p": GraphSignature(kind="patch_accumulate", batch_capacity=1, token_capacity=1, inputs=("adapter_scale",)),
        },
        max_active=1,
        export_excluded_external_ranges=((0x800_0000_0000, 0x800_4000_0000),),
    )
    assert adapter_exec.export_excluded_external_ranges == ((0x800_0000_0000, 0x800_4000_0000),)


def test_cli_extra_commands_registration():
    def _register(add_command):
        sub = add_command("custom-cmd", lambda args: 0, "custom extension command")
        sub.add_argument("--flag", required=True)

    args = parse_args(["custom-cmd", "--flag", "ok"], extra_commands=(_register,))
    assert args.command == "custom-cmd"
    assert args.flag == "ok"


def test_aliased_fixed_va_guard_unmaps_partial_granules_on_mid_loop_failure(monkeypatch):
    import ignition.preparation.core_storage as cs

    granule = 2 << 20
    calls = []

    class _FakeCuda:
        def __init__(self):
            self.map_count = 0

        def call(self, name, *args):
            if name == "cuDevicePrimaryCtxRetain":
                args[0]._obj.value = 0x1234
                calls.append((name, args[1].value))
            elif name in ("cuCtxPushCurrent_v2", "cuCtxPopCurrent_v2", "cuDevicePrimaryCtxRelease_v2"):
                calls.append((name,))
            elif name == "cuMemGetAllocationGranularity":
                args[0]._obj.value = granule
                calls.append((name,))
            elif name == "cuMemCreate":
                args[0]._obj.value = 0xCAFE
                calls.append((name,))
            elif name == "cuMemAddressReserve":
                args[0]._obj.value = args[3].value
                calls.append((name, args[3].value, args[1].value))
            elif name == "cuMemMap":
                self.map_count += 1
                calls.append((name, args[0].value, args[1].value))
                if self.map_count == 2:
                    raise RuntimeError("simulated mid-loop cuMemMap failure")
            elif name in ("cuMemUnmap", "cuMemAddressFree"):
                calls.append((name, args[0].value, args[1].value))
            else:
                calls.append((name,))

    monkeypatch.setattr(cs, "_Cuda", _FakeCuda)
    base_va = 0x800_0000_0000
    with pytest.raises(RuntimeError, match="simulated mid-loop cuMemMap failure"):
        AliasedFixedVaGuard(3, [(base_va, base_va + 2 * granule)])

    assert ("cuDevicePrimaryCtxRetain", 3) in calls
    unmaps = [c for c in calls if c[0] == "cuMemUnmap"]
    frees = [c for c in calls if c[0] == "cuMemAddressFree"]
    assert unmaps == [("cuMemUnmap", base_va, granule)]
    assert len(frees) == 1
    assert calls.index(("cuCtxSynchronize",)) < calls.index(unmaps[0])
    assert calls.index(unmaps[0]) < calls.index(frees[0])
    assert ("cuDevicePrimaryCtxRelease_v2",) in calls


def test_aliased_fixed_va_guard_leaks_handles_when_context_sync_fails(monkeypatch):
    import ignition.preparation.core_storage as cs

    granule = 2 << 20
    calls = []

    class _FailSyncCuda:
        def call(self, name, *args):
            calls.append(name)
            if name == "cuDevicePrimaryCtxRetain":
                args[0]._obj.value = 0x5678
            elif name == "cuMemGetAllocationGranularity":
                args[0]._obj.value = granule
            elif name == "cuMemCreate":
                args[0]._obj.value = 0xBEEF
            elif name == "cuMemAddressReserve":
                args[0]._obj.value = args[3].value
            elif name == "cuCtxSynchronize":
                raise RuntimeError("simulated sync failure")

    monkeypatch.setattr(cs, "_Cuda", _FailSyncCuda)
    guard = AliasedFixedVaGuard(1, [(0x800_0000_0000, 0x800_0000_1000)])
    guard.close()
    assert "cuCtxSynchronize" in calls
    assert "cuMemUnmap" not in calls
    assert "cuMemRelease" not in calls
    assert "cuMemAddressFree" not in calls
    assert "cuDevicePrimaryCtxRelease_v2" in calls


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device required")
def test_aliased_fixed_va_guard_and_isolated_zero_buffer():
    torch.cuda.set_device(0)
    torch.cuda.init()

    base_va = 0x800_0000_0000
    with AliasedFixedVaGuard(0, [(base_va + 4096, base_va + 8192)]) as guard:
        assert guard.merged_ranges == ((base_va, base_va + (2 << 20)),)
        assert guard.reservation_ranges == ((base_va, base_va + (1 << 30)),)

    window = choose_disjoint_device_window(
        [{"address": base_va, "nbytes": 1 << 30}],
        [{"address": base_va, "nbytes": 1 << 40}],
    )
    storage = CoreStorage(device=0, device_window=window)
    try:
        with storage:
            buf, (seg_addr, seg_size), pool = storage.isolated_zero_buffer((1024,), torch.float32)
            assert buf.data_ptr() == seg_addr
            assert seg_addr >= window[0]
            assert seg_size >= 4096
            assert float(buf.abs().max().item()) == 0.0
            del buf, pool
    finally:
        storage.close()
