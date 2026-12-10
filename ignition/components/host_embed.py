# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU DDR5 host-embedding staging behind a captured external readiness event and H2D Copy Engine DMA."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import os
from types import SimpleNamespace
from typing import Any

import torch
import triton
import triton.language as tl

HOST_EMBED_TABLE_BUFFER = "host_embed_table"
HOST_EMBED_STAGE_BUFFER = "host_embed_stage"
HOST_EMBED_CONSUMED_BUFFER = "host_embed_consumed"
HOST_EMBED_READY_EVENT = "host_embed_ready"

_SUPPORTED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


@triton.jit
def _signal_host_embed_consumed(consumed, sequence):
    """Release-store the current submission sequence into pinned mapped-host memory.

    System-scope release ordering guarantees the preceding stream-ordered H2D copy
    from ``host_embed_stage`` has finished reading every staged row before the host
    gather thread reuses ``host_embed_stage`` for the next pipelined chunk.
    """
    value = tl.load(sequence)
    tl.atomic_xchg(consumed, value, sem="release", scope="sys")


@torch.library.custom_op("flare::staged_host_embed_copy", mutates_args=("dst", "consumed"))
def staged_host_embed_copy(
    stage: torch.Tensor,
    dst: torch.Tensor,
    consumed: torch.Tensor,
    sequence: torch.Tensor,
    event: int,
) -> None:
    """Wait on ``host_embed_ready``, H2D-copy ``stage -> dst`` on the Copy Engine, and release ``stage``."""
    if stage.ndim != 2 or dst.ndim != 2 or stage.shape != dst.shape:
        raise ValueError(f"staged_host_embed_copy requires matching 2D stage/dst shapes, got {stage.shape} vs {dst.shape}")
    if stage.dtype != dst.dtype or stage.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"staged_host_embed_copy requires matching BF16/FP16/FP32 dtypes, got {stage.dtype} vs {dst.dtype}")
    if not stage.is_contiguous() or not dst.is_contiguous():
        raise ValueError("staged_host_embed_copy requires contiguous stage and dst tensors")
    if consumed.shape != (1,) or consumed.dtype != torch.int64:
        raise ValueError("host_embed_consumed must be a contiguous int64[1] tensor")
    if sequence.shape != (1,) or sequence.dtype != torch.int64:
        raise ValueError("submission_sequence must be a contiguous int64[1] tensor")

    if dst.device.type != "cuda":
        dst.copy_(stage)
        consumed.copy_(sequence)
        return

    from cuda.bindings import driver

    stream = torch.cuda.current_stream(dst.device)
    flags = int(torch.cuda.is_current_stream_capturing())
    status, = driver.cuStreamWaitEvent(
        driver.CUstream(stream.cuda_stream),
        driver.CUevent(event),
        flags,
    )
    if int(status):
        raise RuntimeError(f"host embedding readiness wait failed: {status}")

    nbytes = dst.numel() * dst.element_size()
    if nbytes:
        if os.name == "nt":
            status, = driver.cuMemcpyAsync(
                driver.CUdeviceptr(dst.data_ptr()),
                driver.CUdeviceptr(stage.data_ptr()),
                nbytes,
                driver.CUstream(stream.cuda_stream),
            )
        else:
            status, = driver.cuMemcpyHtoDAsync(
                driver.CUdeviceptr(dst.data_ptr()),
                int(stage.data_ptr()),
                nbytes,
                driver.CUstream(stream.cuda_stream),
            )
        if int(status):
            raise RuntimeError(f"host embedding H2D copy failed: {status}")

    _signal_host_embed_consumed[(1,)](consumed, sequence, num_warps=1)


@staged_host_embed_copy.register_fake
def _staged_host_embed_copy_fake(stage, dst, consumed, sequence, event):
    pass


@torch.library.custom_op("flare::staged_host_embed_copy_slice", mutates_args=("dst",))
def staged_host_embed_copy_slice(
    stage_slice: torch.Tensor,
    dst: torch.Tensor,
    event: int,
    wait_ready: bool,
) -> None:
    """Optionally wait on ``host_embed_ready`` and H2D-copy ``stage_slice -> dst`` without releasing ``stage``."""
    if stage_slice.ndim != 2 or dst.ndim != 2 or stage_slice.shape != dst.shape:
        raise ValueError(
            f"staged_host_embed_copy_slice requires matching 2D stage_slice/dst shapes, "
            f"got {stage_slice.shape} vs {dst.shape}"
        )
    if stage_slice.dtype != dst.dtype or stage_slice.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"staged_host_embed_copy_slice requires matching BF16/FP16/FP32 dtypes, "
            f"got {stage_slice.dtype} vs {dst.dtype}"
        )
    if not stage_slice.is_contiguous() or not dst.is_contiguous():
        raise ValueError("staged_host_embed_copy_slice requires contiguous stage_slice and dst tensors")

    if dst.device.type != "cuda":
        dst.copy_(stage_slice)
        return

    from cuda.bindings import driver

    stream = torch.cuda.current_stream(dst.device)
    if wait_ready:
        flags = int(torch.cuda.is_current_stream_capturing())
        status, = driver.cuStreamWaitEvent(
            driver.CUstream(stream.cuda_stream),
            driver.CUevent(event),
            flags,
        )
        if int(status):
            raise RuntimeError(f"host embedding readiness wait failed: {status}")

    nbytes = dst.numel() * dst.element_size()
    if nbytes:
        if os.name == "nt":
            status, = driver.cuMemcpyAsync(
                driver.CUdeviceptr(dst.data_ptr()),
                driver.CUdeviceptr(stage_slice.data_ptr()),
                nbytes,
                driver.CUstream(stream.cuda_stream),
            )
        else:
            status, = driver.cuMemcpyHtoDAsync(
                driver.CUdeviceptr(dst.data_ptr()),
                int(stage_slice.data_ptr()),
                nbytes,
                driver.CUstream(stream.cuda_stream),
            )
        if int(status):
            raise RuntimeError(f"host embedding H2D slice copy failed: {status}")


@staged_host_embed_copy_slice.register_fake
def _staged_host_embed_copy_slice_fake(stage_slice, dst, event, wait_ready):
    pass


@torch.library.custom_op("flare::signal_host_embed_consumed", mutates_args=("consumed",))
def signal_host_embed_consumed(
    consumed: torch.Tensor,
    sequence: torch.Tensor,
) -> None:
    """Release ``host_embed_stage`` by storing ``sequence`` into ``consumed`` with system release ordering."""
    if consumed.shape != (1,) or consumed.dtype != torch.int64:
        raise ValueError("host_embed_consumed must be a contiguous int64[1] tensor")
    if sequence.shape != (1,) or sequence.dtype != torch.int64:
        raise ValueError("submission_sequence must be a contiguous int64[1] tensor")

    if consumed.device.type != "cuda":
        consumed.copy_(sequence)
        return

    _signal_host_embed_consumed[(1,)](consumed, sequence, num_warps=1)


@signal_host_embed_consumed.register_fake
def _signal_host_embed_consumed_fake(consumed, sequence):
    pass


def sharded_half_pair_layout(token_capacity: int, world: int) -> dict[str, Any]:
    """Build a manifest layout entry for TP row-sharded Half-A / Half-B prefill staging."""
    if type(token_capacity) is not int or token_capacity <= 0:
        raise ValueError("token_capacity must be a positive integer")
    if type(world) is not int or world < 2 or token_capacity % (2 * world) != 0:
        raise ValueError(f"sharded_half_pair requires world >= 2 and 2*world dividing token_capacity={token_capacity}")
    return {
        "kind": "sharded_half_pair",
        "token_capacity": token_capacity,
        "shard_rows": token_capacity // (2 * world),
    }


def full_layout(rows: int) -> dict[str, Any]:
    """Build a manifest layout entry for unsharded full-chunk staging."""
    if type(rows) is not int or rows <= 0:
        raise ValueError("rows must be a positive integer")
    return {"kind": "full", "rows": rows}


def gather_sharded_rows_cpu(
    table: torch.Tensor,
    token_ids: torch.Tensor,
    live: int,
    *,
    rank: int,
    world: int,
    token_capacity: int,
) -> torch.Tensor:
    """Reference CPU gather matching ``helios/src/host_embed.rs::plan_gather_ids`` bit-for-bit.

    Produces a ``[2 * shard_rows, hidden]`` tensor where:
    - rows ``0..shard_rows`` hold Half A ``[rank * shard_rows .. (rank + 1) * shard_rows)``
    - rows ``shard_rows..2 * shard_rows`` hold Half B
      ``[token_capacity // 2 + rank * shard_rows .. token_capacity // 2 + (rank + 1) * shard_rows)``
    Active rows (``global_row < min(max(live, 0), token_capacity)``) clamp ``token_ids`` to
    ``[0, table.shape[0] - 1]``; inactive rows are filled with zeros.
    """
    if table.ndim != 2 or table.shape[0] == 0:
        raise ValueError("table must be a nonempty 2D tensor")
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"invalid rank={rank} for world={world}")
    if token_capacity <= 0 or token_capacity % (2 * world) != 0:
        raise ValueError(f"token_capacity={token_capacity} must be divisible by 2 * world ({2 * world})")
    half = token_capacity // 2
    shard_rows = half // world
    live_clamped = max(0, min(int(live), token_capacity))
    max_id = table.shape[0] - 1
    flat_tokens = token_ids.reshape(-1).to(dtype=torch.int64, device="cpu")
    table_cpu = table.to(device="cpu")
    out = torch.zeros((2 * shard_rows, table.shape[1]), dtype=table.dtype, device="cpu")

    offsets = (rank * shard_rows, half + rank * shard_rows)
    for half_idx, base in enumerate(offsets):
        dst_base = half_idx * shard_rows
        for local_row in range(shard_rows):
            global_row = base + local_row
            if global_row < live_clamped:
                tid = int(flat_tokens[global_row].item()) if global_row < flat_tokens.numel() else 0
                tid = max(0, min(tid, max_id))
                out[dst_base + local_row].copy_(table_cpu[tid])
    return out


@dataclass(frozen=True)
class HostEmbedStaging:
    """Rank-local pinned mapped-host staging resources for CPU DDR5 embedding gather."""

    table: torch.Tensor
    stage: torch.Tensor
    consumed: torch.Tensor
    sequence: torch.Tensor
    ready: Any
    stage_region: Any
    consumed_region: Any

    @classmethod
    def allocate(
        cls,
        table: torch.Tensor,
        max_stage_rows: int,
        sequence: torch.Tensor,
        *,
        host_allocator,
        ready: Any = None,
    ) -> HostEmbedStaging:
        """Allocate mapped-host staging and release-word regions for ``table`` (0 B GPU VRAM).

        ``host_allocator`` matches ``CoreStorage.host_allocate(name, shape, dtype)`` and returns
        an object exposing ``.address``, ``.extent``, ``.host_view``, and ``.device_view``.
        """
        if not isinstance(table, torch.Tensor) or table.ndim != 2 or not table.is_contiguous():
            raise ValueError("host embedding table must be a contiguous 2D tensor")
        if table.dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"host embedding table dtype must be BF16/FP16/FP32, got {table.dtype}")
        if type(max_stage_rows) is not int or max_stage_rows <= 0:
            raise ValueError("max_stage_rows must be a positive integer")
        if not isinstance(sequence, torch.Tensor) or sequence.shape != (1,) or sequence.dtype != torch.int64:
            raise ValueError("submission_sequence must be an int64[1] tensor")

        stage_region = host_allocator(HOST_EMBED_STAGE_BUFFER, (max_stage_rows, table.shape[1]), table.dtype)
        consumed_region = host_allocator(HOST_EMBED_CONSUMED_BUFFER, (1,), torch.int64)
        stage_region.host_view.zero_()
        consumed_region.host_view.zero_()

        if ready is None:
            if table.device.type == "cuda":
                ready = torch.cuda.Event(external=True)
                ready.record(torch.cuda.current_stream(table.device))
            else:
                ready = SimpleNamespace(cuda_event=1)

        return cls(
            table=table,
            stage=stage_region.device_view,
            consumed=consumed_region.device_view,
            sequence=sequence,
            ready=ready,
            stage_region=stage_region,
            consumed_region=consumed_region,
        )

    def buffers(self) -> dict[str, torch.Tensor]:
        """Execution buffer descriptors to merge into ``PreparedExecution(buffers=...)``."""
        return {
            HOST_EMBED_TABLE_BUFFER: self.table,
            HOST_EMBED_STAGE_BUFFER: self.stage,
            HOST_EMBED_CONSUMED_BUFFER: self.consumed,
        }

    def events(self) -> dict[str, int]:
        """External CUDA event mapping to merge into ``PreparedExecution(export_events=...)``."""
        return {HOST_EMBED_READY_EVENT: int(self.ready.cuda_event)}

    def zero_ranges(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Disposable mapped-host address spans so ``.flare`` export stores 0 B for staging."""
        return (
            (int(self.stage_region.address), int(self.stage_region.extent)),
            (int(self.consumed_region.address), int(self.consumed_region.extent)),
        )

    export_zero_ranges = zero_ranges

    def manifest_binding(
        self,
        *,
        rank: int,
        world: int,
        layouts: Sequence[Mapping[str, Any] | None],
    ) -> dict[str, Any]:
        """Build an explicit ``host_embed`` binding dict for in-process ``PreparedExecution``."""
        if type(world) is not int or world <= 0 or type(rank) is not int or not 0 <= rank < world:
            raise ValueError(f"invalid host_embed rank={rank} for world={world}")
        return {
            "rank": rank,
            "world": world,
            "ready_event": int(self.ready.cuda_event),
            "layouts": [None if entry is None else dict(entry) for entry in layouts],
        }


class PreparedHostEmbedStage:
    """Graph-scoped handle for copying CPU-staged host embeddings via Copy Engine H2D DMA.

    Stores the external readiness event on ``self.handle`` so AOT multi-rank forward
    compilation (``ignition/preparation/aot.py`` ``unbacked_sources``) rebinds per-rank
    CUDA event handles automatically without guard mismatches.
    """

    def __init__(self, staging: HostEmbedStaging, rows: int) -> None:
        if type(rows) is not int or not 0 < rows <= staging.stage.shape[0]:
            raise ValueError(f"staged rows ({rows}) must be in [1, {staging.stage.shape[0]}]")
        self.stage = staging.stage[:rows]
        self.consumed = staging.consumed
        self.sequence = staging.sequence
        self.handle = int(staging.ready.cuda_event)
        self.rows = rows

    def copy_stage(
        self,
        *,
        live_counts: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Copy ``self.rows`` staged embedding rows into a transient GPU buffer (``0 B`` persistent VRAM)."""
        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty(self.stage.shape, dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy(
            self.stage, dst, self.consumed, self.sequence, self.handle,
        )
        if live_counts is not None:
            row = torch.arange(self.rows, dtype=torch.int32, device=target_device)
            dst = torch.where((row < live_counts[0])[:, None], dst, 0)
        return dst

    def gather_sharded(
        self,
        shard_tokens: int,
        *,
        streams: int = 1,
        live_counts: torch.Tensor | None = None,
        offset_a: int | torch.Tensor | None = None,
        offset_b: int | torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy this rank's ``2 * shard_tokens`` staged rows via CE H2D and materialize ``(res_a, res_b)``.

        Matches ``hyperflare_recipes/components/host_embedding.py::HostRowGather.gather_sharded``:
        - ``streams == 1``: returns ``([shard_tokens, hidden], [shard_tokens, hidden])``
        - ``streams > 1``: returns ``([shard_tokens, streams, hidden], [shard_tokens, streams, hidden])``
        """
        if type(shard_tokens) is not int or shard_tokens <= 0:
            raise ValueError("shard_tokens must be a positive integer")
        if self.rows != 2 * shard_tokens:
            raise ValueError(f"PreparedHostEmbedStage rows ({self.rows}) must equal 2 * shard_tokens ({2 * shard_tokens})")
        if type(streams) is not int or streams <= 0:
            raise ValueError("streams must be a positive integer")

        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty(self.stage.shape, dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy(
            self.stage, dst, self.consumed, self.sequence, self.handle,
        )
        half_a = dst[:shard_tokens]
        half_b = dst[shard_tokens:]
        if live_counts is not None and offset_a is not None and offset_b is not None:
            row = torch.arange(shard_tokens, dtype=torch.int32, device=target_device)
            live = live_counts[0]
            half_a = torch.where((row + offset_a < live)[:, None], half_a, 0)
            half_b = torch.where((row + offset_b < live)[:, None], half_b, 0)
        if streams == 1:
            return half_a.contiguous(), half_b.contiguous()
        res_a = half_a[:, None, :].expand(-1, streams, -1).contiguous()
        res_b = half_b[:, None, :].expand(-1, streams, -1).contiguous()
        return res_a, res_b

    def copy_half_a(
        self,
        half_rows: int,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Wait on ``host_embed_ready`` and H2D-copy Half A (``stage[:half_rows]``) without releasing ``stage``."""
        if type(half_rows) is not int or half_rows <= 0:
            raise ValueError("half_rows must be a positive integer")
        if self.rows != 2 * half_rows:
            raise ValueError(
                f"PreparedHostEmbedStage rows ({self.rows}) must equal 2 * half_rows ({2 * half_rows})"
            )
        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty((half_rows, self.stage.shape[1]), dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy_slice(
            self.stage[:half_rows], dst, self.handle, True,
        )
        return dst

    def copy_half_b(
        self,
        half_rows: int,
        *,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """H2D-copy Half B (``stage[half_rows:2*half_rows]``) without waiting or releasing ``stage``."""
        if type(half_rows) is not int or half_rows <= 0:
            raise ValueError("half_rows must be a positive integer")
        if self.rows != 2 * half_rows:
            raise ValueError(
                f"PreparedHostEmbedStage rows ({self.rows}) must equal 2 * half_rows ({2 * half_rows})"
            )
        target_device = self.stage.device if device is None else torch.device(device)
        dst = torch.empty((half_rows, self.stage.shape[1]), dtype=self.stage.dtype, device=target_device)
        torch.ops.flare.staged_host_embed_copy_slice(
            self.stage[half_rows : 2 * half_rows], dst, self.handle, False,
        )
        return dst

    def signal_consumed(self) -> None:
        """Emit the deferred system-release store releasing ``host_embed_stage`` for the next chunk."""
        torch.ops.flare.signal_host_embed_consumed(self.consumed, self.sequence)

    def expand_half(
        self,
        raw_half: torch.Tensor,
        *,
        streams: int = 1,
        live_counts: torch.Tensor | None = None,
        offset: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Fuse ``live_counts`` zero-fill and ``1 -> streams`` expand for one half (bit-identical to ``gather_sharded``)."""
        if raw_half.ndim != 2:
            raise ValueError(f"expand_half requires a 2D [half_rows, hidden] tensor, got {raw_half.shape}")
        if type(streams) is not int or streams <= 0:
            raise ValueError("streams must be a positive integer")
        half = raw_half
        if live_counts is not None and offset is not None:
            row = torch.arange(raw_half.shape[0], dtype=torch.int32, device=raw_half.device)
            live = live_counts[0]
            half = torch.where((row + offset < live)[:, None], half, 0)
        if streams == 1:
            return half.contiguous()
        return half[:, None, :].expand(-1, streams, -1).contiguous()
