# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Bind Helios's native Rust RoCE RDMA proxy via ``flare_heliopause``."""

from __future__ import annotations

import contextlib
from collections.abc import Sequence
from types import SimpleNamespace

import flare_heliopause

BLOB_STRUCT_ERR = "roce proxy blob size mismatch"
SUPPORTED_ABI_VERSIONS = (15, 16)
ABI_VERSION = 16
MAX_LANES = 4


def _neighbor_ranks(rank: int, world: int, *, ring_open: bool) -> set[int]:
    """Ranks adjacent to ``rank`` on a closed ring or open line."""
    if ring_open:
        return {peer for peer in (rank - 1, rank + 1) if 0 <= peer < world}
    return {(rank - 1) % world, (rank + 1) % world}


def _validate_traffic_class(traffic_class: int) -> int:
    """Validate the IP DSCP/ECN byte for RoCE queue pairs."""
    if isinstance(traffic_class, bool) or not isinstance(traffic_class, int):
        raise ValueError("traffic_class must be an integer from 0 to 255")
    if not 0 <= traffic_class <= 255:
        raise ValueError("traffic_class must be an integer from 0 to 255")
    return traffic_class


def _supported_native_abis() -> tuple[int, ...]:
    fn = getattr(flare_heliopause, "roce_supported_abi_versions", None)
    if fn is not None:
        return tuple(int(v) for v in fn())
    return (int(flare_heliopause.roce_abi_version()),)


def _validate_abi(abi: int | None) -> int:
    target = ABI_VERSION if abi is None else abi
    if isinstance(target, bool) or not isinstance(target, int):
        raise ValueError(f"RoCE proxy ABI must be an integer, got {target!r}")
    if target not in SUPPORTED_ABI_VERSIONS:
        raise ValueError(
            f"unsupported RoCE proxy ABI {target}; expected one of {SUPPORTED_ABI_VERSIONS}"
        )
    return target


def load(abi: int | None = None):
    """Return a thin namespace over ``flare_heliopause``'s native Rust RoCE ABI helpers."""
    target = _validate_abi(abi)
    supported = _supported_native_abis()
    if target not in supported:
        raise RuntimeError(
            f"native RoCE proxy ABI {target} is not supported by flare_heliopause (supported: {supported})"
        )
    return SimpleNamespace(
        roce_abi_version=lambda: target,
        roce_blob_bytes=lambda: int(flare_heliopause.roce_blob_bytes()),
    )


class Layout:
    """Byte offsets of the pinned region shared by the GPU kernels and Helios's Rust proxy."""

    __slots__ = (
        "recv_off",
        "flag_off",
        "send_off",
        "ctrl_off",
        "total_bytes",
        "flag_stride",
        "slots",
        "pipe_send_off",
        "pipe_recv_off",
        "pipe_flag_off",
        "shard_cap",
        "max_chunks",
        "pipe_bytes",
        "varlen_recv_off",
        "varlen_flag_off",
        "varlen_bytes",
        "varlen_max_chunks",
    )

    def __init__(
        self,
        world_size: int,
        slot_bytes: int,
        pipe_bytes: int = 0,
        varlen_bytes: int = 0,
        *,
        abi: int | None = None,
    ) -> None:
        target = _validate_abi(abi)
        try:
            out = (
                flare_heliopause.roce_layout(
                    int(world_size),
                    int(slot_bytes),
                    int(pipe_bytes),
                    int(varlen_bytes),
                )
                if abi is None
                else flare_heliopause.roce_layout(
                    int(world_size),
                    int(slot_bytes),
                    int(pipe_bytes),
                    int(varlen_bytes),
                    target,
                )
            )
        except ValueError as exc:
            raise ValueError(
                f"unsupported RoCE geometry: world_size={world_size} slot_bytes={slot_bytes} "
                f"pipe_bytes={pipe_bytes} varlen_bytes={varlen_bytes} (2..16 ranks, sizes "
                "multiples of 4096, at most 4 GiB of variable-length capacity)"
            ) from exc
        (
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.ctrl_off,
            self.total_bytes,
            self.flag_stride,
            self.slots,
            self.pipe_send_off,
            self.pipe_recv_off,
            self.pipe_flag_off,
            self.shard_cap,
            self.max_chunks,
            self.pipe_bytes,
            self.varlen_recv_off,
            self.varlen_flag_off,
            self.varlen_bytes,
            self.varlen_max_chunks,
        ) = (int(v) for v in out)


class Proxy:
    """Owns one native Rust RDMA proxy context for one rank via ``flare_heliopause``."""

    def __init__(
        self,
        *,
        world_size: int,
        rank: int,
        hca_names: tuple[str, ...],
        gid_index: int | Sequence[int],
        region_ptr: int,
        region_bytes: int,
        slot_bytes: int,
        pipe_bytes: int = 0,
        varlen_bytes: int = 0,
        ring: bool = False,
        ring_open: bool = False,
        lanes: int = 1,
        traffic_class: int = 0,
        abi: int | None = None,
    ) -> None:
        target = _validate_abi(abi)
        if not 1 <= int(lanes) <= MAX_LANES:
            raise ValueError(f"lanes must be 1..{MAX_LANES}, got {lanes}")
        if isinstance(gid_index, int) and not isinstance(gid_index, bool):
            gid_indices = (int(gid_index),) * len(hca_names)
        elif isinstance(gid_index, Sequence) and not isinstance(
            gid_index, (str, bytes)
        ):
            gid_indices = tuple(int(g) for g in gid_index)
            if len(gid_indices) != len(hca_names):
                raise ValueError(
                    f"gid_index has {len(gid_indices)} entries for {len(hca_names)} HCAs"
                )
        else:
            raise TypeError(
                "gid_index must be an int or a sequence of ints aligned with hca_names"
            )
        load(target)
        roce_proxy_cls = getattr(flare_heliopause, "RoceProxy", None)
        if roce_proxy_cls is None:
            raise RuntimeError(
                "flare_heliopause.RoceProxy is unavailable (requires a Linux build with helios-core/roce)"
            )
        self.abi = target
        self.world_size = int(world_size)
        self.rank = int(rank)
        self.hca_names = tuple(hca_names)
        self.ring = bool(ring)
        self.ring_open = bool(ring_open)
        self.lanes = int(lanes)
        self.traffic_class = _validate_traffic_class(traffic_class)
        self._proxy = (
            roce_proxy_cls(
                self.world_size,
                self.rank,
                list(self.hca_names),
                list(gid_indices),
                int(self.traffic_class),
                self.lanes,
                int(region_ptr),
                int(region_bytes),
                int(slot_bytes),
                int(pipe_bytes),
                int(varlen_bytes),
            )
            if abi is None
            else roce_proxy_cls(
                self.world_size,
                self.rank,
                list(self.hca_names),
                list(gid_indices),
                int(self.traffic_class),
                self.lanes,
                int(region_ptr),
                int(region_bytes),
                int(slot_bytes),
                int(pipe_bytes),
                int(varlen_bytes),
                target,
            )
        )
        try:
            if self.ring_open:
                self._proxy.enable_ring_open()
            elif self.ring:
                self._proxy.enable_ring()
        except Exception:
            self.close()
            raise

    def local_blob(self) -> bytes:
        if self._proxy is None:
            raise RuntimeError("RoCE proxy is closed")
        blob = bytes(self._proxy.local_blob())
        if len(blob) != int(flare_heliopause.roce_blob_bytes()):
            raise RuntimeError(BLOB_STRUCT_ERR)
        return blob

    def connect(self, blobs: list[bytes], routes: list[list[tuple[int, int]]]) -> None:
        if self._proxy is None:
            raise RuntimeError("RoCE proxy is closed")
        n = int(flare_heliopause.roce_blob_bytes())
        if len(blobs) != self.world_size or any(len(b) != n for b in blobs):
            raise RuntimeError(BLOB_STRUCT_ERR)
        if len(routes) != self.world_size:
            raise RuntimeError("RoCE routes must list every rank")
        rails = max(len(r) for r in routes)
        flat: list[int] = []
        neighbors = _neighbor_ranks(
            self.rank, self.world_size, ring_open=self.ring_open
        ) | {self.rank}
        for peer, rail_links in enumerate(routes):
            relayed = (self.ring or self.ring_open) and peer not in neighbors
            if relayed and rail_links:
                raise RuntimeError("ring routes must leave non-neighbors unconnected")
            if peer != self.rank and not relayed and len(rail_links) != rails:
                raise RuntimeError(
                    f"RoCE routes to rank {peer} have {len(rail_links)} rails, expected {rails}"
                )
            for k in range(rails):
                link = rail_links[k] if peer != self.rank and not relayed else (0, 0)
                flat.extend((int(link[0]), int(link[1])))
        self._proxy.connect(b"".join(blobs), flat, int(rails))

    def set_relay(self, plan: list[int]) -> None:
        if self._proxy is None:
            raise RuntimeError("RoCE proxy is closed")
        self._proxy.set_relay([int(v) for v in plan])

    def set_hairpin_peers(self, peers: Sequence[int]) -> None:
        if self._proxy is None:
            raise RuntimeError("RoCE proxy is closed")
        self._proxy.set_hairpin_peers([int(v) for v in peers])

    def start(self) -> None:
        if self._proxy is None:
            raise RuntimeError("RoCE proxy is closed")
        self._proxy.start()

    def stop(self) -> None:
        if self._proxy is not None:
            self._proxy.stop()

    def failed(self) -> bool:
        return self._proxy is not None and bool(self._proxy.failed())

    def error(self) -> str:
        return "" if self._proxy is None else str(self._proxy.error())

    def stats(self) -> dict[str, int | bool | list[int]]:
        if self._proxy is None:
            return {}
        return {
            "ops_posted": int(self._proxy.stat(0)),
            "ring_forwarded": int(self._proxy.stat(3)),
            "relay": bool(self._proxy.stat(6)),
            "relay_forwarded": int(self._proxy.stat(5)),
            "connected_peers": int(self._proxy.stat(4)),
            "writes_completed": int(self._proxy.stat(1)),
            "last_seq": int(self._proxy.stat(2)),
            "writes_completed_per_hca": [
                int(self._proxy.hca_stat(hca, 0))
                for hca in range(len(self.hca_names))
            ],
            "bytes_posted_per_hca": [
                int(self._proxy.hca_stat(hca, 1))
                for hca in range(len(self.hca_names))
            ],
        }

    def close(self) -> None:
        proxy, self._proxy = self._proxy, None
        if proxy is not None:
            proxy.close()

    def __del__(self) -> None:  # pragma: no cover - defensive teardown
        with contextlib.suppress(Exception):
            self.close()


def for_abi(abi: int) -> SimpleNamespace:
    """Return a proxy backend namespace bound to a specific supported RoCE ABI (15 or 16)."""
    target = _validate_abi(abi)

    def _layout(
        world_size: int,
        slot_bytes: int,
        pipe_bytes: int = 0,
        varlen_bytes: int = 0,
    ) -> Layout:
        return Layout(
            world_size,
            slot_bytes,
            pipe_bytes,
            varlen_bytes,
            abi=target,
        )

    def _proxy_ctor(**kwargs) -> Proxy:
        return Proxy(**kwargs, abi=target)

    return SimpleNamespace(
        ABI_VERSION=target,
        SUPPORTED_ABI_VERSIONS=SUPPORTED_ABI_VERSIONS,
        BLOB_STRUCT_ERR=BLOB_STRUCT_ERR,
        MAX_LANES=MAX_LANES,
        load=lambda: load(target),
        Layout=_layout,
        Proxy=_proxy_ctor,
    )


__all__ = [
    "ABI_VERSION",
    "BLOB_STRUCT_ERR",
    "MAX_LANES",
    "SUPPORTED_ABI_VERSIONS",
    "Layout",
    "Proxy",
    "for_abi",
    "load",
]
