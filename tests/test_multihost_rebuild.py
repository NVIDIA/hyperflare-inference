# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for multi-host prepared-weight fabric streaming and rebuild CLI wiring."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import socket
import threading
from types import SimpleNamespace

import pytest
import torch

from ignition.cli import _parser, _subcommand_parser
from ignition.cli.config import Configuration
from ignition.cli.rebuild import (
    _rebuild_unified,
    rebuild as cli_rebuild,
    resolve_rebuild_parameters,
)
from ignition.declaration import Checkpoint, RankCosts, Recipe
from ignition.errors import UsageError
from ignition.parameters import RecipeParameters
from ignition.preparation.prepared_source import (
    PreparedSourceServer,
    RemotePreparedWeightImporter,
    _peer_engram_manifest_subset,
    _peer_metadata_subset,
)
from ignition.preparation.prepared_weights import (
    PreparedCoreSource,
    PreparedWeightImporter,
    RankWeightCatalog,
)
from ignition.registry import ResolvedModel


class _FakeNativePreparedCore:
    def __init__(self, metadata: dict, alloc_bytes: dict[tuple[int, int], bytes], assets: dict[str, bytes], engram=None):
        self._metadata = metadata
        self._alloc_bytes = alloc_bytes
        self._assets = assets
        self._engram = engram
        self.asset_reads: dict[str, int] = {}

    def metadata(self) -> str:
        return json.dumps(self._metadata)

    def engram_manifest(self) -> str | None:
        return None if self._engram is None else json.dumps(self._engram)

    def read_allocation_span(self, rank: int, allocation: int, offset: int, nbytes: int) -> bytes:
        data = self._alloc_bytes[(int(rank), int(allocation))]
        return data[offset : offset + nbytes]

    def read_allocation_span_into(self, rank: int, allocation: int, offset: int, buf) -> int:
        raw = self.read_allocation_span(rank, allocation, offset, len(buf))
        buf[:] = raw
        return len(raw)

    def read_asset(self, name: str) -> bytes:
        self.asset_reads[name] = self.asset_reads.get(name, 0) + 1
        return self._assets[name]

    def close(self) -> None:
        pass


def _make_fake_importer():
    t0 = torch.arange(16, dtype=torch.float32)
    t1 = torch.arange(16, 32, dtype=torch.float32)
    rank0_buf = bytes(t0.view(torch.uint8).numpy()) + bytes(t1.view(torch.uint8).numpy())
    # Rank 1 has distinct values and an aliased view over the first 64 bytes.
    r1_t0 = torch.arange(100, 116, dtype=torch.float32)
    r1_t1 = torch.arange(200, 216, dtype=torch.float32)
    rank1_buf = bytes(r1_t0.view(torch.uint8).numpy()) + bytes(r1_t1.view(torch.uint8).numpy())
    tok_bytes = b'{"version":"1.0","model":{"vocab":{"a":0}}}'
    tok_sha = hashlib.sha256(tok_bytes).hexdigest()

    def _view(name, offset):
        return {
            "name": name,
            "group": "misc",
            "dtype": "float32",
            "element_bytes": 4,
            "shape": [16],
            "stride": [1],
            "layout_type": "",
            "allocation": 0,
            "allocation_name": "device-0",
            "memory": "device",
            "offset": offset,
            "nbytes": 64,
            "storage_class": "weights",
            "packing": None,
            "sources": [],
            "padding": [],
            "statistics_domain": "",
        }

    metadata = {
        "source_path": "/tmp/fake-core",
        "core_id": "a" * 64,
        "model_identity": "org/model",
        "hardware_identity": "sm121",
        "publisher": {"namespace": "org"},
        "deployment_id": "gb10-tp2",
        "tensor_parallel": 2,
        "architecture": [12, 1],
        "preparation": {
            "version": 1,
            "recipe": "dummy",
            "checkpoint_repository": "org/model",
            "checkpoint_revision": "rev",
            "local_checkpoint": False,
            "parameters": [
                {"key": "max_concurrency", "scope": "deployment", "value": 8},
                {"key": "online_mxfp8", "scope": "target_weight", "value": True},
                {"key": "speculation.draft_tokens", "scope": "draft_weight", "value": 3},
            ],
        },
        "serving_contract": {"model_id": "dummy", "max_sequence_tokens": 4096},
        "frontend": {"eos_token_ids": [1]},
        "sampling_defaults": None,
        "engram": {"pad_token_id": 2, "compressed_vocabulary": 8, "tables": 1},
        "assets": [
            {"name": "tokenizer", "nbytes": len(tok_bytes), "sha256": tok_sha},
        ],
        "ranks": [
            {"rank": 0, "version": 1, "views": [_view("w.a", 0), _view("w.b", 64)], "unavailable": []},
            {
                "rank": 1,
                "version": 1,
                "views": [_view("w.a", 0), _view("w.a_alias", 0), _view("w.b", 64)],
                "unavailable": [],
            },
        ],
    }
    engram = {
        "token_map": [0, 1, 2, 3],
        "pad_token_id": 2,
        "compressed_vocabulary": 8,
        "tables": [{
            "layer": 1,
            "rows": 16,
            "embedding_width": 64,
            "weights": [{"path": "/rank0/only/engram-w.safetensors", "offset": 0, "nbytes": 1024}],
            "scales": [{"path": "/rank0/only/engram-s.safetensors", "offset": 0, "nbytes": 64}],
            "shards": [{
                "rank": 1,
                "first_row": 8,
                "rows": 8,
                "weights": [{"path": "/rank0/only/engram-w1.safetensors", "offset": 0, "nbytes": 512}],
                "scales": [{"path": "/rank0/only/engram-s1.safetensors", "offset": 0, "nbytes": 32}],
            }],
        }],
    }
    native = _FakeNativePreparedCore(
        metadata,
        {(0, 0): rank0_buf, (1, 0): rank1_buf},
        {"tokenizer": tok_bytes},
        engram=engram,
    )
    spec = PreparedCoreSource(source="/tmp/fake-core", profiles=(), deployment="gb10-tp2", tensor_parallel=2)
    return PreparedWeightImporter(native, spec, metadata), r1_t0, r1_t1, tok_bytes


def test_prepared_source_streams_rank_views_aliases_assets_and_engram(tmp_path):
    importer, r1_t0, r1_t1, tok_bytes = _make_fake_importer()
    key = b"k" * 32
    identity = "test-identity-sha"
    root_sock, peer_sock = socket.socketpair()
    server = PreparedSourceServer(importer, root_sock, key, rank=1, identity=identity)
    server.thread.start()
    try:
        peer_meta = _peer_metadata_subset(importer._metadata, rank=1)
        assert [r["rank"] for r in peer_meta["ranks"]] == [1]
        peer_engram = _peer_engram_manifest_subset(importer.engram_manifest())
        assert "weights" not in peer_engram["tables"][0]
        assert "scales" not in peer_engram["tables"][0]
        assert peer_engram["tables"][0]["shards"] == [{"rank": 1, "first_row": 8, "rows": 8}]
        remote = RemotePreparedWeightImporter(
            peer_sock, key, rank=1, identity=identity, metadata=peer_meta,
            engram_manifest=peer_engram,
        )
        server.wait_ready()
        views = remote.load_views(rank=1, device="cpu", preserve_aliases=True)
        assert torch.equal(views["w.a"], r1_t0)
        assert torch.equal(views["w.b"], r1_t1)
        # Alias preserved: w.a and w.a_alias share the same underlying storage.
        assert views["w.a"].untyped_storage().data_ptr() == views["w.a_alias"].untyped_storage().data_ptr()
        # Rank isolation: peer rank 1 cannot request rank 0 spans.
        with pytest.raises(ValueError, match="cannot materialize span for rank 0"):
            remote._materialize_span_tensor(0, 0, 0, 64, device="cpu")
        # Leading padding prefixes zero bytes before the streamed payload span.
        padded = remote._materialize_span_tensor(1, 0, 0, 64, device="cpu", leading_pad=16)
        assert padded.shape == (80,)
        assert torch.all(padded[:16] == 0)
        assert torch.equal(padded[16:].view(torch.float32), r1_t0)
        with pytest.raises(ValueError, match="leading_pad"):
            remote._materialize_span_tensor(1, 0, 0, 64, device="cpu", leading_pad=-4)
        # Asset transfer + SHA-256 verification (native read_asset cached once across requests).
        assert remote.read_asset("tokenizer") == tok_bytes
        assert importer._native.asset_reads["tokenizer"] == 1
        materialized = remote.materialize_assets(tmp_path / "assets")
        assert Path(materialized["tokenizer"]["path"]).read_bytes() == tok_bytes
        assert importer._native.asset_reads["tokenizer"] == 1
        # Peer compatibility validation checks world size, architecture, and PreparationManifest rules.
        matching_manifest = {
            "version": 1,
            "recipe": "dummy",
            "checkpoint_repository": "org/model",
            "checkpoint_revision": "rev",
            "local_checkpoint": False,
            "parameters": [
                {
                    "key": "max_concurrency",
                    "scope": "PREPARATION_PARAMETER_SCOPE_DEPLOYMENT",
                    "value": {"uint_value": 16},
                },
                {
                    "key": "online_mxfp8",
                    "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
                    "value": {"bool_value": True},
                },
                {
                    "key": "speculation.draft_tokens",
                    "scope": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT",
                    "value": {"uint_value": 3},
                },
            ],
        }
        remote.validate_preparation_compatibility(matching_manifest, world_size=2, architecture=(12, 1))
        # Target-only rebuild (--no-mtp) omits draft_weight parameters and stays compatible.
        target_only_manifest = {
            **matching_manifest,
            "parameters": [p for p in matching_manifest["parameters"] if "DRAFT" not in p["scope"]],
        }
        remote.validate_preparation_compatibility(target_only_manifest, world_size=2, architecture=(12, 1))
        with pytest.raises(ValueError, match="world size"):
            remote.validate_preparation_compatibility(matching_manifest, world_size=4, architecture=(12, 1))
        with pytest.raises(ValueError, match="architecture"):
            remote.validate_preparation_compatibility(matching_manifest, world_size=2, architecture=(12, 0))
        with pytest.raises(ValueError, match="provenance"):
            remote.validate_preparation_compatibility(
                {**matching_manifest, "recipe": "other"}, world_size=2, architecture=(12, 1),
            )
        with pytest.raises(ValueError, match="provenance"):
            remote.validate_preparation_compatibility(
                {**matching_manifest, "checkpoint_revision": "other-rev"}, world_size=2, architecture=(12, 1),
            )
        with pytest.raises(ValueError, match="target_weight"):
            remote.validate_preparation_compatibility(
                {
                    **matching_manifest,
                    "parameters": [
                        {
                            "key": "online_mxfp8",
                            "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
                            "value": {"bool_value": False},
                        },
                    ],
                },
                world_size=2,
                architecture=(12, 1),
            )
        with pytest.raises(ValueError, match="draft_weight"):
            remote.validate_preparation_compatibility(
                {
                    **matching_manifest,
                    "parameters": [
                        {
                            "key": "online_mxfp8",
                            "scope": "PREPARATION_PARAMETER_SCOPE_TARGET_WEIGHT",
                            "value": {"bool_value": True},
                        },
                        {
                            "key": "speculation.draft_tokens",
                            "scope": "PREPARATION_PARAMETER_SCOPE_DRAFT_WEIGHT",
                            "value": {"uint_value": 4},
                        },
                    ],
                },
                world_size=2,
                architecture=(12, 1),
            )
        # Unsorted or duplicate parameter keys are rejected to match Helios validate_preparation_manifest.
        with pytest.raises(ValueError, match="strictly ascending"):
            remote.validate_preparation_compatibility(
                {
                    **matching_manifest,
                    "parameters": list(reversed(matching_manifest["parameters"])),
                },
                world_size=2,
                architecture=(12, 1),
            )
        with pytest.raises(ValueError, match="strictly ascending"):
            remote.validate_preparation_compatibility(
                {
                    **matching_manifest,
                    "parameters": [
                        matching_manifest["parameters"][0],
                        matching_manifest["parameters"][0],
                    ],
                },
                world_size=2,
                architecture=(12, 1),
            )
        saved_prep = remote._metadata["preparation"]
        remote._metadata["preparation"] = None
        try:
            with pytest.raises(ValueError, match="PreparationManifest"):
                remote.validate_preparation_compatibility(matching_manifest, world_size=2, architecture=(12, 1))
        finally:
            remote._metadata["preparation"] = saved_prep
        # Remote importer wraps live transport sockets and must fail closed on pickling.
        import pickle

        with pytest.raises(TypeError, match="cannot be pickled"):
            pickle.dumps(remote)
        # Engram manifest preserves geometry/hash metadata without rank-zero host paths.
        assert remote.engram_manifest()["compressed_vocabulary"] == 8
        assert "weights" not in remote.engram_manifest()["tables"][0]
        assert "scales" not in remote.engram_manifest()["tables"][0]
        remote.finish(keep_transport=True)
        server.join()
        assert server.stats["payload_bytes"] == 192
        assert server.stats["metadata_bytes"] == len(tok_bytes)
        assert remote.report()["transport"] == "control TCP"
        # 1-stream fabric transport stays labeled "fabric TCP" even after close_transport() clears sockets.
        remote._used_fabric = True
        remote.close_transport()
        assert remote.report()["transport"] == "fabric TCP"
        # Post-finish guard rejects late span and uncached asset reads while serving cached assets.
        assert remote.read_asset("tokenizer") == tok_bytes
        with pytest.raises(RuntimeError, match="already drained"):
            remote._materialize_span_tensor(1, 0, 0, 64, device="cpu")
        remote._assets["uncached_asset"] = {"name": "uncached_asset", "nbytes": 4, "sha256": "0" * 64}
        with pytest.raises(RuntimeError, match="already drained"):
            remote.read_asset("uncached_asset")
        remote.close()
    finally:
        root_sock.close()
        peer_sock.close()


def test_rebuild_cli_exposes_multihost_flags_and_preserves_multi_host_param():
    parser = _parser()
    sub = _subcommand_parser(parser, "rebuild")
    args = parser.parse_args([
        "rebuild", "fake-core",
        "--ranks", "4",
        "--rendezvous", "10.0.0.1:29783",
        "--roce-ring",
        "--transfer-streams", "8",
        "--reuse-weights",
    ])
    assert args.ranks == 4
    assert args.rendezvous == "10.0.0.1:29783"
    assert args.roce_ring is True
    assert args.transfer_streams == 8
    assert args.reuse_weights is True

    # Multi-host validation rejects missing --rendezvous and --tuning-gpus.
    bad_no_rdv = parser.parse_args(["rebuild", "fake-core", "--ranks", "4"])
    with pytest.raises(UsageError, match="--rendezvous"):
        cli_rebuild(bad_no_rdv)
    bad_tuning = parser.parse_args([
        "rebuild", "fake-core", "--ranks", "4", "--rendezvous", "10.0.0.1:29783", "--tuning-gpus", "0,1",
    ])
    with pytest.raises(UsageError, match="--tuning-gpus"):
        cli_rebuild(bad_tuning)

    # resolve_rebuild_parameters preserves multi_host=True when requested.
    importer, _, _, _ = _make_fake_importer()
    recipe = Recipe(
        name="dummy",
        served_model_name="dummy",
        prepare=lambda *a, **kw: None,
        usage=lambda *a, **kw: (),
        checkpoints=(Checkpoint("dummy", "org/model", "rev", "Arch", 1, 1),),
        context=4096,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=8, prefill_chunk=512),
        ranks={},
    )
    model = ResolvedModel(recipe=recipe, checkpoint=recipe.checkpoints[0], directory=None)
    cfg = Configuration.load(None)
    resolved_mh, _ = resolve_rebuild_parameters(model, importer, args, cfg, multi_host=True)
    assert resolved_mh.multi_host is True
    resolved_sh, _ = resolve_rebuild_parameters(model, importer, args, cfg, multi_host=False)
    assert resolved_sh.multi_host is False

    # Unified --tp 3,4 rebuild CLI flags parse and reject invalid combinations.
    unified_args = parser.parse_args([
        "rebuild", "fake-core",
        "--tp", "3,4",
        "--ranks", "4",
        "--rendezvous", "10.0.0.1:29783",
        "--roce-ring",
        "--fail-on-divergence",
    ])
    assert unified_args.tp == "3,4"
    assert unified_args.fail_on_divergence is True
    bad_unified_reuse = parser.parse_args([
        "rebuild", "fake-core", "--tp", "3,4", "--reuse-weights",
    ])
    with pytest.raises(UsageError, match="--reuse-weights"):
        cli_rebuild(bad_unified_reuse)
    bad_unified_tp = parser.parse_args([
        "rebuild", "fake-core", "--tp", "3,4", "--tensor-parallel", "4",
    ])
    with pytest.raises(UsageError, match="--tp cannot be combined"):
        cli_rebuild(bad_unified_tp)
    # Single-element --tp also rejects --tensor-parallel and --deployment.
    bad_single_tp = parser.parse_args([
        "rebuild", "fake-core", "--tp", "4", "--tensor-parallel", "2",
    ])
    with pytest.raises(UsageError, match="--tp cannot be combined"):
        cli_rebuild(bad_single_tp)
    bad_single_dep = parser.parse_args([
        "rebuild", "fake-core", "--tp", "4", "--deployment", "gb10-tp4",
    ])
    with pytest.raises(UsageError, match="--tp cannot be combined"):
        cli_rebuild(bad_single_dep)
    # Single-host rebuild rejects --roce-ring and --transfer-streams cleanly.
    bad_single_roce = parser.parse_args(["rebuild", "fake-core", "--roce-ring"])
    with pytest.raises(UsageError, match="ring|ranks"):
        cli_rebuild(bad_single_roce)
    bad_single_streams = parser.parse_args(["rebuild", "fake-core", "--transfer-streams", "4"])
    with pytest.raises(UsageError, match="--transfer-streams"):
        cli_rebuild(bad_single_streams)
    # Multi-host unified rebuild rejects --tuning-gpus upfront.
    bad_mh_unified_tuning = parser.parse_args([
        "rebuild", "fake-core", "--tp", "3,4", "--ranks", "4",
        "--rendezvous", "10.0.0.1:29783", "--tuning-gpus", "0,1",
    ])
    with pytest.raises(UsageError, match="--tuning-gpus"):
        cli_rebuild(bad_mh_unified_tuning)


def test_rank_catalog_tuning_graphs_and_engram_manifest_retry():
    catalog = RankWeightCatalog.from_dict({
        "rank": 0,
        "version": 1,
        "views": [],
        "unavailable": [],
        "tuning_graphs": ["tune_moe", "tune_mla"],
    })
    assert catalog.tuning_graphs == frozenset({"tune_moe", "tune_mla"})

    # engram_manifest() must not memoize a transient read failure as None.
    importer, _, _, _ = _make_fake_importer()
    calls = {"n": 0}
    orig_engram = importer._native.engram_manifest

    def flaky_engram():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("transient read error")
        return orig_engram()

    importer._native.engram_manifest = flaky_engram
    with pytest.raises(RuntimeError, match="transient read error"):
        importer.engram_manifest()
    assert importer.engram_manifest()["compressed_vocabulary"] == 8
    assert calls["n"] == 2


def test_multihost_rebuild_passes_selected_and_reuse_weights_preflights_without_close(tmp_path, monkeypatch):
    """Exercise multi-host rebuild planning (`selected=`) and `--reuse-weights` preflight/teardown."""
    import flare_heliopause
    from ignition.cli import rebuild as rebuild_mod
    from ignition.cli.preparation import Host
    from ignition.planning import Gpu
    from ignition.preparation import core_storage, host_ranks, module_images, source_identity

    GIB = 1 << 30
    MIB = 1 << 20
    observed: dict = {}

    class _FakePrepared:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def export(self, dest, **kw):
            return SimpleNamespace(entry_path=tmp_path / "rebuilt")

    def _fake_rebuild(imp, plan, **kw):
        observed["rebuild_call"] = (plan.world_size, kw.get("ranks"))
        return _FakePrepared()

    # Recipe supports BOTH TP=2 and TP=4 (TP=2 easily fits on 4x 128 GiB GPUs).
    # Without `selected=tuple(range(len(gpus)))`, `planning.plan` would pick TP=2 and abort.
    recipe = Recipe(
        name="dummy_mh",
        served_model_name="dummy_mh",
        prepare=lambda *a, **kw: None,
        rebuild=_fake_rebuild,
        usage=lambda _p: (),
        checkpoints=(Checkpoint("dummy_mh", "org/model", "rev", "Arch", 4 * GIB, 4 * GIB),),
        context=4096,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=8, prefill_chunk=512),
        ranks={
            2: RankCosts(64 * MIB, 2 * MIB, 1 * GIB),
            4: RankCosts(64 * MIB, 2 * MIB, 1 * GIB),
        },
    )

    class _FakeImporter:
        model_identity = "org/model"
        deployment_id = "gb10-tp4"
        tensor_parallel = 4
        architecture = (12, 1)
        publisher = {"license_name": "apache-2.0", "license_link": ""}
        preparation = {
            "version": 1,
            "recipe": "dummy_mh",
            "checkpoint_repository": "org/model",
            "checkpoint_revision": "rev",
            "local_checkpoint": False,
            "parameters": [{"key": "max_concurrency", "scope": "deployment", "value": 8}],
        }
        serving_contract = {"served_names": ["dummy_mh"], "max_sequence_tokens": 4096}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def preparation_parameters(self):
            return {"max_concurrency": 8}

        def validate_preparation_compatibility(self, manifest, *, world_size, architecture):
            observed["compat"] = (world_size, tuple(architecture))

    class _FakeWeightSource:
        """Matches NativeWeightSource (only validate_preparation and metadata; no close())."""

        def validate_preparation(self, manifest_json, world_size, arch):
            observed["reuse_validated"] = (world_size, tuple(arch), json.loads(manifest_json)["recipe"])

        def metadata(self):
            return json.dumps({"entry": "cached-default"})

    class _FakeRendezvous:
        def __init__(self, *a, **kw):
            observed["rendezvous_init"] = True

        def accept(self, report=None):
            return tuple(
                {
                    "host": f"h{i}",
                    "boot_id": f"b{i}",
                    "rdma": [],
                    "gpu": {
                        "name": "NVIDIA GB10",
                        "uuid": f"GPU-{i}",
                        "total_bytes": 128 * GIB,
                        "free_bytes": 100 * GIB,
                        "capability": [12, 1],
                    },
                }
                for i in range(4)
            )

    class _FakeSignals:
        def __enter__(self):
            observed["signals_enter"] = True
            return self

        def __exit__(self, *exc):
            observed["signals_exit"] = True
            return None

    class _DummyCtx:
        host_regions = ()

        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{(tmp_path / "cache").as_posix()}"\n'
        f'kernel_cache = "{(tmp_path / "kernels").as_posix()}"\n'
        f'export_staging = "{(tmp_path / "staging").as_posix()}"\n'
    )
    gpu0 = Gpu(index=0, name="NVIDIA GB10", uuid="GPU-0", total_bytes=128 * GIB, free_bytes=100 * GIB, capability=(12, 1))
    monkeypatch.setattr(rebuild_mod.PreparedWeightImporter, "open", classmethod(lambda cls, *a, **kw: _FakeImporter()))
    monkeypatch.setattr(rebuild_mod, "current_recipes", lambda: (recipe,))
    monkeypatch.setattr(rebuild_mod, "_rebuild_publisher", lambda cfg, a, imp: SimpleNamespace(namespace="dev", development=True))
    monkeypatch.setattr(rebuild_mod.Host, "discover", classmethod(lambda cls: Host(gpus=(gpu0,), restriction=None)))
    monkeypatch.setattr(rebuild_mod.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(rebuild_mod, "_keep_reserve", lambda *a, **kw: None)
    monkeypatch.setattr(rebuild_mod, "_server_options", lambda *a, **kw: {})
    monkeypatch.setattr(host_ranks, "HostRendezvous", _FakeRendezvous)
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(source_identity, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "local_topology", lambda g: {"host": "h0", "boot_id": "b0"})
    monkeypatch.setattr(flare_heliopause, "export_reuse_weights", lambda *a: _FakeWeightSource())
    monkeypatch.setattr(flare_heliopause, "CliSignals", _FakeSignals)
    monkeypatch.setattr(core_storage, "CoreStorage", _DummyCtx)
    monkeypatch.setattr(module_images, "ModuleImages", _DummyCtx)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _idx: None)

    parser = _parser()
    args = parser.parse_args([
        "rebuild", "fake-core",
        "--config", str(cfg_path),
        "--ranks", "4",
        "--rendezvous", "10.0.0.1:29783",
        "--roce-ring",
        "--reuse-weights",
    ])
    assert cli_rebuild(args) == 0
    assert observed["compat"] == (4, (12, 1))
    assert observed["reuse_validated"] == (4, (12, 1), "dummy_mh")
    assert observed["rebuild_call"][0] == 4
    assert observed["signals_enter"] is True
    assert observed["signals_exit"] is True


def test_rebuild_unified_reloads_fresh_development_profiles_and_assembles(tmp_path, monkeypatch):
    """Verify `_rebuild_unified` reloads `_public_profiles` after `development.profile(...)`."""
    from ignition import development
    from ignition.cli import publishing as publishing_mod, rebuild as rebuild_mod
    from ignition.cli.preparation import Host
    from ignition.planning import Gpu
    from ignition.preparation import core_snapshot

    GIB = 1 << 30
    recipe = Recipe(
        name="dummy_uni",
        served_model_name="dummy_uni",
        prepare=lambda *a, **kw: None,
        rebuild=lambda *a, **kw: None,
        usage=lambda _p: (),
        checkpoints=(Checkpoint("dummy_uni", "org/model", "rev", "Arch", 4 * GIB, 4 * GIB),),
        context=4096,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=8, prefill_chunk=512),
        ranks={},
    )

    class _FakeMetaImporter:
        def __init__(self, tp):
            self.tensor_parallel = tp
            self.model_identity = "org/model"
            self.deployment_id = f"gb10-tp{tp}"
            self.architecture = (12, 1)
            self.publisher = {"license_name": "apache-2.0", "license_link": ""}
            self.preparation = {
                "version": 1,
                "recipe": "dummy_uni",
                "checkpoint_repository": "org/model",
                "checkpoint_revision": "rev",
                "local_checkpoint": False,
                "parameters": [],
            }
            self.serving_contract = {"served_names": ["dummy_uni"], "max_sequence_tokens": 4096}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    dev_profile_created = {"created": False}
    observed: dict = {"children": []}

    def fake_public_profiles(_args, _cfg):
        if dev_profile_created["created"]:
            return [{"namespace": "local-development", "public_key": "fresh-dev-key"}]
        return [{"namespace": "official", "public_key": "official-key"}]

    def fake_dev_profile(_cfg, _pub):
        dev_profile_created["created"] = True

    def fake_runner(cmd, *, label):
        observed["children"].append((label, list(cmd)))
        dest_idx = cmd.index("--_export-destination") + 1
        Path(cmd[dest_idx]).mkdir(parents=True, exist_ok=True)

    def fake_assemble(child_dirs, combined_dir, *, publisher, profiles, accepted, target_accepted, fail_on_divergence):
        observed["assemble_profiles"] = list(profiles)
        observed["assemble_children"] = len(child_dirs)
        Path(combined_dir).mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(payloads=2)

    def fake_install(combined_dir, cache, *, profiles, form, adopt_source):
        observed["install_profiles"] = list(profiles)
        return SimpleNamespace(entry_path=cache / "installed-entry")

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{(tmp_path / "cache").as_posix()}"\n'
        f'export_staging = "{(tmp_path / "staging").as_posix()}"\n'
    )
    gpus = tuple(
        Gpu(index=i, name="NVIDIA GB10", uuid=f"GPU-{i}", total_bytes=128 * GIB, free_bytes=100 * GIB, capability=(12, 1))
        for i in range(4)
    )
    monkeypatch.setattr(
        rebuild_mod.PreparedWeightImporter,
        "open",
        classmethod(lambda cls, *a, **kw: _FakeMetaImporter(kw["tensor_parallel"])),
    )
    monkeypatch.setattr(rebuild_mod, "current_recipes", lambda: (recipe,))
    monkeypatch.setattr(rebuild_mod, "_rebuild_publisher", lambda cfg, a, imp: SimpleNamespace(namespace="local-development", development=True))
    monkeypatch.setattr(rebuild_mod, "_public_profiles", fake_public_profiles)
    monkeypatch.setattr(publishing_mod, "_public_profiles", fake_public_profiles)
    monkeypatch.setattr(development, "profile", fake_dev_profile)
    monkeypatch.setattr(rebuild_mod.Host, "discover", classmethod(lambda cls: Host(gpus=gpus, restriction=None)))
    monkeypatch.setattr(core_snapshot, "payload_assemble_lcm", fake_assemble)
    monkeypatch.setattr(core_snapshot, "payload_convert_cache", fake_install)

    from ignition.parameters import OptionArity

    parser = _parser()
    raw = ["rebuild", "fake-core", "--config", str(cfg_path), "--tp", "2,4"]
    args = parser.parse_args(raw)
    args._raw_argv = raw
    args._option_arities = {"--config": OptionArity(1, 1), "--tp": OptionArity(1, 1)}

    assert _rebuild_unified(args, (2, 4), runner=fake_runner) == 0
    assert [label for label, _ in observed["children"]] == ["tp4", "tp2"]
    assert observed["assemble_children"] == 2
    assert observed["assemble_profiles"] == [{"namespace": "local-development", "public_key": "fresh-dev-key"}]
    assert observed["install_profiles"] == [{"namespace": "local-development", "public_key": "fresh-dev-key"}]


_PEER_TEST_STATE: dict = {}


def _peer_prepared_test_prepare(snapshot, config, *, rank, group, progress=None):
    _PEER_TEST_STATE["rank"] = rank
    _PEER_TEST_STATE["is_remote_importer"] = isinstance(snapshot, RemotePreparedWeightImporter)
    views = snapshot.load_views(rank=rank, device="cpu", preserve_aliases=True)
    _PEER_TEST_STATE["w_a"] = views["w.a"].clone()
    _PEER_TEST_STATE["w_b"] = views["w.b"].clone()
    _PEER_TEST_STATE["asset"] = snapshot.read_asset("tokenizer")
    _PEER_TEST_STATE["engram_vocab"] = snapshot.engram_manifest()["compressed_vocabulary"]
    return SimpleNamespace(memory_report={}, manifest=lambda: None, close=lambda: None)


def test_serve_peer_streams_prepared_core_source_over_auth_channel(tmp_path, monkeypatch):
    import signal
    import torch.distributed as dist

    from ignition.preparation import checkpoint_source, host_ranks
    from ignition.preparation.bootstrap import BasePreparationConfig

    _PEER_TEST_STATE.clear()
    importer, r1_t0, r1_t1, tok_bytes = _make_fake_importer()
    key = b"k" * 32
    session_key = b"s" * 32
    identity = "peer-prepared-source-test"
    def _tcp_pair():
        srv = socket.create_server(("127.0.0.1", 0))
        try:
            client = socket.create_connection(("127.0.0.1", srv.getsockname()[1]))
            accepted, _ = srv.accept()
            return accepted, client
        finally:
            srv.close()

    root_sock, peer_sock = _tcp_pair()
    exec_root, exec_peer = _tcp_pair()
    root_auth = host_ranks.AuthChannel(root_sock, session_key, server=True)
    peer_auth = host_ranks.AuthChannel(peer_sock, session_key, server=False)
    root_errors = []
    root_report = {}

    monkeypatch.setattr(checkpoint_source, "token", lambda _path: key)
    monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *a, **kw: None)
    monkeypatch.setattr(host_ranks, "_use_interface", lambda *a: None)
    monkeypatch.setattr(host_ranks, "is_prepared_object_module", lambda mod: mod == __name__ or mod.startswith("ignition."))
    monkeypatch.setattr(dist, "TCPStore", lambda *a, **kw: None)
    monkeypatch.setattr(dist, "init_process_group", lambda *a, **kw: None)
    monkeypatch.setattr(dist, "destroy_process_group", lambda: None)

    def run_root():
        try:
            peer_meta = _peer_metadata_subset(importer._metadata, rank=1)
            host_ranks.send_json(root_auth, {
                "cmd": "prepared-core-source",
                "metadata": peer_meta,
                "engram_manifest": _peer_engram_manifest_subset(importer.engram_manifest()),
            })
            reader = PreparedSourceServer(importer, root_auth.sock, key, rank=1, identity=identity)
            reader.thread.start()
            reader.wait_ready()
            host_ranks.send_assignment(root_auth, {
                "store": ("127.0.0.1", 12345),
                "config": BasePreparationConfig(kernel_cache=tmp_path),
                "prepare": _peer_prepared_test_prepare,
                "exporting": False,
                "export_options": None,
            })
            reader.join()
            root_report.update(host_ranks.receive_json(root_auth))
            host_ranks.send_json(root_auth, {"cmd": "close"})
            root_report["exit_msg"] = host_ranks.receive_json(root_auth)
        except BaseException as exc:  # noqa: BLE001
            root_errors.append(exc)
            try:
                root_sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    root_thread = threading.Thread(target=run_root, daemon=True)
    root_thread.start()
    previous = signal.getsignal(signal.SIGINT)
    try:
        host_ranks.serve_peer(
            peer_auth,
            exec_peer,
            1,
            2,
            hub_cache=tmp_path,
            export_staging=tmp_path,
            core_cache=tmp_path,
            kernel_cache=tmp_path,
            identity=identity,
        )
        root_thread.join(timeout=10)
        assert not root_thread.is_alive()
        assert not root_errors, f"root failed: {root_errors!r}"
        assert "report" in root_report
        assert root_report["exit_msg"] == {"exit": 0}
        assert root_report["report"]["checkpoint_source"]["payload_bytes"] == 128
        assert root_report["report"]["checkpoint_source"]["metadata_bytes"] == len(tok_bytes)
        assert _PEER_TEST_STATE["rank"] == 1
        assert _PEER_TEST_STATE["is_remote_importer"] is True
        assert torch.equal(_PEER_TEST_STATE["w_a"], r1_t0)
        assert torch.equal(_PEER_TEST_STATE["w_b"], r1_t1)
        assert _PEER_TEST_STATE["asset"] == tok_bytes
        assert _PEER_TEST_STATE["engram_vocab"] == 8
    finally:
        signal.signal(signal.SIGINT, previous)
        root_sock.close()
        peer_sock.close()
        exec_root.close()
        exec_peer.close()


def test_rebuild_cli_parses_max_concurrency_tp_schedule_and_rejects_without_tp(tmp_path, monkeypatch):
    """Verify `--max-concurrency TP:N,...` parses on `ignition rebuild` and requires `--tp`."""
    from ignition.cli import _parse_rebuild_args, rebuild as rebuild_mod
    from ignition.cli.preparation import Host
    from ignition.planning import Gpu
    from ignition.preparation import core_snapshot

    GIB = 1 << 30
    recipe = Recipe(
        name="dummy_sched",
        served_model_name="dummy_sched",
        prepare=lambda *a, **kw: None,
        rebuild=lambda *a, **kw: None,
        usage=lambda _p: (),
        checkpoints=(Checkpoint("dummy_sched", "org/model", "rev", "Arch", 4 * GIB, 4 * GIB),),
        context=4096,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=8, max_concurrency_limit=64, prefill_chunk=512),
        ranks={},
    )

    class _FakeMetaImporter:
        def __init__(self, tp=None):
            self.tensor_parallel = int(tp or 2)
            self.model_identity = "org/model"
            self.deployment_id = f"gb10-tp{self.tensor_parallel}"
            self.architecture = (12, 1)
            self.publisher = {"license_name": "apache-2.0", "license_link": ""}
            self.preparation = {
                "version": 1,
                "recipe": "dummy_sched",
                "checkpoint_repository": "org/model",
                "checkpoint_revision": "rev",
                "local_checkpoint": False,
                "parameters": [{"key": "max_concurrency", "scope": "deployment", "value": 8}],
            }
            self.serving_contract = {"served_names": ["dummy_sched"], "max_sequence_tokens": 4096}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

        def preparation_parameters(self):
            return {"max_concurrency": 8}

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{(tmp_path / "cache").as_posix()}"\n'
        f'export_staging = "{(tmp_path / "staging").as_posix()}"\n'
    )
    gpus = tuple(
        Gpu(index=i, name="NVIDIA GB10", uuid=f"GPU-{i}", total_bytes=128 * GIB, free_bytes=100 * GIB, capability=(12, 1))
        for i in range(4)
    )
    monkeypatch.setattr(
        rebuild_mod.PreparedWeightImporter,
        "open",
        classmethod(lambda cls, *a, **kw: _FakeMetaImporter(kw.get("tensor_parallel"))),
    )
    monkeypatch.setattr(rebuild_mod, "current_recipes", lambda: (recipe,))
    monkeypatch.setattr(rebuild_mod, "_rebuild_publisher", lambda cfg, a, imp: SimpleNamespace(namespace="dev", development=False))
    monkeypatch.setattr(rebuild_mod.Host, "discover", classmethod(lambda cls: Host(gpus=gpus, restriction=None)))
    monkeypatch.setattr(
        core_snapshot,
        "payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: (Path(combined_dir).mkdir(parents=True, exist_ok=True) or SimpleNamespace(payloads=1)),
    )
    monkeypatch.setattr(
        core_snapshot,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    # 1. Multi-TP schedule parses through full two-stage CLI parser and dispatches per-TP overrides.
    tokens = [
        "rebuild", "fake-core",
        "--config", str(cfg_path),
        "--tp", "2,4",
        "--max-concurrency", "2:16,4:32",
    ]
    args = _parse_rebuild_args(tokens, recipes=(recipe,), prog="ignition")
    assert args.max_concurrency == "2:16,4:32"
    seen_children: list[tuple[str, list[str]]] = []

    def fake_runner(cmd, *, label):
        seen_children.append((label, list(cmd)))
        dest_idx = cmd.index("--_export-destination") + 1
        Path(cmd[dest_idx]).mkdir(parents=True, exist_ok=True)

    assert _rebuild_unified(args, (2, 4), runner=fake_runner) == 0
    mc_by_label = {
        label: cmd[cmd.index("--max-concurrency") + 1]
        for label, cmd in seen_children
    }
    assert mc_by_label == {"tp4": "32", "tp2": "16"}

    # 2. Single-element --tp 2 with --max-concurrency 2:16 parses and resolves to 16 via ParameterGroup.
    from ignition.parameters import ParameterContext

    single_args = _parse_rebuild_args(
        ["rebuild", "fake-core", "--config", str(cfg_path), "--tp", "2", "--max-concurrency", "2:16"],
        recipes=(recipe,),
        prog="ignition",
    )
    assert single_args.max_concurrency == "2:16"
    param_ctx = ParameterContext(
        recipe=recipe,
        checkpoint=recipe.checkpoints[0],
        root=recipe.parameters,
        defaults=recipe.parameters,
        world_size=2,
        tp_sizes=(2,),
        command="rebuild",
    )
    resolved_direct = recipe.parameters.resolve(
        single_args, Configuration.load(cfg_path), recipe.checkpoints[0].alias, param_ctx,
    )
    assert resolved_direct.max_concurrency == 16

    # 3. Per-TP --max-concurrency 2:16 without --tp must be rejected.
    no_tp_args = _parse_rebuild_args(
        ["rebuild", "fake-core", "--config", str(cfg_path), "--max-concurrency", "2:16"],
        recipes=(recipe,),
        prog="ignition",
    )
    with pytest.raises(UsageError, match="--tp"):
        cli_rebuild(no_tp_args)

    # 4. Invalid --tp 0,4 must fail with a --tp error rather than a --tensor-parallel prescan error.
    bad_tp_args = _parse_rebuild_args(
        ["rebuild", "fake-core", "--config", str(cfg_path), "--tp", "0,4"],
        recipes=(recipe,),
        prog="ignition",
    )
    with pytest.raises(UsageError, match="--tp"):
        cli_rebuild(bad_tp_args)


def test_rebuild_unified_respects_cli_compile_workers_and_multihost_session(tmp_path, monkeypatch):
    """Verify `_rebuild_unified` honors CLI `--compile-workers` for `--tuning-gpus` and runs multi-host sessions."""
    from ignition.cli import _parse_rebuild_args, rebuild as rebuild_mod
    from ignition.cli.preparation import Host
    from ignition.planning import Gpu
    from ignition.preparation import core_snapshot

    GIB = 1 << 30
    recipe = Recipe(
        name="dummy_cw",
        served_model_name="dummy_cw",
        prepare=lambda *a, **kw: None,
        rebuild=lambda *a, **kw: None,
        usage=lambda _p: (),
        checkpoints=(Checkpoint("dummy_cw", "org/model", "rev", "Arch", 4 * GIB, 4 * GIB),),
        context=4096,
        page_tokens=64,
        parameters=RecipeParameters(max_concurrency=8, prefill_chunk=512),
        ranks={},
    )

    class _FakeMetaImporter:
        def __init__(self, tp=None):
            self.tensor_parallel = int(tp or 2)
            self.model_identity = "org/model"
            self.deployment_id = f"gb10-tp{self.tensor_parallel}"
            self.architecture = (12, 1)
            self.publisher = {"license_name": "apache-2.0", "license_link": ""}
            self.preparation = {
                "version": 1,
                "recipe": "dummy_cw",
                "checkpoint_repository": "org/model",
                "checkpoint_revision": "rev",
                "local_checkpoint": False,
                "parameters": [],
            }
            self.serving_contract = {"served_names": ["dummy_cw"], "max_sequence_tokens": 4096}

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return None

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[paths]\ncore_cache = "{(tmp_path / "cache").as_posix()}"\n'
        f'export_staging = "{(tmp_path / "staging").as_posix()}"\n'
    )
    gpus = tuple(
        Gpu(index=i, name="NVIDIA GB10", uuid=f"GPU-{i}", total_bytes=128 * GIB, free_bytes=100 * GIB, capability=(12, 1))
        for i in range(4)
    )
    monkeypatch.setattr(
        rebuild_mod.PreparedWeightImporter,
        "open",
        classmethod(lambda cls, *a, **kw: _FakeMetaImporter(kw.get("tensor_parallel"))),
    )
    monkeypatch.setattr(rebuild_mod, "current_recipes", lambda: (recipe,))
    monkeypatch.setattr(rebuild_mod, "_rebuild_publisher", lambda cfg, a, imp: SimpleNamespace(namespace="dev", development=False))
    monkeypatch.setattr(rebuild_mod.Host, "discover", classmethod(lambda cls: Host(gpus=gpus, restriction=None)))
    monkeypatch.setattr(
        core_snapshot,
        "payload_assemble_lcm",
        lambda child_dirs, combined_dir, **kw: (Path(combined_dir).mkdir(parents=True, exist_ok=True) or SimpleNamespace(payloads=1)),
    )
    monkeypatch.setattr(
        core_snapshot,
        "payload_convert_cache",
        lambda combined_dir, cache, **kw: SimpleNamespace(entry_path=cache / "installed"),
    )

    # 1. Single-host --tp 1,2 --tuning-gpus 0,1,2,3 --compile-workers 2 caps tuning pool to 2 GPUs.
    sh_args = _parse_rebuild_args(
        [
            "rebuild", "fake-core",
            "--config", str(cfg_path),
            "--tp", "1,2",
            "--gpus", "0,1",
            "--tuning-gpus", "0,1,2,3",
            "--compile-workers", "2",
        ],
        recipes=(recipe,),
        prog="ignition",
    )
    sh_children: dict[str, list[str]] = {}

    def sh_runner(cmd, *, label):
        sh_children[label] = list(cmd)
        dest_idx = cmd.index("--_export-destination") + 1
        Path(cmd[dest_idx]).mkdir(parents=True, exist_ok=True)

    assert _rebuild_unified(sh_args, (1, 2), runner=sh_runner) == 0
    # tp2 serving GPUs are already 0,1 (equal to the 2-worker capped pool), so --tuning-gpus is omitted;
    # tp1 serving GPU is 0, so --tuning-gpus is capped to 0,1 instead of forwarding 0,1,2,3.
    assert "--tuning-gpus" not in sh_children["tp2"]
    assert sh_children["tp1"][sh_children["tp1"].index("--tuning-gpus") + 1] == "0,1"

    # 1b. Default config (preparation.compile_workers=0 sentinel, no CLI --compile-workers) must NOT strip --tuning-gpus.
    default_args = _parse_rebuild_args(
        [
            "rebuild", "fake-core",
            "--config", str(cfg_path),
            "--tp", "1,2",
            "--tuning-gpus", "0,1,2,3",
        ],
        recipes=(recipe,),
        prog="ignition",
    )
    default_children: dict[str, list[str]] = {}

    def default_runner(cmd, *, label):
        default_children[label] = list(cmd)
        dest_idx = cmd.index("--_export-destination") + 1
        Path(cmd[dest_idx]).mkdir(parents=True, exist_ok=True)

    assert _rebuild_unified(default_args, (1, 2), runner=default_runner) == 0
    # Automatic children select ranks only after reading their source architecture.
    assert all("--gpus" not in cmd for cmd in default_children.values())
    assert default_children["tp2"][default_children["tp2"].index("--tuning-gpus") + 1] == "0,1,2,3"
    assert default_children["tp1"][default_children["tp1"].index("--tuning-gpus") + 1] == "0,1,2,3"

    # 1c. Explicit --compile-workers 0 must be rejected upfront.
    bad_cw_args = _parse_rebuild_args(
        [
            "rebuild", "fake-core",
            "--config", str(cfg_path),
            "--tp", "1,2",
            "--tuning-gpus", "0,1,2,3",
            "--compile-workers", "0",
        ],
        recipes=(recipe,),
        prog="ignition",
    )
    with pytest.raises(UsageError, match="--compile-workers"):
        _rebuild_unified(bad_cw_args, (1, 2), runner=default_runner)

    # 2. Multi-host --tp 1,2 strips multi-host flags on tp1 and binds rendezvous on tp2.
    from ignition.preparation import host_ranks

    monkeypatch.setattr(host_ranks, "source_identity", lambda: "test-source-id")
    monkeypatch.setattr(host_ranks, "local_topology", lambda g: {"host": "h0", "boot_id": "b0"})
    session_events: list = []

    class _FakeSession:
        def __init__(self, rendezvous, ranks, **kw):
            session_events.append(("init", rendezvous, ranks))

        def accept(self, report=None):
            session_events.append(("accept",))

        def run_child(self, world, rendezvous, *, label, root_runner, cancel_root=None):
            session_events.append(("run_child", label, world, rendezvous))
            root_runner()

        def finish(self):
            session_events.append(("finish",))

        def abort(self):
            session_events.append(("abort",))

    mh_args = _parse_rebuild_args(
        [
            "rebuild", "fake-core",
            "--config", str(cfg_path),
            "--tp", "1,2",
            "--ranks", "2",
            "--rendezvous", "127.0.0.1:29783",
            "--roce-ring",
            "--transfer-streams", "4",
            "--gpus", "1",
        ],
        recipes=(recipe,),
        prog="ignition",
    )
    mh_children: dict[str, list[str]] = {}

    def mh_runner(cmd, *, label):
        mh_children[label] = list(cmd)
        dest_idx = cmd.index("--_export-destination") + 1
        Path(cmd[dest_idx]).mkdir(parents=True, exist_ok=True)

    assert _rebuild_unified(mh_args, (1, 2), runner=mh_runner, session_factory=_FakeSession) == 0
    assert ("accept",) in session_events
    assert ("finish",) in session_events
    assert ("abort",) not in session_events
    run_child_events = [e for e in session_events if e[0] == "run_child"]
    assert len(run_child_events) == 1
    assert run_child_events[0][1] == "tp2"
    assert run_child_events[0][2] == 2
    # tp2 keeps multi-host flags with child rendezvous; tp1 strips them and uses local GPU index 1.
    assert "--ranks" in mh_children["tp2"]
    assert mh_children["tp2"][mh_children["tp2"].index("--ranks") + 1] == "2"
    assert "--roce-ring" in mh_children["tp2"]
    for stripped in ("--ranks", "--rendezvous", "--roce-ring", "--transfer-streams"):
        assert stripped not in mh_children["tp1"]
    assert mh_children["tp1"][mh_children["tp1"].index("--gpus") + 1] == "1"


def test_multi_host_rebuild_rejects_compile_gpus(tmp_path):
    """Multi-host `ignition rebuild` (--ranks > 1) must fail closed on `--compile-gpus`."""
    from ignition.cli import _parser
    from ignition.cli.rebuild import _rebuild_unified, rebuild as rebuild_cmd
    from ignition.errors import UsageError

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(f'[paths]\ncore_cache = "{tmp_path / "cache"}"\n')

    parser = _parser(recipes=(), prog="ignition")
    single_args = parser.parse_args(
        [
            "rebuild", "fake-core",
            "--config", str(cfg_path),
            "--ranks", "2",
            "--rendezvous", "127.0.0.1:29783",
            "--compile-gpus", "0,1",
        ]
    )
    assert single_args.compile_gpus == "0,1"
    with pytest.raises(UsageError, match="--compile-gpus applies to local preparation"):
        rebuild_cmd(single_args)

    unified_args = parser.parse_args(
        [
            "rebuild", "fake-core",
            "--config", str(cfg_path),
            "--tp", "1,2",
            "--ranks", "2",
            "--rendezvous", "127.0.0.1:29783",
            "--compile-gpus", "0,1",
        ]
    )
    with pytest.raises(UsageError, match="--compile-gpus applies to local preparation"):
        rebuild_cmd(unified_args)
    with pytest.raises(UsageError, match="--compile-gpus applies to local preparation"):
        _rebuild_unified(unified_args, (1, 2))

    tuning_args = parser.parse_args(
        [
            "rebuild", "fake-core",
            "--config", str(cfg_path),
            "--tp", "1,2",
            "--ranks", "2",
            "--rendezvous", "127.0.0.1:29783",
            "--tuning-gpus", "0,1",
        ]
    )
    with pytest.raises(UsageError, match="--tuning-gpus applies to local preparation"):
        _rebuild_unified(tuning_args, (1, 2))


def test_host_rendezvous_rebuild_forwards_worker_sm_count(monkeypatch):
    """HostRendezvous.rebuild forwards core_storage.worker_sm_count to peers."""
    import threading
    import torch.distributed as dist
    from ignition.preparation import host_ranks, prepared_source

    importer, _, _, _ = _make_fake_importer()
    sent_assignments: list[dict] = []

    class _FakeServer:
        def __init__(self, *args, **kwargs):
            self.thread = threading.Thread(target=lambda: None)

        def wait_ready(self):
            return None

        def join(self):
            return None

    class _FakeStore:
        def __init__(self, *args, **kwargs):
            self.port = 29991

    class _FakeModel:
        memory_report = {"rank": 0}

        def manifest(self):
            return {}

        def export_manifest(self):
            return {}

    def _run_case(core_storage):
        sent_assignments.clear()
        rendezvous = object.__new__(host_ranks.HostRendezvous)
        rendezvous.world = 2
        rendezvous.address = ("127.0.0.1", 29783)
        rendezvous.identity = "id-sha"
        rendezvous._key = b"k" * 32
        rendezvous.stopping = threading.Event()
        rendezvous.peers = {
            1: SimpleNamespace(control=SimpleNamespace(settimeout=lambda _timeout: None), executor=None)
        }
        rendezvous.store = None
        rendezvous._export_stage_lock = threading.Lock()
        rendezvous._active_export_stage = [None]

        monkeypatch.setattr(host_ranks, "_watch_until_closed", lambda *a, **k: None)
        monkeypatch.setattr(host_ranks, "_use_interface", lambda *a, **k: None)
        monkeypatch.setattr(host_ranks.HostRendezvous, "_admit_fabric", lambda *a, **k: None)
        monkeypatch.setattr(host_ranks, "send_json", lambda *a, **k: None)
        monkeypatch.setattr(host_ranks, "send_assignment", lambda _ctrl, payload: sent_assignments.append(payload))
        monkeypatch.setattr(host_ranks, "receive_json", lambda _ctrl: {"report": {"rank": 1}})
        monkeypatch.setattr(prepared_source, "PreparedSourceServer", _FakeServer)
        monkeypatch.setattr(dist, "is_initialized", lambda: False)
        monkeypatch.setattr(dist, "TCPStore", _FakeStore)
        monkeypatch.setattr(dist, "init_process_group", lambda *a, **k: None)

        def _fake_rebuild_rank(_imp, _cfg, *, rank, group, progress=None, core_storage=None):
            assert rank == 0
            return _FakeModel()

        group = rendezvous.rebuild(
            importer,
            SimpleNamespace(retain_graphs=False),
            _fake_rebuild_rank,
            core_storage=core_storage,
        )
        assert group is not None
        assert len(sent_assignments) == 1
        return sent_assignments[0]

    assigned_with_sm = _run_case(SimpleNamespace(worker_sm_count=4))
    assert assigned_with_sm["worker_sm_count"] == 4
    assert assigned_with_sm["exporting"] is True

    assigned_no_storage = _run_case(None)
    assert assigned_no_storage["worker_sm_count"] == 0
    assert assigned_no_storage["exporting"] is False


def _open_fabric_remote_importer(streams: int = 2):
    """Connect a RemotePreparedWeightImporter over real loopback socketpair fabric streams."""
    from ignition.preparation.checkpoint_source import _json, authenticate

    importer, _, _, _ = _make_fake_importer()
    key = b"k" * 32
    identity = "test-fabric-teardown-sha"
    peer_meta = _peer_metadata_subset(importer._metadata, rank=1)
    catalog = {
        "kind": "prepared-core",
        "core_id": importer.core_id,
        "deployment_id": importer.deployment_id,
        "tensor_parallel": importer.tensor_parallel,
        "rank": 1,
    }
    ctrl_srv, ctrl_cli = socket.socketpair()
    stream_pairs = [socket.socketpair() for _ in range(streams)]
    srv_channels = [None] * streams
    srv_errors: list[BaseException] = []

    def _serve_control():
        try:
            ch, _ = authenticate(ctrl_srv, key, rank=1, identity=identity, catalog=catalog)
            ch.send("catalog", _json(catalog), transport={"streams": streams})
            msg, _ = ch.receive("ready")
            assert msg["kind"] == "ready"
            ch.send("ready")
        except BaseException as exc:
            srv_errors.append(exc)

    def _serve_stream(idx: int):
        try:
            ch, _ = authenticate(stream_pairs[idx][0], key, rank=1, identity=identity, catalog=catalog)
            ch.send("catalog", _json(catalog))
            msg, _ = ch.receive("ready")
            assert msg["kind"] == "ready"
            ch.send("ready")
            stream_pairs[idx][0].settimeout(None)
            srv_channels[idx] = ch
        except BaseException as exc:
            srv_errors.append(exc)

    class _PairFabric:
        def __init__(self, sockets):
            self.streams = len(sockets)
            self._sockets = sockets

        def connect(self, index: int):
            return self._sockets[index]

    threads = [threading.Thread(target=_serve_control, daemon=True)] + [
        threading.Thread(target=_serve_stream, args=(i,), daemon=True) for i in range(streams)
    ]
    for t in threads:
        t.start()
    remote = RemotePreparedWeightImporter(
        ctrl_cli,
        key,
        rank=1,
        identity=identity,
        metadata=peer_meta,
        fabric=_PairFabric([pair[1] for pair in stream_pairs]),
    )
    for t in threads:
        t.join(timeout=5.0)
        assert not t.is_alive()
    assert not srv_errors, srv_errors
    return remote, ctrl_srv, ctrl_cli, stream_pairs, srv_channels


def test_remote_prepared_importer_close_transport_unblocks_stalled_fabric_worker():
    from concurrent.futures import thread as cf_thread
    import time

    remote, ctrl_srv, ctrl_cli, stream_pairs, srv_channels = _open_fabric_remote_importer(streams=2)
    peer_read_entered = threading.Event()
    worker_done = threading.Event()
    worker_error: list[BaseException] = []
    fabric_socks = list(remote.fabric_connections)
    pool_threads = list(remote._pool._threads)
    try:
        # Pool threads must be daemon threads outside ThreadPoolExecutor's atexit registry.
        assert all(t.daemon for t in pool_threads)
        assert all(t not in cf_thread._threads_queues for t in pool_threads)
        assert all(s.gettimeout() is None for s in fabric_socks)

        def _stall_peer():
            # Receive the read_span request on whichever stream receives it, then stall forever.
            for ch in srv_channels:
                ch.connection.settimeout(0.05)
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                for ch in srv_channels:
                    try:
                        msg, _ = ch.receive("read_span")
                        if msg["kind"] == "read_span":
                            peer_read_entered.set()
                            return
                    except TimeoutError:
                        continue
                    except OSError:
                        return

        peer_thread = threading.Thread(target=_stall_peer, daemon=True)
        peer_thread.start()

        def _blocked_fetch():
            try:
                remote._fetch_span_chunk(0, 0, 64)
            except BaseException as exc:
                worker_error.append(exc)
            finally:
                worker_done.set()

        fut = remote._pool.submit(lambda _: _blocked_fetch(), None)
        assert peer_read_entered.wait(timeout=3.0), "peer never received read_span"

        # close_transport() must shut down fabric sockets before joining the worker pool.
        t0 = time.monotonic()
        remote.close_transport(timeout=2.0)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"close_transport hung for {elapsed:.2f}s"
        assert worker_done.wait(timeout=1.5)
        assert fut.done()
        assert worker_error and isinstance(worker_error[0], (OSError, ConnectionError, RuntimeError))
        assert all(not t.is_alive() for t in pool_threads)
        assert all(s.fileno() == -1 for s in fabric_socks)
        assert remote._pool is None
        assert remote.fabric_connections == []
        assert remote.channels is None
        assert remote.report()["transport"] == "fabric TCP"
        peer_thread.join(timeout=1.0)
    finally:
        remote.close()
        ctrl_srv.close()
        ctrl_cli.close()
        for s_srv, s_cli in stream_pairs:
            s_srv.close()
            s_cli.close()


@pytest.mark.parametrize(("stall_first",), [(False,), (True,)])
def test_remote_prepared_importer_fill_span_window_aborts_stalled_sibling_on_error(stall_first: bool):
    import time
    from ignition.preparation.checkpoint_source import BLOCK_BYTES

    remote, ctrl_srv, ctrl_cli, stream_pairs, srv_channels = _open_fabric_remote_importer(streams=2)
    fabric_socks = list(remote.fabric_connections)
    stalled_entered = threading.Event()
    try:
        # Decide deterministically by chunk offset (0 vs BLOCK_BYTES), not stream index, so
        # `stall_first=True` reliably puts futures[0] on the stalled chunk and futures[1] on the
        # failing chunk regardless of worker-to-stream scheduling.
        stall_offset = 0 if stall_first else BLOCK_BYTES

        def _serve_stream(channel):
            try:
                msg, _ = channel.receive("read_span")
            except OSError:
                return
            assert msg["kind"] == "read_span"
            if msg["read"]["offset"] == stall_offset:
                stalled_entered.set()
                # Intentionally never send a reply until the client shuts down the socket.
                try:
                    channel.connection.recv(1)
                except OSError:
                    pass
            else:
                if stall_first:
                    assert stalled_entered.wait(timeout=3.0), "stalled first chunk never entered recv"
                channel.send("data", b"\x00" * 16)

        t0_srv = threading.Thread(target=_serve_stream, args=(srv_channels[0],), daemon=True)
        t1_srv = threading.Thread(target=_serve_stream, args=(srv_channels[1],), daemon=True)
        t0_srv.start()
        t1_srv.start()

        buf = bytearray(BLOCK_BYTES * 2)
        started = time.monotonic()
        with pytest.raises(ConnectionError, match="truncated"):
            remote._fill_span_window(0, 0, len(buf), memoryview(buf))
        elapsed = time.monotonic() - started
        assert elapsed < 2.0, f"_fill_span_window hung for {elapsed:.2f}s waiting on stalled sibling"

        t_close = time.monotonic()
        remote.close_transport(timeout=2.0)
        assert time.monotonic() - t_close < 1.0
        assert all(s.fileno() == -1 for s in fabric_socks)
        t0_srv.join(timeout=1.0)
        t1_srv.join(timeout=1.0)
    finally:
        remote.close()
        ctrl_srv.close()
        ctrl_cli.close()
        for s_srv, s_cli in stream_pairs:
            s_srv.close()
            s_cli.close()


def test_remote_prepared_importer_close_transport_retains_fds_until_retry_drains():
    import errno
    import gc
    import os
    import time

    remote, ctrl_srv, ctrl_cli, stream_pairs, _ = _open_fabric_remote_importer(streams=2)
    srv_socks = [s_srv for s_srv, _ in stream_pairs]
    client_fds = [s.fileno() for s in remote.fabric_connections]
    pool_threads = list(remote._pool._threads)
    # Drop all external client-socket references so fds stay open only if `remote` retains them.
    del stream_pairs
    started = threading.Event()
    release = threading.Event()
    try:
        # Simulate a worker that ignores socket shutdown until explicitly released.
        remote._pool.submit(lambda _: (started.set(), release.wait(timeout=5.0)), None)
        assert started.wait(timeout=2.0)

        t0 = time.monotonic()
        remote.close_transport(timeout=0.05)
        elapsed = time.monotonic() - t0
        assert elapsed < 1.0, f"close_transport did not honor bounded timeout ({elapsed:.2f}s)"
        gc.collect()
        # Because the worker did not drain within timeout, remote retains its pool and socket
        # references so GC cannot prematurely close fds while the live worker still runs.
        assert remote._pool is not None
        assert len(remote.fabric_connections) == 2
        for fd in client_fds:
            os.fstat(fd)

        # Once the worker exits, a follow-up close_transport() finishes draining and closes fds.
        release.set()
        remote.close_transport(timeout=2.0)
        assert all(not t.is_alive() for t in pool_threads)
        assert remote._pool is None
        assert remote.fabric_connections == []
        assert remote.channels is None
        for fd in client_fds:
            with pytest.raises(OSError) as exc_info:
                os.fstat(fd)
            assert exc_info.value.errno == errno.EBADF
    finally:
        release.set()
        remote.close_transport(timeout=2.0)
        ctrl_srv.close()
        ctrl_cli.close()
        for s_srv in srv_socks:
            s_srv.close()


def test_daemon_worker_pool_repeated_cancel_preserves_exit_sentinels_and_wakes_waiters():
    from concurrent.futures import CancelledError, as_completed
    import time
    from ignition.preparation.prepared_source import _DaemonWorkerPool

    pool = _DaemonWorkerPool(max_workers=1, thread_name_prefix="test-daemon-pool")
    started = threading.Event()
    release = threading.Event()
    try:
        f_running = pool.submit(lambda _: (started.set(), release.wait(timeout=5.0)), None)
        assert started.wait(timeout=2.0)
        f_queued = pool.submit(lambda x: x, 42)

        waiter_result: list[str] = []

        def _wait_queued():
            for fut in as_completed([f_queued]):
                try:
                    fut.result()
                except CancelledError:
                    waiter_result.append("cancelled")

        waiter = threading.Thread(target=_wait_queued, daemon=True)
        waiter.start()
        time.sleep(0.02)

        # First shutdown times out while f_running is busy and cancels f_queued.
        assert pool.shutdown(wait=True, cancel_futures=True, timeout=0.05) is False
        waiter.join(timeout=2.0)
        assert not waiter.is_alive(), "as_completed() hung after pool.shutdown(cancel_futures=True)"
        assert waiter_result == ["cancelled"]

        # A second cancel_futures=True shutdown while f_running is still busy must preserve the
        # queued exit sentinel so the worker still exits cleanly once released.
        assert pool.shutdown(wait=True, cancel_futures=True, timeout=0.05) is False
        release.set()
        assert pool.shutdown(wait=True, cancel_futures=True, timeout=2.0) is True
        assert f_running.done()
        assert all(not t.is_alive() for t in pool._threads)
    finally:
        release.set()
        pool.shutdown(wait=True, cancel_futures=True, timeout=2.0)
