# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""HostRendezvous abort and CoreStorage.host_regions teardown on CLI failure paths."""

from contextlib import nullcontext
import sys
from types import SimpleNamespace

import pytest
import torch

from ignition.cli import rebuild, serve
from ignition.errors import CapacityError, PreparationError, UsageError
from ignition.preparation import core_snapshot, core_storage, host_ranks, module_images, rebuild_manifest, tuning_replicas


def _stub_gpu(index=0):
    return SimpleNamespace(
        index=index,
        name="NVIDIA GB10",
        capability=(12, 1),
        total_memory=128 << 30,
        free_memory=100 << 30,
        integrated=True,
    )


def _stub_configuration(tmp_path):
    cfg = SimpleNamespace(
        reserve_bytes=0,
        directory=lambda name: tmp_path / name,
        get=lambda key, override=None: SimpleNamespace(
            value=override if override is not None else (
                "127.0.0.1" if key == "server.host" else
                8000 if key == "server.port" else
                () if key == "server.allowed_origins" else
                0 if key in ("server.thinking_token_budget", "server.scheduler_checkpoint_extra_work_fraction") else
                None
            )
        ),
    )
    return cfg


def _stub_plan(world_size=2, *, speculation=None):
    return SimpleNamespace(
        world_size=world_size,
        worker_sm_count=0,
        gpus=tuple(_stub_gpu(i) for i in range(world_size)),
        parameters=SimpleNamespace(compiled_forwards=False),
        recipe=SimpleNamespace(b12x_environment={}),
        speculation=speculation,
        to_dict=lambda: {"world_size": world_size},
    )


class _StubRegion:
    def __init__(self, label, events, *, fail=False):
        self.label = label
        self.events = events
        self.fail = fail
        self.closed = False

    def close(self):
        self.events.append(f"region:{self.label}")
        if self.fail:
            raise OSError(f"close error on {self.label}")
        self.closed = True


class _StubStorage:
    def __init__(self, events, *, fail_first_region=False, exit_error=None):
        self.events = events
        self.exit_error = exit_error
        self.host_regions = [
            _StubRegion("r0", events, fail=fail_first_region),
            _StubRegion("r1", events),
        ]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None and self.exit_error is not None:
            raise self.exit_error
        return False


class _StubRecorder:
    def __init__(self, *, exit_error=None):
        self.exit_error = exit_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None and self.exit_error is not None:
            raise self.exit_error
        return False


class _StubPrepared:
    def __init__(self, events, *, export_error=None, start_server_error=None, undrained=False):
        self.events = events
        self.export_error = export_error
        self.start_server_error = start_server_error
        self.closed = False
        self._startup_undrained = undrained
        self.signatures = {}
        self.memory_report = {"ranks": ()}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self.close()
        except BaseException:
            if exc_val is None:
                raise
        return False

    def close(self, *, after_export=False):
        self.events.append("prepared:close")
        if self._startup_undrained:
            raise RuntimeError("native startup could not confirm stream drain")
        self.closed = True

    def start_server(self, *, bind, options):
        self.events.append("prepared:start_server")
        if self.start_server_error is not None:
            raise self.start_server_error
        return SimpleNamespace(address=bind, wait=lambda _ms: False)

    def export(self, *args, **kwargs):
        self.events.append("prepared:export")
        if self.export_error is not None:
            raise self.export_error
        return SimpleNamespace(entry_path="/tmp/core")


def _stub_export_hosts_args(tmp_path):
    return SimpleNamespace(
        ranks=2,
        rendezvous="127.0.0.1:29600",
        verbose=False,
        config=tmp_path / "config.toml",
        model="example-model",
        gpus="0",
        lcm_shards=None,
        checkpoint_token_file=None,
        rendezvous_fd=None,
    )


@pytest.mark.parametrize("fail_stage", ["plan", "preflight", "prepare"])
def test_export_hosts_aborts_rendezvous_on_pre_handoff_failure(monkeypatch, tmp_path, fail_stage):
    events = []

    class StubRendezvous:
        def __init__(self, *args, **kwargs):
            events.append("rendezvous:init")

        def accept(self, *, report=None):
            events.append("rendezvous:accept")
            return ({"index": 0}, {"index": 1})

        def abort(self):
            events.append("rendezvous:abort")

    model = SimpleNamespace(
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        snapshot=lambda cache: tmp_path / "snap",
        recipe=SimpleNamespace(
            b12x_environment={},
            prepare=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("prepare boom")),
        ),
    )

    monkeypatch.setattr(serve, "_check_host_shape", lambda args: None)
    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(serve, "_select_local_rank_gpu", lambda gpus, arg: gpus[0])
    monkeypatch.setattr(host_ranks, "HostRendezvous", StubRendezvous)
    monkeypatch.setattr(host_ranks, "local_topology", lambda gpu: {"index": gpu.index})
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "topology_gpu", lambda topo, idx: _stub_gpu(idx))

    if fail_stage == "plan":
        monkeypatch.setattr(serve.planning, "plan", lambda *a, **kw: (_ for _ in ()).throw(CapacityError("oom")))
        expected = CapacityError
    else:
        monkeypatch.setattr(serve.planning, "plan", lambda *a, **kw: _stub_plan(2))
        monkeypatch.setattr(serve, "replace", lambda obj, **kw: obj)
        if fail_stage == "preflight":
            monkeypatch.setattr(
                serve, "_preflight_weight_reuse",
                lambda *a, **kw: (_ for _ in ()).throw(UsageError("bad reuse")),
            )
            expected = UsageError
        else:
            monkeypatch.setattr(serve, "_preflight_weight_reuse", lambda *a, **kw: None)
            monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: None)
            monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
            monkeypatch.setattr(module_images, "ModuleImages", lambda: nullcontext())
            monkeypatch.setattr(core_storage, "CoreStorage", lambda **kw: _StubStorage(events))
            expected = RuntimeError

    with pytest.raises(expected):
        serve._export_hosts(_stub_export_hosts_args(tmp_path))

    assert "rendezvous:abort" in events
    if fail_stage == "prepare":
        assert "region:r0" in events and "region:r1" in events


@pytest.mark.parametrize("undrained", [False, True])
def test_export_hosts_closes_host_regions_after_prepared_on_export_failure(monkeypatch, tmp_path, undrained):
    events = []
    prepared = _StubPrepared(events, export_error=RuntimeError("export boom"), undrained=undrained)

    class StubRendezvous:
        def __init__(self, *args, **kwargs):
            events.append("rendezvous:init")

        def accept(self, *, report=None):
            return ({"index": 0}, {"index": 1})

        def abort(self):
            events.append("rendezvous:abort")

    model = SimpleNamespace(
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        snapshot=lambda cache: tmp_path / "snap",
        recipe=SimpleNamespace(b12x_environment={}, prepare=lambda *a, **kw: prepared),
    )

    monkeypatch.setattr(serve, "_check_host_shape", lambda args: None)
    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(serve, "_select_local_rank_gpu", lambda gpus, arg: gpus[0])
    monkeypatch.setattr(host_ranks, "HostRendezvous", StubRendezvous)
    monkeypatch.setattr(host_ranks, "local_topology", lambda gpu: {"index": gpu.index})
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "topology_gpu", lambda topo, idx: _stub_gpu(idx))
    monkeypatch.setattr(serve.planning, "plan", lambda *a, **kw: _stub_plan(2))
    monkeypatch.setattr(serve, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(serve, "_preflight_weight_reuse", lambda *a, **kw: {"manifest": True})
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(module_images, "ModuleImages", lambda: nullcontext())
    monkeypatch.setattr(core_storage, "CoreStorage", lambda **kw: _StubStorage(events, fail_first_region=True))
    monkeypatch.setattr(serve, "_server_options", lambda *a, **kw: {"api_key": "k"})
    monkeypatch.setattr(serve, "_publisher", lambda *a, **kw: object())

    with pytest.raises(RuntimeError, match="export boom"):
        serve._export_hosts(_stub_export_hosts_args(tmp_path))

    # Rendezvous was handed off to prepared, so abort() is not called by _export_hosts.
    assert "rendezvous:abort" not in events
    if undrained:
        assert events == ["rendezvous:init", "prepared:export", "prepared:close"]
    else:
        assert events == ["rendezvous:init", "prepared:export", "prepared:close", "region:r0", "region:r1"]


def test_debug_serve_aborts_rendezvous_on_plan_failure(monkeypatch, tmp_path):
    events = []

    class StubRendezvous:
        def __init__(self, *args, **kwargs):
            events.append("rendezvous:init")

        def accept(self, *, report=None):
            events.append("rendezvous:accept")
            return ({"index": 0}, {"index": 1})

        def abort(self):
            events.append("rendezvous:abort")

    args = SimpleNamespace(
        ranks=2,
        rendezvous="127.0.0.1:29600",
        verbose=False,
        config=tmp_path / "config.toml",
        model="example-model",
        gpus="0",
        host="127.0.0.1",
        port=8000,
        prefix_cache_states=None,
        tuning_gpus=None,
        compile_gpus=None,
        checkpoint_token_file=None,
        direct=False,
        eager=False,
        graph_times=None,
    )
    model = SimpleNamespace(
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        recipe=SimpleNamespace(b12x_environment={}),
    )

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(Server=object()))
    monkeypatch.setattr(serve, "_check_host_shape", lambda a: None)
    monkeypatch.setattr(serve, "_address", lambda host, port: f"{host}:{port}")
    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(serve, "_select_local_rank_gpu", lambda gpus, arg: gpus[0])
    monkeypatch.setattr(host_ranks, "HostRendezvous", StubRendezvous)
    monkeypatch.setattr(host_ranks, "local_topology", lambda gpu: {"index": gpu.index})
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "topology_gpu", lambda topo, idx: _stub_gpu(idx))
    monkeypatch.setattr(serve.planning, "plan", lambda *a, **kw: (_ for _ in ()).throw(CapacityError("oom")))

    with pytest.raises(CapacityError, match="oom"):
        serve.debug_serve(args)

    assert events == ["rendezvous:init", "rendezvous:accept", "rendezvous:abort"]


@pytest.mark.parametrize("fail_site", ["packed_verification", "serve_prepared", "undrained"])
def test_debug_serve_closes_prepared_before_host_regions_on_failure(monkeypatch, tmp_path, fail_site):
    events = []
    undrained = fail_site == "undrained"
    prepared = _StubPrepared(
        events,
        start_server_error=RuntimeError("serve boom"),
        undrained=undrained,
    )
    spec = SimpleNamespace(packed_verification=True, draft_prefix_selection="cpu") if fail_site == "packed_verification" else None

    args = SimpleNamespace(
        ranks=1,
        rendezvous=None,
        verbose=False,
        config=tmp_path / "config.toml",
        model="example-model",
        gpus="0",
        host="127.0.0.1",
        port=8000,
        prefix_cache_states=None,
        tuning_gpus=None,
        compile_gpus=None,
        checkpoint_token_file=None,
        direct=False,
        eager=False,
        graph_times=None,
    )
    model = SimpleNamespace(
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        snapshot=lambda cache: tmp_path / "snap",
        recipe=SimpleNamespace(b12x_environment={}, prepare=object()),
    )

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(Server=object()))
    monkeypatch.setattr(serve, "_check_host_shape", lambda a: None)
    monkeypatch.setattr(serve, "_address", lambda host, port: f"{host}:{port}")
    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(serve.planning, "parse_gpus", lambda s: (0,))
    monkeypatch.setattr(serve.planning, "plan", lambda *a, **kw: _stub_plan(1, speculation=spec))
    monkeypatch.setattr(serve, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(serve, "tuning_devices", lambda plan, *a: plan)
    monkeypatch.setattr(serve, "compile_devices", lambda plan, *a: plan)
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(core_storage, "CoreStorage", lambda **kw: _StubStorage(events))
    monkeypatch.setattr(tuning_replicas, "prepare_recipe", lambda *a, **kw: prepared)
    monkeypatch.setattr(serve, "_debug_serve_options", lambda *a, **kw: {"served_names": (), "model_id": "m"})
    monkeypatch.setattr(serve, "_diagnostic_options", lambda p, opts: {**opts, "pages": 0, "snapshots": 0})

    expected = UsageError if fail_site == "packed_verification" else RuntimeError
    with pytest.raises(expected):
        serve.debug_serve(args)

    if fail_site == "packed_verification":
        assert events == ["prepared:close", "region:r0", "region:r1"]
    elif undrained:
        assert events == ["prepared:start_server", "prepared:close"]
    else:
        assert events == ["prepared:start_server", "prepared:close", "region:r0", "region:r1"]


def test_prepare_closes_host_regions_when_export_core_fails(monkeypatch, tmp_path):
    events = []
    prepared = _StubPrepared(events)
    args = SimpleNamespace(
        verbose=False,
        config=tmp_path / "config.toml",
        model="example-model",
        gpus="0",
        tuning_gpus=None,
        compile_gpus=None,
        lcm_shards=None,
    )
    model = SimpleNamespace(
        source="hf",
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        snapshot=lambda cache: tmp_path / "snap",
        recipe=SimpleNamespace(
            b12x_environment={},
            prepare=object(),
            usage=lambda p: SimpleNamespace(),
        ),
    )

    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "_publisher", lambda *a, **kw: object())
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),), restriction=None)))
    plan = _stub_plan(1)
    plan.tuning_gpus = ()
    plan.compile_gpus = ()
    plan.parameters = SimpleNamespace(compiled_forwards=False, status_parts=lambda ctx: ())
    plan.parameter_context = SimpleNamespace()
    monkeypatch.setattr(serve, "derive", lambda *a, **kw: plan)
    monkeypatch.setattr(serve, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(serve, "_preflight_weight_reuse", lambda *a, **kw: {"manifest": True})
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(module_images, "ModuleImages", lambda: nullcontext())
    monkeypatch.setattr(core_storage, "CoreStorage", lambda **kw: _StubStorage(events))
    monkeypatch.setattr(tuning_replicas, "prepare_recipe", lambda *a, **kw: prepared)
    monkeypatch.setattr(serve, "_keep_reserve", lambda *a, **kw: None)
    monkeypatch.setattr(serve, "_server_options", lambda *a, **kw: {"api_key": "k"})

    from ignition.preparation import model_core

    monkeypatch.setattr(model_core, "export_core", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("core boom")))

    with pytest.raises(PreparationError, match="core boom"):
        serve._prepare(args)

    assert events == ["prepared:close", "region:r0", "region:r1"]


def test_rebuild_multi_host_aborts_rendezvous_on_compatibility_failure(monkeypatch, tmp_path):
    events = []

    class StubRendezvous:
        def __init__(self, *args, **kwargs):
            events.append("rendezvous:init")

        def accept(self, *, report=None):
            events.append("rendezvous:accept")
            return ({"index": 0}, {"index": 1})

        def abort(self):
            events.append("rendezvous:abort")

    class StubImporter:
        tensor_parallel = 2
        model_identity = "example-model"
        deployment_id = "sm121-tp2"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def validate_preparation_compatibility(self, *args, **kwargs):
            raise ValueError("incompatible source core")

    args = SimpleNamespace(
        core=tmp_path / "src",
        model=None,
        config=tmp_path / "config.toml",
        output=None,
        export_destination=None,
        repository=None,
        repo_id=None,
        ranks=2,
        rendezvous="127.0.0.1:29600",
        rendezvous_fd=None,
        gpus="0",
        tuning_gpus=None,
        compile_gpus=None,
        checkpoint_token_file=None,
        lcm_shards=None,
        lcm_atom_dir=None,
        reuse_weights=False,
        verbose=False,
        tp_sizes=None,
        unified=False,
        form="directory",
    )
    model = SimpleNamespace(
        model_id="example-model",
        checkpoint=SimpleNamespace(alias="example-model"),
        recipe=SimpleNamespace(
            name="example",
            b12x_environment={},
            rebuild=object(),
            export_repository=None,
        ),
    )

    monkeypatch.setattr(rebuild, "_check_host_shape", lambda a: None)
    monkeypatch.setattr(rebuild.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(rebuild, "_public_profiles", lambda *a, **kw: [])
    monkeypatch.setattr(rebuild.PreparedWeightImporter, "open", staticmethod(lambda *a, **kw: StubImporter()))
    monkeypatch.setattr(rebuild, "_rebuild_publisher", lambda *a, **kw: object())
    monkeypatch.setattr(rebuild, "resolve_rebuild_model", lambda imp: model)
    monkeypatch.setattr(rebuild, "resolve_rebuild_parameters", lambda *a, **kw: (SimpleNamespace(), frozenset()))
    monkeypatch.setattr(rebuild.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(rebuild.planning, "parse_gpus", lambda s: (0,))
    monkeypatch.setattr(host_ranks, "HostRendezvous", StubRendezvous)
    monkeypatch.setattr(host_ranks, "local_topology", lambda gpu: {"index": gpu.index})
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "topology_gpu", lambda topo, idx: _stub_gpu(idx))
    monkeypatch.setattr(rebuild.planning, "plan", lambda *a, **kw: _stub_plan(2))
    monkeypatch.setattr(rebuild, "check_rebuild_gpu_architectures", lambda *a, **kw: None)
    monkeypatch.setattr(rebuild_manifest, "from_plan", lambda *a, **kw: {"manifest": True})

    with pytest.raises(UsageError, match="incompatible source core"):
        rebuild.rebuild(args)

    assert events == ["rendezvous:init", "rendezvous:accept", "rendezvous:abort"]


def test_rebuild_multi_host_closes_host_regions_after_prepared_on_export_failure(monkeypatch, tmp_path):
    events = []
    prepared = _StubPrepared(events, export_error=RuntimeError("rebuild export boom"))

    class StubRendezvous:
        def __init__(self, *args, **kwargs):
            events.append("rendezvous:init")

        def accept(self, *, report=None):
            return ({"index": 0}, {"index": 1})

        def abort(self):
            events.append("rendezvous:abort")

    class StubImporter:
        tensor_parallel = 2
        model_identity = "example-model"
        deployment_id = "sm121-tp2"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def validate_preparation_compatibility(self, *args, **kwargs):
            return None

    args = SimpleNamespace(
        core=tmp_path / "src",
        model=None,
        config=tmp_path / "config.toml",
        output=None,
        export_destination=None,
        repository=None,
        repo_id=None,
        ranks=2,
        rendezvous="127.0.0.1:29600",
        rendezvous_fd=None,
        gpus="0",
        tuning_gpus=None,
        compile_gpus=None,
        checkpoint_token_file=None,
        lcm_shards=None,
        lcm_atom_dir=None,
        reuse_weights=False,
        verbose=False,
        tp_sizes=None,
        unified=False,
        form="directory",
    )
    model = SimpleNamespace(
        model_id="example-model",
        checkpoint=SimpleNamespace(alias="example-model"),
        recipe=SimpleNamespace(
            name="example",
            b12x_environment={},
            rebuild=lambda *a, **kw: prepared,
            usage=lambda p: SimpleNamespace(),
            export_repository=None,
        ),
    )

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(CliSignals=lambda: nullcontext()))
    monkeypatch.setattr(rebuild, "_check_host_shape", lambda a: None)
    monkeypatch.setattr(rebuild.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(rebuild, "_public_profiles", lambda *a, **kw: [])
    monkeypatch.setattr(rebuild.PreparedWeightImporter, "open", staticmethod(lambda *a, **kw: StubImporter()))
    monkeypatch.setattr(rebuild, "_rebuild_publisher", lambda *a, **kw: object())
    monkeypatch.setattr(rebuild, "resolve_rebuild_model", lambda imp: model)
    monkeypatch.setattr(rebuild, "resolve_rebuild_parameters", lambda *a, **kw: (SimpleNamespace(), frozenset()))
    monkeypatch.setattr(rebuild.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(rebuild.planning, "parse_gpus", lambda s: (0,))
    monkeypatch.setattr(host_ranks, "HostRendezvous", StubRendezvous)
    monkeypatch.setattr(host_ranks, "local_topology", lambda gpu: {"index": gpu.index})
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "topology_gpu", lambda topo, idx: _stub_gpu(idx))
    monkeypatch.setattr(rebuild.planning, "plan", lambda *a, **kw: _stub_plan(2))
    monkeypatch.setattr(rebuild, "check_rebuild_gpu_architectures", lambda *a, **kw: None)
    monkeypatch.setattr(rebuild_manifest, "from_plan", lambda *a, **kw: {"manifest": True})
    monkeypatch.setattr(rebuild.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(core_snapshot, "export_options", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(module_images, "ModuleImages", lambda: nullcontext())
    monkeypatch.setattr(core_storage, "CoreStorage", lambda **kw: _StubStorage(events, fail_first_region=True))
    monkeypatch.setattr(rebuild, "_keep_reserve", lambda *a, **kw: None)
    monkeypatch.setattr(rebuild, "_rebuild_server_options", lambda *a, **kw: {})

    with pytest.raises(PreparationError, match="rebuild export boom"):
        rebuild.rebuild(args)

    assert "rendezvous:abort" not in events
    assert events == ["rendezvous:init", "prepared:export", "prepared:close", "region:r0", "region:r1"]


def test_prepared_is_drained_checks_group_and_model_flags():
    assert core_storage.prepared_is_drained(None) is True
    # Fail closed when affirmative drain-confirmation attributes are absent.
    assert core_storage.prepared_is_drained(object()) is False
    assert core_storage.prepared_is_drained(SimpleNamespace()) is False
    assert core_storage.prepared_is_drained(SimpleNamespace(model=SimpleNamespace(closed=True))) is False
    assert core_storage.prepared_is_drained(SimpleNamespace(_closed=False, closed=True)) is False
    assert core_storage.prepared_is_drained(SimpleNamespace(closed=True, _startup_undrained=False)) is True
    assert core_storage.prepared_is_drained(SimpleNamespace(closed=False, _startup_undrained=False)) is False
    assert core_storage.prepared_is_drained(SimpleNamespace(closed=True, _startup_undrained=True)) is False
    assert core_storage.prepared_is_drained(
        SimpleNamespace(_closed=False, model=SimpleNamespace(closed=True, _startup_undrained=False)),
    ) is False
    assert core_storage.prepared_is_drained(
        SimpleNamespace(_closed=True, model=SimpleNamespace(closed=False, _startup_undrained=False)),
    ) is False
    assert core_storage.prepared_is_drained(
        SimpleNamespace(_closed=True, model=SimpleNamespace(closed=True, _startup_undrained=False)),
    ) is True


@pytest.mark.parametrize("fail_context", ["storage_exit", "recorder_exit"])
def test_export_hosts_closes_prepared_and_host_regions_when_context_exit_fails(
    monkeypatch, tmp_path, fail_context,
):
    events = []
    prepared = _StubPrepared(events)

    class StubRendezvous:
        def __init__(self, *args, **kwargs):
            events.append("rendezvous:init")

        def accept(self, *, report=None):
            return ({"index": 0}, {"index": 1})

        def abort(self):
            events.append("rendezvous:abort")

    model = SimpleNamespace(
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        snapshot=lambda cache: tmp_path / "snap",
        recipe=SimpleNamespace(b12x_environment={}, prepare=lambda *a, **kw: prepared),
    )

    monkeypatch.setattr(serve, "_check_host_shape", lambda args: None)
    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(serve, "_select_local_rank_gpu", lambda gpus, arg: gpus[0])
    monkeypatch.setattr(host_ranks, "HostRendezvous", StubRendezvous)
    monkeypatch.setattr(host_ranks, "local_topology", lambda gpu: {"index": gpu.index})
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "topology_gpu", lambda topo, idx: _stub_gpu(idx))
    monkeypatch.setattr(serve.planning, "plan", lambda *a, **kw: _stub_plan(2))
    monkeypatch.setattr(serve, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(serve, "_preflight_weight_reuse", lambda *a, **kw: {"manifest": True})
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(
        module_images,
        "ModuleImages",
        lambda: _StubRecorder(
            exit_error=RuntimeError("cupti error") if fail_context == "recorder_exit" else None,
        ),
    )
    monkeypatch.setattr(
        core_storage,
        "CoreStorage",
        lambda **kw: _StubStorage(
            events,
            exit_error=RuntimeError("native core allocator failed") if fail_context == "storage_exit" else None,
        ),
    )

    match = "native core allocator failed" if fail_context == "storage_exit" else "cupti error"
    with pytest.raises(RuntimeError, match=match):
        serve._export_hosts(_stub_export_hosts_args(tmp_path))

    assert events == ["rendezvous:init", "prepared:close", "region:r0", "region:r1"]


def test_prepare_closes_prepared_and_host_regions_when_storage_exit_fails(monkeypatch, tmp_path):
    events = []
    prepared = _StubPrepared(events)
    args = SimpleNamespace(
        verbose=False,
        config=tmp_path / "config.toml",
        model="example-model",
        gpus="0",
        tuning_gpus=None,
        compile_gpus=None,
        lcm_shards=None,
    )
    model = SimpleNamespace(
        source="hf",
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        snapshot=lambda cache: tmp_path / "snap",
        recipe=SimpleNamespace(b12x_environment={}, prepare=object(), usage=lambda p: SimpleNamespace()),
    )

    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "_publisher", lambda *a, **kw: object())
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),), restriction=None)))
    plan = _stub_plan(1)
    plan.tuning_gpus = ()
    plan.compile_gpus = ()
    plan.parameters = SimpleNamespace(compiled_forwards=False, status_parts=lambda ctx: ())
    plan.parameter_context = SimpleNamespace()
    monkeypatch.setattr(serve, "derive", lambda *a, **kw: plan)
    monkeypatch.setattr(serve, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(serve, "_preflight_weight_reuse", lambda *a, **kw: {"manifest": True})
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(module_images, "ModuleImages", lambda: nullcontext())
    monkeypatch.setattr(
        core_storage,
        "CoreStorage",
        lambda **kw: _StubStorage(events, exit_error=RuntimeError("native core allocator failed")),
    )
    monkeypatch.setattr(tuning_replicas, "prepare_recipe", lambda *a, **kw: prepared)

    with pytest.raises(PreparationError, match="native core allocator failed"):
        serve._prepare(args)

    assert events == ["prepared:close", "region:r0", "region:r1"]


def test_debug_serve_closes_prepared_and_host_regions_when_storage_exit_fails(monkeypatch, tmp_path):
    events = []
    prepared = _StubPrepared(events)
    args = SimpleNamespace(
        ranks=1,
        rendezvous=None,
        verbose=False,
        config=tmp_path / "config.toml",
        model="example-model",
        gpus="0",
        host="127.0.0.1",
        port=8000,
        prefix_cache_states=None,
        tuning_gpus=None,
        compile_gpus=None,
        checkpoint_token_file=None,
        direct=False,
        eager=False,
        graph_times=None,
    )
    model = SimpleNamespace(
        checkpoint=SimpleNamespace(alias="example-model"),
        cached=lambda cache: True,
        snapshot=lambda cache: tmp_path / "snap",
        recipe=SimpleNamespace(b12x_environment={}, prepare=object()),
    )

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(Server=object()))
    monkeypatch.setattr(serve, "_check_host_shape", lambda a: None)
    monkeypatch.setattr(serve, "_address", lambda host, port: f"{host}:{port}")
    monkeypatch.setattr(serve.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(serve, "resolve_model", lambda cfg, name: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(serve.planning, "parse_gpus", lambda s: (0,))
    monkeypatch.setattr(serve.planning, "plan", lambda *a, **kw: _stub_plan(1))
    monkeypatch.setattr(serve, "replace", lambda obj, **kw: obj)
    monkeypatch.setattr(serve, "tuning_devices", lambda plan, *a: plan)
    monkeypatch.setattr(serve, "compile_devices", lambda plan, *a: plan)
    monkeypatch.setattr(serve.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(
        core_storage,
        "CoreStorage",
        lambda **kw: _StubStorage(events, exit_error=RuntimeError("native core allocator failed")),
    )
    monkeypatch.setattr(tuning_replicas, "prepare_recipe", lambda *a, **kw: prepared)

    with pytest.raises(RuntimeError, match="native core allocator failed"):
        serve.debug_serve(args)

    assert events == ["prepared:close", "region:r0", "region:r1"]


def test_rebuild_multi_host_closes_prepared_and_host_regions_when_storage_exit_fails(monkeypatch, tmp_path):
    events = []
    prepared = _StubPrepared(events)

    class StubRendezvous:
        def __init__(self, *args, **kwargs):
            events.append("rendezvous:init")

        def accept(self, *, report=None):
            return ({"index": 0}, {"index": 1})

        def abort(self):
            events.append("rendezvous:abort")

    class StubImporter:
        tensor_parallel = 2
        model_identity = "example-model"
        deployment_id = "sm121-tp2"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def validate_preparation_compatibility(self, *args, **kwargs):
            return None

    args = SimpleNamespace(
        core=tmp_path / "src",
        model=None,
        config=tmp_path / "config.toml",
        output=None,
        export_destination=None,
        repository=None,
        repo_id=None,
        ranks=2,
        rendezvous="127.0.0.1:29600",
        rendezvous_fd=None,
        gpus="0",
        tuning_gpus=None,
        compile_gpus=None,
        checkpoint_token_file=None,
        lcm_shards=None,
        lcm_atom_dir=None,
        reuse_weights=False,
        verbose=False,
        tp_sizes=None,
        unified=False,
        form="directory",
    )
    model = SimpleNamespace(
        model_id="example-model",
        checkpoint=SimpleNamespace(alias="example-model"),
        recipe=SimpleNamespace(
            name="example",
            b12x_environment={},
            rebuild=lambda *a, **kw: prepared,
            usage=lambda p: SimpleNamespace(),
            export_repository=None,
        ),
    )

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(CliSignals=lambda: nullcontext()))
    monkeypatch.setattr(rebuild, "_check_host_shape", lambda a: None)
    monkeypatch.setattr(rebuild.Configuration, "load", lambda path: _stub_configuration(tmp_path))
    monkeypatch.setattr(rebuild, "_public_profiles", lambda *a, **kw: [])
    monkeypatch.setattr(rebuild.PreparedWeightImporter, "open", staticmethod(lambda *a, **kw: StubImporter()))
    monkeypatch.setattr(rebuild, "_rebuild_publisher", lambda *a, **kw: object())
    monkeypatch.setattr(rebuild, "resolve_rebuild_model", lambda imp: model)
    monkeypatch.setattr(rebuild, "resolve_rebuild_parameters", lambda *a, **kw: (SimpleNamespace(), frozenset()))
    monkeypatch.setattr(rebuild.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(_stub_gpu(0),))))
    monkeypatch.setattr(rebuild.planning, "parse_gpus", lambda s: (0,))
    monkeypatch.setattr(host_ranks, "HostRendezvous", StubRendezvous)
    monkeypatch.setattr(host_ranks, "local_topology", lambda gpu: {"index": gpu.index})
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "id")
    monkeypatch.setattr(host_ranks, "topology_gpu", lambda topo, idx: _stub_gpu(idx))
    monkeypatch.setattr(rebuild.planning, "plan", lambda *a, **kw: _stub_plan(2))
    monkeypatch.setattr(rebuild, "check_rebuild_gpu_architectures", lambda *a, **kw: None)
    monkeypatch.setattr(rebuild_manifest, "from_plan", lambda *a, **kw: {"manifest": True})
    monkeypatch.setattr(rebuild.environment, "apply", lambda *a, **kw: None)
    monkeypatch.setattr(core_snapshot, "export_options", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(torch.cuda, "set_device", lambda idx: None)
    monkeypatch.setattr(module_images, "ModuleImages", lambda: nullcontext())
    monkeypatch.setattr(
        core_storage,
        "CoreStorage",
        lambda **kw: _StubStorage(events, exit_error=RuntimeError("native core allocator failed")),
    )

    with pytest.raises(PreparationError, match="native core allocator failed"):
        rebuild.rebuild(args)

    assert events == ["rendezvous:init", "prepared:close", "region:r0", "region:r1"]
