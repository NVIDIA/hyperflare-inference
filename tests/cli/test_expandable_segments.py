# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Preflight rejection of PyTorch expandable_segments:True before native core export."""

import sys
import threading
from types import SimpleNamespace

import pytest

from ignition import cli
from ignition.cli import environment, rebuild, serve
from ignition.errors import UsageError
from ignition.preparation import host_ranks
from ignition.preparation.runtime_core import RuntimeCore


def _peer_topology(name: str) -> dict:
    return {
        "host": name,
        "boot_id": f"boot-{name}",
        "gpu": {
            "name": "NVIDIA GB10",
            "uuid": f"GPU-{name}",
            "total_bytes": 128 << 30,
            "free_bytes": 120 << 30,
            "capability": [12, 1],
            "integrated": True,
        },
        "rdma": [],
    }


def _write_token_file(tmp_path) -> str:
    token_file = tmp_path / "agent.token"
    token_file.write_text("0123456789abcdef" * 4 + "\n")
    token_file.chmod(0o600)
    return str(token_file)


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, None),
        ({"PYTORCH_CUDA_ALLOC_CONF": ""}, None),
        ({"PYTORCH_ALLOC_CONF": ""}, None),
        ({"PYTORCH_CUDA_ALLOC_CONF": "max_split_size_mb:512"}, None),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False"}, None),
        ({"PYTORCH_ALLOC_CONF": "expandable_segments:False"}, None),
        # PyTorch ConfigTokenizer::toBool accepts only case-sensitive True/False.
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:true"}, None),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:1"}, None),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,expandable_segments:False"}, None),
        # Entries inside [...] brackets are sub-values of another option, not top-level keys.
        ({"PYTORCH_CUDA_ALLOC_CONF": "roundup_power2_divisions:[256:1,expandable_segments:True]"}, None),
        # PYTORCH_CUDA_ALLOC_CONF shadows PYTORCH_ALLOC_CONF whenever present (even empty).
        (
            {"PYTORCH_CUDA_ALLOC_CONF": "", "PYTORCH_ALLOC_CONF": "expandable_segments:True"},
            None,
        ),
        (
            {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
                "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            },
            None,
        ),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}, "PYTORCH_CUDA_ALLOC_CONF"),
        ({"PYTORCH_ALLOC_CONF": "expandable_segments:True"}, "PYTORCH_ALLOC_CONF"),
        ({"PYTORCH_CUDA_ALLOC_CONF": " expandable_segments \t:\t True \n"}, "PYTORCH_CUDA_ALLOC_CONF"),
        ({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,"}, "PYTORCH_CUDA_ALLOC_CONF"),
        ({"PYTORCH_ALLOC_CONF": "max_split_size_mb:128,expandable_segments:True"}, "PYTORCH_ALLOC_CONF"),
        (
            {
                "PYTORCH_ALLOC_CONF": (
                    "roundup_power2_divisions:[256:1,512:2,1024:4,>:1],expandable_segments:True"
                )
            },
            "PYTORCH_ALLOC_CONF",
        ),
        (
            {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False,expandable_segments:True"},
            "PYTORCH_CUDA_ALLOC_CONF",
        ),
        (
            {
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
                "PYTORCH_ALLOC_CONF": "expandable_segments:False",
            },
            "PYTORCH_CUDA_ALLOC_CONF",
        ),
    ],
)
def test_expandable_segments_env_matches_pytorch_precedence_and_tokenizer(env, expected):
    assert environment.expandable_segments_env(env) == expected
    if expected is None:
        environment.reject_expandable_segments(env)
    else:
        with pytest.raises(UsageError) as exc:
            environment.reject_expandable_segments(env)
        assert expected in str(exc.value)
        assert "expandable_segments:True" in str(exc.value)
        assert "expandable_segments:False" in str(exc.value)


@pytest.mark.parametrize("var_name", ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
def test_cli_main_export_and_rebuild_fail_fast_before_config_hub_or_core_open(
    monkeypatch, capsys, var_name
):
    from ignition import registry
    from ignition.cli import config as cli_config
    from ignition.preparation import prepared_weights

    monkeypatch.setenv(var_name, "max_split_size_mb:256,expandable_segments:True")

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("parse_args must reject expandable_segments:True before this call")

    monkeypatch.setattr(cli_config.Configuration, "load", _forbidden)
    monkeypatch.setattr(registry, "resolve", _forbidden)
    monkeypatch.setattr(prepared_weights.PreparedWeightImporter, "open", _forbidden)

    rc_export = cli.main(["export", "org/non-builtin-model"])
    assert rc_export == 2
    assert var_name in capsys.readouterr().err

    rc_rebuild = cli.main(["rebuild", "some-core"])
    assert rc_rebuild == 2
    assert var_name in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["export", "--help"],
        ["export", "org/non-builtin-model", "--help"],
        ["rebuild", "--help"],
        ["rebuild", "some-core", "--help"],
    ],
)
def test_cli_help_remains_accessible_with_expandable_segments_set(monkeypatch, capsys, argv):
    from ignition.preparation import prepared_weights

    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # For `rebuild CORE --help`, simulate a missing core so help falls back cleanly without I/O.
    monkeypatch.setattr(
        prepared_weights.PreparedWeightImporter,
        "open",
        classmethod(lambda cls, *_a, **_kw: (_ for _ in ()).throw(OSError("no core"))),
    )

    with pytest.raises(SystemExit) as exc:
        cli.parse_args(argv)
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out.lower()


@pytest.mark.parametrize("var_name", ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
def test_export_and_rebuild_handlers_fail_fast_before_loading(monkeypatch, var_name):
    monkeypatch.setenv(var_name, "max_split_size_mb:256,expandable_segments:True")

    def _forbidden(*_args, **_kwargs):
        raise AssertionError("preflight must reject expandable_segments:True before this call")

    monkeypatch.setattr(serve.Configuration, "load", _forbidden)
    monkeypatch.setattr(serve, "resolve_model", _forbidden)
    monkeypatch.setattr(serve.Host, "discover", _forbidden)
    monkeypatch.setattr(rebuild.Configuration, "load", _forbidden)
    monkeypatch.setattr(rebuild.PreparedWeightImporter, "open", _forbidden)

    with pytest.raises(UsageError, match=var_name):
        serve.export(SimpleNamespace(config=None, model="dummy", ranks=1))

    with pytest.raises(UsageError, match=var_name):
        rebuild.rebuild(SimpleNamespace(config=None, core="dummy", ranks=1))


def test_debug_serve_does_not_reject_expandable_segments_in_export_preflight(monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    class _StopAfterEntry(Exception):
        pass

    monkeypatch.setattr(serve.Configuration, "load", lambda *_a, **_kw: (_ for _ in ()).throw(_StopAfterEntry()))
    with pytest.raises(_StopAfterEntry):
        serve.debug_serve(
            SimpleNamespace(
                config=None,
                model="dummy",
                ranks=1,
                verbose=False,
                eager=False,
                direct=True,
                graph_times=None,
            )
        )


def test_multihost_debug_serve_admits_peer_with_expandable_segments(monkeypatch, tmp_path):
    token_file = _write_token_file(tmp_path)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    rendezvous = host_ranks.HostRendezvous(
        "127.0.0.1:0",
        2,
        identity="same-checkout",
        topology=_peer_topology("rank0"),
        checkpoint_token_file=token_file,
        exporting=False,
    )
    host, port = rendezvous.listener.getsockname()[:2]
    accepted = {}
    errors = []

    def _run_accept():
        try:
            accepted["topologies"] = rendezvous.accept(timeout=5.0)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run_accept, daemon=True)
    thread.start()
    try:
        control, executor, b12x_env = host_ranks.knock(
            f"{host}:{port}",
            1,
            2,
            identity="same-checkout",
            topology=_peer_topology("rank1"),
            checkpoint_token_file=token_file,
            timeout=5.0,
        )
        control.close()
        executor.close()
        thread.join(timeout=5.0)
        assert not errors
        assert len(accepted["topologies"]) == 2
        assert b12x_env == {}
    finally:
        rendezvous.abort()


def test_multihost_export_rendezvous_rejects_peer_with_expandable_segments_and_recovers(
    monkeypatch, tmp_path
):
    token_file = _write_token_file(tmp_path)
    rendezvous = host_ranks.HostRendezvous(
        "127.0.0.1:0",
        2,
        identity="same-checkout",
        topology=_peer_topology("rank0"),
        checkpoint_token_file=token_file,
        exporting=True,
    )
    host, port = rendezvous.listener.getsockname()[:2]
    reports: list[str] = []
    accepted = {}
    errors = []

    def _run_accept():
        try:
            accepted["topologies"] = rendezvous.accept(timeout=5.0, report=reports.append)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=_run_accept, daemon=True)
    thread.start()
    try:
        # First attempt with expandable_segments:True must fail in knock() and report on rank zero.
        monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        with pytest.raises(RuntimeError, match="PYTORCH_CUDA_ALLOC_CONF.*expandable_segments:False"):
            host_ranks.knock(
                f"{host}:{port}",
                1,
                2,
                identity="same-checkout",
                topology=_peer_topology("rank1"),
                checkpoint_token_file=token_file,
                timeout=5.0,
            )

        # Retry after clearing the env var must succeed on the same rendezvous without restart.
        monkeypatch.delenv("PYTORCH_CUDA_ALLOC_CONF", raising=False)
        control, executor, _ = host_ranks.knock(
            f"{host}:{port}",
            1,
            2,
            identity="same-checkout",
            topology=_peer_topology("rank1"),
            checkpoint_token_file=token_file,
            timeout=5.0,
        )
        control.close()
        executor.close()
        thread.join(timeout=5.0)
        assert not errors
        assert len(accepted["topologies"]) == 2
        assert any("PYTORCH_CUDA_ALLOC_CONF" in msg for msg in reports)
    finally:
        rendezvous.abort()


def test_multihost_session_rendezvous_rejects_peer_with_expandable_segments(monkeypatch, tmp_path):
    token_file = _write_token_file(tmp_path)
    session = host_ranks.HostSessionRendezvous(
        "127.0.0.1:0",
        2,
        identity="same-checkout",
        topology=_peer_topology("rank0"),
        checkpoint_token_file=token_file,
    )
    host, port = session.listener.getsockname()[:2]
    reports: list[str] = []
    thread = threading.Thread(
        target=lambda: _swallow_timeout(session.accept, timeout=1.5, report=reports.append),
        daemon=True,
    )
    thread.start()
    try:
        monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
        with pytest.raises(RuntimeError, match="PYTORCH_ALLOC_CONF.*expandable_segments:False"):
            host_ranks.knock(
                f"{host}:{port}",
                1,
                2,
                identity="same-checkout",
                topology=_peer_topology("rank1"),
                checkpoint_token_file=token_file,
                timeout=5.0,
            )
    finally:
        session.abort()
        thread.join(timeout=5.0)
    assert any("PYTORCH_ALLOC_CONF" in msg for msg in reports)


def _swallow_timeout(fn, **kwargs):
    try:
        fn(**kwargs)
    except (TimeoutError, OSError):
        pass


def test_rendezvous_rejects_untrusted_expandable_segments_env_name(monkeypatch, tmp_path):
    token_file = _write_token_file(tmp_path)
    rendezvous = host_ranks.HostRendezvous(
        "127.0.0.1:0",
        2,
        identity="same-checkout",
        topology=_peer_topology("rank0"),
        checkpoint_token_file=token_file,
        exporting=False,
    )
    host, port = rendezvous.listener.getsockname()[:2]
    monkeypatch.setattr(environment, "expandable_segments_env", lambda: "UNTRUSTED_ENV_VAR")
    thread = threading.Thread(
        target=lambda: _swallow_timeout(rendezvous.accept, timeout=1.5),
        daemon=True,
    )
    thread.start()
    try:
        with pytest.raises(RuntimeError, match="invalid expandable_segments_env"):
            host_ranks.knock(
                f"{host}:{port}",
                1,
                2,
                identity="same-checkout",
                topology=_peer_topology("rank1"),
                checkpoint_token_file=token_file,
                timeout=5.0,
            )
    finally:
        rendezvous.abort()
        thread.join(timeout=5.0)


def test_cli_rendezvous_wiring_sets_exporting_only_for_export_and_rebuild(monkeypatch, tmp_path):
    captured: list[tuple[str, bool]] = []

    class _StopAfterInit(Exception):
        pass

    def _record_rendezvous(label):
        class _Stub:
            def __init__(self, *args, **kwargs):
                captured.append((label, bool(kwargs.get("exporting", False))))
                raise _StopAfterInit()

        return _Stub

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f'[paths]\nhub_cache = "{(tmp_path / "hub").as_posix()}"\n'
        f'core_cache = "{(tmp_path / "core").as_posix()}"\n'
        f'kernel_cache = "{(tmp_path / "kernels").as_posix()}"\n'
        f'export_staging = "{(tmp_path / "staging").as_posix()}"\n'
    )
    gpu = SimpleNamespace(index=0, name="NVIDIA GB10", uuid="GPU-0", total_bytes=128 << 30,
                          free_bytes=120 << 30, capability=(12, 1), integrated=True)
    model = SimpleNamespace(
        checkpoint=SimpleNamespace(alias="dummy"),
        cached=lambda _cache: True,
        recipe=SimpleNamespace(name="dummy", b12x_environment={}, rebuild=object(), export_repository=None),
    )

    monkeypatch.setattr(serve, "_check_host_shape", lambda _a: None)
    monkeypatch.setattr(serve, "_checkpoint_fabric", lambda _a: None)
    monkeypatch.setattr(serve, "_address", lambda host, port: f"{host}:{port}")
    monkeypatch.setattr(serve, "resolve_model", lambda _c, _m: model)
    monkeypatch.setattr(serve, "resolve_parameters", lambda *a, **kw: SimpleNamespace())
    monkeypatch.setattr(serve.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(gpu,))))
    monkeypatch.setattr(serve, "_select_local_rank_gpu", lambda gpus, _arg: gpus[0])
    monkeypatch.setattr(host_ranks, "local_topology", lambda _g: _peer_topology("rank0"))
    monkeypatch.setattr(host_ranks, "source_identity", lambda: "same")

    monkeypatch.setattr(host_ranks, "HostRendezvous", _record_rendezvous("export"))
    with pytest.raises(_StopAfterInit):
        serve._export_hosts(SimpleNamespace(
            config=cfg_path, model="dummy", ranks=2, rendezvous="127.0.0.1:29500",
            gpus="0", verbose=False, checkpoint_token_file=None,
        ))

    monkeypatch.setattr(host_ranks, "HostRendezvous", _record_rendezvous("debug-serve"))
    with pytest.raises(_StopAfterInit):
        serve.debug_serve(SimpleNamespace(
            config=cfg_path, model="dummy", ranks=2, rendezvous="127.0.0.1:29500",
            gpus="0", host="127.0.0.1", port=8000, verbose=False, direct=True,
            eager=False, graph_times=None, tuning_gpus=None, compile_gpus=None,
            checkpoint_token_file=None,
        ))

    class _StubImporter:
        tensor_parallel = 2
        model_identity = "dummy"
        deployment_id = "sm121-tp2"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(rebuild, "_check_host_shape", lambda _a: None)
    monkeypatch.setattr(rebuild, "_checkpoint_fabric", lambda _a: None)
    monkeypatch.setattr(rebuild, "_public_profiles", lambda *a, **kw: [])
    monkeypatch.setattr(rebuild.PreparedWeightImporter, "open", staticmethod(lambda *a, **kw: _StubImporter()))
    monkeypatch.setattr(rebuild, "_rebuild_publisher", lambda *a, **kw: object())
    monkeypatch.setattr(rebuild, "resolve_rebuild_model", lambda _imp: model)
    monkeypatch.setattr(rebuild, "resolve_rebuild_parameters", lambda *a, **kw: (SimpleNamespace(), frozenset()))
    monkeypatch.setattr(rebuild.Host, "discover", staticmethod(lambda: SimpleNamespace(gpus=(gpu,))))
    monkeypatch.setattr(rebuild.planning, "parse_gpus", lambda _s: (0,))
    monkeypatch.setattr(host_ranks, "HostRendezvous", _record_rendezvous("rebuild"))
    with pytest.raises(_StopAfterInit):
        rebuild.rebuild(SimpleNamespace(
            config=cfg_path, core=tmp_path / "src", ranks=2, rendezvous="127.0.0.1:29500",
            gpus="0", verbose=False, tuning_gpus=None, compile_gpus=None,
            checkpoint_token_file=None, form="directory", output=None,
            export_destination=None,
        ))

    assert captured == [("export", True), ("debug-serve", False), ("rebuild", True)]


def test_runtime_core_capture_attaches_expandable_segments_note_on_context_mismatch(monkeypatch):
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    def _failing_capture(_request, _owners, _recorder):
        raise RuntimeError(
            "external allocation 0x1000+4096 is not device memory in the serving context "
            "(memory 2, context 0x0, recorded context 0x1, serving context 0x1)"
        )

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(export_capture=_failing_capture))
    core = RuntimeCore(allocations=(), modules={}, kernels=())
    with pytest.raises(RuntimeError, match="is not device memory in the serving context") as exc:
        core._capture({}, (), None)
    assert any("PYTORCH_ALLOC_CONF" in note and "expandable_segments:False" in note for note in exc.value.__notes__)

    # Unrelated export_capture errors must not receive a misleading expandable_segments note.
    def _other_failure(_request, _owners, _recorder):
        raise RuntimeError("unrelated capture failure")

    monkeypatch.setitem(sys.modules, "flare_heliopause", SimpleNamespace(export_capture=_other_failure))
    with pytest.raises(RuntimeError, match="unrelated capture failure") as other_exc:
        core._capture({}, (), None)
    assert not getattr(other_exc.value, "__notes__", ())
