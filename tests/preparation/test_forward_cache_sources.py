# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Forward caches track execution sources independently of terminal presentation."""

from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import MappingProxyType, SimpleNamespace

import flashinfer
import pytest

from ignition.declaration import Checkpoint, RankCosts, Recipe, RecipeParameters, SamplingDefaults
from ignition.planning import Gpu, Plan
from ignition.preparation import aot, contract, rank_group, tuning_replicas
from ignition.preparation.source_identity import current_source_roots, source_roots


class _StubPreparedModel:
    embedding_catalog = None

    def __init__(self, report):
        self.memory_report = report

    def manifest(self):
        return {}

    def close(self):
        pass


def _stub_forward_cache_root():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            aot.torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96),
        )
        return str(aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root)


def _record_source_roots_prepare(snapshot, config, *, rank, group, progress=None):
    cache_root = _stub_forward_cache_root()
    extra_roots = [(label, str(path)) for label, path in current_source_roots()]
    return _StubPreparedModel({"rank": rank, "extra_roots": extra_roots, "cache_root": cache_root})


def test_presentation_edits_preserve_forward_cache_but_execution_edits_invalidate(tmp_path, monkeypatch):
    core = tmp_path / "ignition"
    preparation = core / "preparation"
    preparation.mkdir(parents=True)
    cli = core / "cli"
    cli.mkdir()
    (cli / "main.py").write_text("cli = 1\n")
    backend = preparation / "aot.py"
    backend.write_text("backend = 1\n")
    kv_codec_cu = preparation / "kv_codec_gpu.cu"
    kv_codec_cu.write_text("__global__ void kv_v1() {}\n")
    progress = core / "progress.py"
    progress.write_text("splash = 'sun'\n")
    entrypoint = core / "__main__.py"
    entrypoint.write_text("port = 8000\n")
    publication = preparation / "core_file.py"
    publication.write_text("threads = 1\n")
    kernels = tmp_path / "flashinfer"
    (kernels / "data" / "csrc").mkdir(parents=True)
    (kernels / "data" / "include").mkdir(parents=True)
    operator = kernels / "operator.py"
    operator.write_text("kernel = 1\n")
    fi_cu = kernels / "data" / "csrc" / "op.cu"
    fi_cu.write_text("void op_v1() {}\n")
    fi_cuh = kernels / "data" / "include" / "op.cuh"
    fi_cuh.write_text("#define OP_VER 1\n")
    external = tmp_path / "external_recipes"
    external.mkdir()
    recipe = external / "recipe.py"
    recipe.write_text("recipe = 1\n")
    recipe_cu = external / "kernel.cu"
    recipe_cu.write_text("void r_v1() {}\n")
    recipe_cpp = external / "helper.cpp"
    recipe_cpp.write_text("int h_v1() { return 1; }\n")
    recipe_hpp = external / "helper.hpp"
    recipe_hpp.write_text("#define H_VER 1\n")
    monkeypatch.setattr(aot, "__file__", str(backend))
    monkeypatch.setattr(flashinfer, "__file__", str(kernels / "__init__.py"))
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96))

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root

    original = root()
    progress.write_text("splash = 'solar flare'\n")
    entrypoint.write_text("port = 8001\n")
    publication.write_text("threads = 16\n")
    (cli / "main.py").write_text("cli = 2\n")
    assert root() == original
    backend.write_text("backend = 2\n")
    changed = root()
    assert changed != original
    kv_codec_cu.write_text("__global__ void kv_v2() {}\n")
    after_kv_cu = root()
    assert after_kv_cu != changed
    operator.write_text("kernel = 2\n")
    after_kernel = root()
    assert after_kernel != after_kv_cu
    fi_cu.write_text("void op_v2() {}\n")
    after_fi_cu = root()
    assert after_fi_cu != after_kernel
    fi_cuh.write_text("#define OP_VER 2\n")
    after_fi_cuh = root()
    assert after_fi_cuh != after_fi_cu
    with source_roots((("external_recipes", external),)):
        with_external = root()
        assert with_external != after_fi_cuh
        recipe.write_text("recipe = 2\n")
        after_recipe_py = root()
        assert after_recipe_py != with_external
        recipe_cu.write_text("void r_v2() {}\n")
        after_recipe_cu = root()
        assert after_recipe_cu != after_recipe_py
        recipe_cpp.write_text("int h_v2() { return 2; }\n")
        after_recipe_cpp = root()
        assert after_recipe_cpp != after_recipe_cu
        recipe_hpp.write_text("#define H_VER 2\n")
        assert root() != after_recipe_cpp
    with source_roots((("missing", tmp_path / "does_not_exist"),)):
        with pytest.raises(ValueError, match="does not exist"):
            root()


def test_prepare_group_propagates_source_roots_to_spawned_peers(tmp_path, monkeypatch):
    external = tmp_path / "external_recipes"
    external.mkdir()
    (external / "recipe.py").write_text("recipe = 1\n")
    monkeypatch.setattr(
        aot.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(name="SM120", major=12, minor=0, multi_processor_count=96),
    )
    baseline_root = str(aot.ForwardCache(namespace={"model": "example"}, device="cuda:0").root)

    with source_roots((("external_recipes", external),)):
        with rank_group.prepare_group(
            tmp_path,
            SimpleNamespace(devices=("cuda:0", "cuda:1")),
            _record_source_roots_prepare,
        ) as group:
            ranks = group.memory_report["ranks"]
            assert len(ranks) == 2
            rank0, rank1 = ranks
            assert rank0["extra_roots"] == [("external_recipes", str(external))]
            assert rank1["extra_roots"] == rank0["extra_roots"]
            assert rank1["cache_root"] == rank0["cache_root"]
            assert rank1["cache_root"] != baseline_root


def test_frontend_contract_validates_tool_delimiters():
    boundary = contract.prefix_boundary(("user", "assistant"))
    spec = contract.frontend(
        tools=contract.p.TAGGED_JSON,
        assistant_marker="<assistant>",
        message_end_markers=("<end>",),
        prefix_boundary=boundary,
        tool_open="<ctrl3>",
        tool_close="<ctrl4>",
    )
    assert spec["tools"]["open"] == "<ctrl3>"
    assert spec["tools"]["close"] == "<ctrl4>"

    for bad_open, bad_close in (("<ctrl3>", ""), ("", "<ctrl4>"), ("<ctrl3>", "<ctrl3>")):
        with pytest.raises(ValueError):
            contract.frontend(
                tools=contract.p.TAGGED_JSON,
                assistant_marker="<assistant>",
                message_end_markers=("<end>",),
                prefix_boundary=boundary,
                tool_open=bad_open,
                tool_close=bad_close,
            )


def test_forward_cache_hashes_execution_b12x_env_and_ignores_host_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(aot.torch.cuda, "get_device_properties", lambda device:
        SimpleNamespace(name="SM121", major=12, minor=1, multi_processor_count=48))
    for name in list(aot.os.environ):
        if name.startswith("B12X_"):
            monkeypatch.delenv(name, raising=False)

    def root():
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0", root=tmp_path).root

    base = root()
    # Host-local cache dirs, worker counts, and logging flags must not perturb cache identity.
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "host-a"))
    monkeypatch.setenv("B12X_COMPILE_WORKERS", "4")
    monkeypatch.setenv("B12X_LOG_CUTE_COMPILES", "1")
    assert root() == base
    monkeypatch.setenv("B12X_COMPILE_CACHE_DIR", str(tmp_path / "host-b"))
    assert root() == base

    # Execution-affecting B12X_* variables must partition the forward cache.
    monkeypatch.setenv("B12X_W4A16_A4_PREFILL", "1")
    with_a4 = root()
    assert with_a4 != base
    monkeypatch.setenv("B12X_W4A16_SMALL_M_HOST_BARRIER_RESET", "0")
    with_both = root()
    assert with_both != with_a4 and with_both != base


def test_save_compiled_function_is_atomic_on_write_failure(tmp_path):
    target = tmp_path / "forward.bin"
    target.write_bytes(b"existing-good-bytes")

    class FailingArtifact:
        def save_compiled_function(self, destination):
            aot.Path(destination).write_bytes(b"partial")
            raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        aot._save_compiled_function(FailingArtifact(), target)

    assert target.read_bytes() == b"existing-good-bytes"
    assert list(tmp_path.glob("*.tmp")) == []

    class WorkingArtifact:
        def save_compiled_function(self, destination):
            aot.Path(destination).write_bytes(b"replacement-bytes")

    aot._save_compiled_function(WorkingArtifact(), target)
    assert target.read_bytes() == b"replacement-bytes"
    assert list(tmp_path.glob("*.tmp")) == []


def test_atomic_write_file_closes_handle_before_cleanup_and_preserves_target(tmp_path, monkeypatch):
    target = tmp_path / "payload.bin"
    target.write_bytes(b"existing-bytes")
    opened = []
    unlink_closed_state = []
    original_named_tmp = aot.tempfile.NamedTemporaryFile
    original_unlink = aot.Path.unlink

    def tracked_tmp(*args, **kwargs):
        file = original_named_tmp(*args, **kwargs)
        opened.append(file)
        return file

    def tracked_unlink(self, *args, **kwargs):
        if opened and self == aot.Path(opened[-1].name):
            unlink_closed_state.append(opened[-1].closed)
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(aot.tempfile, "NamedTemporaryFile", tracked_tmp)
    monkeypatch.setattr(aot.Path, "unlink", tracked_unlink)

    def failing_writer(file):
        file.write(b"partial")
        raise OSError("write failed")

    with pytest.raises(OSError, match="write failed"):
        aot._atomic_write_file(target, failing_writer)

    assert unlink_closed_state == [True]
    assert target.read_bytes() == b"existing-bytes"
    assert list(tmp_path.glob("*.tmp")) == []

    aot._atomic_write_file(target, lambda file: file.write(b"new-bytes"))
    assert target.read_bytes() == b"new-bytes"
    assert list(tmp_path.glob("*.tmp")) == []


def test_forward_cache_recovers_from_corrupt_cached_bin_on_restore(tmp_path, monkeypatch):
    import errno
    import pickle

    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.device = aot.torch.device("cpu")
    cache.options = {}

    missing = tmp_path / "missing.bin"
    assert cache._load(lambda: None, missing, required=False) is None
    with pytest.raises(FileNotFoundError):
        cache._load(lambda: None, missing, required=True)

    corrupt = tmp_path / "corrupt.bin"
    corrupt.write_bytes(b"truncated-not-a-valid-compiled-forward")

    # Opportunistic restore (required=False) warns, unlinks corrupt archives, and returns a miss.
    with pytest.warns(RuntimeWarning, match="corrupt.bin"):
        assert cache._load(lambda: None, corrupt, required=False) is None
    assert not corrupt.exists()

    # Unlink failure (e.g., read-only cache directory) still returns a cache miss instead of crashing.
    corrupt.write_bytes(b"truncated-not-a-valid-compiled-forward")
    original_unlink = aot.Path.unlink
    monkeypatch.setattr(aot.Path, "unlink", lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("rofs")))
    try:
        with pytest.warns(RuntimeWarning, match="corrupt.bin"):
            assert cache._load(lambda: None, corrupt, required=False) is None
    finally:
        monkeypatch.setattr(aot.Path, "unlink", original_unlink)
    assert corrupt.exists()

    # Required loads (fresh compile or peer transfer) must still fail loudly and preserve the file.
    with pytest.raises(pickle.UnpicklingError):
        cache._load(lambda: None, corrupt, required=True)
    assert corrupt.exists()

    # Non-archive faults (OOM, I/O, CUDA/runtime errors, contract violations) must propagate and preserve the file.
    for failure in (
        aot.torch.OutOfMemoryError("cuda oom"),
        MemoryError("host oom"),
        OSError(errno.ENOSPC, "no space left on device"),
        RuntimeError("unsupported bundled Inductor serialization wrappers"),
        ValueError("compiled native launches must use runtime kernel bindings"),
    ):
        monkeypatch.setattr(aot.torch.compiler, "load_compiled_function",
                            lambda _file, exc=failure: (_ for _ in ()).throw(exc))
        with pytest.raises(type(failure)):
            cache._load(lambda: None, corrupt, required=False)
        assert corrupt.exists()

    # Non-FileNotFoundError open failures (e.g. PermissionError) propagate without deleting the file.
    monkeypatch.setattr(aot.Path, "open", lambda self, *a, **kw: (_ for _ in ()).throw(PermissionError("denied")))
    with pytest.raises(PermissionError, match="denied"):
        cache._load(lambda: None, corrupt, required=False)
    assert corrupt.exists()


def test_current_source_roots_reflects_active_scope(tmp_path):
    first = tmp_path / "first_recipes"
    second = tmp_path / "second_recipes"
    assert current_source_roots() == ()
    with source_roots((("first", str(first)),)):
        assert current_source_roots() == (("first", first),)
        with source_roots((("second", second),)):
            assert current_source_roots() == (("second", second),)
        assert current_source_roots() == (("first", first),)
    assert current_source_roots() == ()


def _record_replica_source_roots(snapshot, plan, **options):
    payload = {
        "extra_roots": [[label, str(path)] for label, path in current_source_roots()],
        "cache_root": _stub_forward_cache_root(),
    }
    out = Path(snapshot) / f"replica-{plan.tuning_replica.index}.json"
    out.write_text(json.dumps(payload))
    if plan.tuning_replica.index > 0:
        raise tuning_replicas.TuningComplete()
    return SimpleNamespace(close=lambda: None)


_REPLICA_TEST_RECIPE = Recipe(
    name="replica-source-roots-test",
    served_model_name="replica-source-roots-test",
    checkpoints=(
        Checkpoint(
            alias="replica-test",
            repository="example/replica-test",
            revision="ab12cd34" + "0" * 32,
            architecture="ReplicaTestForCausalLM",
            stored_bytes=1 << 30,
            device_bytes=1 << 30,
        ),
    ),
    context=8192,
    page_tokens=64,
    parameters=RecipeParameters(max_concurrency=1, max_concurrency_limit=4, prefill_chunk=4096),
    ranks=MappingProxyType({1: RankCosts(1 << 20, 1 << 16, 1 << 28)}),
    plain_ranks=MappingProxyType({}),
    prepare=_record_replica_source_roots,
    usage=lambda prepared: (),
    sampling_defaults=SamplingDefaults(temperature=1.0, top_p=1.0, top_k=-1),
)


def _cpu_replica_entry(*args):
    import torch
    from ignition.preparation import core_storage

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.cuda, "set_device", lambda _: None)
        patch.setattr(torch.cuda, "synchronize", lambda: None)
        patch.setattr(core_storage, "CoreStorage", lambda **kwargs: nullcontext())
        tuning_replicas._replica(*args)


@pytest.mark.skipif(sys.platform != "linux", reason="tuning replica supervision requires Linux pidfds")
def test_prepare_recipe_propagates_source_roots_to_spawned_tuning_replica(tmp_path, monkeypatch):
    pytest.importorskip("flare_heliopause")
    external = tmp_path / "external_recipes"
    external.mkdir()
    (external / "recipe.py").write_text("recipe = 1\n")
    baseline_root = _stub_forward_cache_root()

    gpus = (
        Gpu(0, "Test GPU", "GPU-0000", 16 << 30, 15 << 30, (12, 0)),
        Gpu(1, "Test GPU", "GPU-0001", 16 << 30, 15 << 30, (12, 0)),
    )
    plan = Plan(
        recipe=_REPLICA_TEST_RECIPE,
        checkpoint=_REPLICA_TEST_RECIPE.checkpoints[0],
        gpus=(gpus[0],),
        parameters=_REPLICA_TEST_RECIPE.parameters,
        cache_target=8192,
        cache_states=8,
        pages=128,
        weights_bytes=1 << 30,
        graph_bytes=1 << 28,
        tuning_gpus=gpus,
    )
    monkeypatch.setattr(tuning_replicas, "_replica", _cpu_replica_entry)

    with source_roots((("external_recipes", external),)):
        prepared = tuning_replicas.prepare_recipe(_record_replica_source_roots, tmp_path, plan)
    prepared.close()

    replica0 = json.loads((tmp_path / "replica-0.json").read_text())
    replica1 = json.loads((tmp_path / "replica-1.json").read_text())
    assert replica0["extra_roots"] == [["external_recipes", str(external)]]
    assert replica1["extra_roots"] == replica0["extra_roots"]
    assert replica1["cache_root"] == replica0["cache_root"]
    assert replica1["cache_root"] != baseline_root


def test_forward_cache_unifies_maxq_variant_when_architecture_and_sm_count_match(tmp_path, monkeypatch):
    from ignition.preparation.device_binding import canonical_device_name

    assert canonical_device_name("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition") == (
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
    )
    assert canonical_device_name("NVIDIA RTX PRO 6000 Blackwell Workstation Edition") == (
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"
    )

    def root_for(name, sm_count=188):
        monkeypatch.setattr(
            aot.torch.cuda,
            "get_device_properties",
            lambda device: SimpleNamespace(name=name, major=12, minor=0, multi_processor_count=sm_count),
        )
        return aot.ForwardCache(namespace={"model": "example"}, device="cuda:0", root=tmp_path).root

    standard = root_for("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", sm_count=188)
    maxq = root_for("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", sm_count=188)
    different_sms = root_for("NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", sm_count=170)
    assert maxq == standard
    assert different_sms != standard


def test_restore_prepared_device_updates_identity_product_name(monkeypatch):
    from dataclasses import dataclass

    from ignition.preparation import device_binding

    @dataclass(frozen=True)
    class _Identity:
        product_name: str
        sm_count: int

    class _Detected:
        pass

    monkeypatch.setattr(
        device_binding.torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(
            uuid="GPU-1234",
            name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        ),
    )

    state = {
        "ordinal": 0,
        "uuid": "GPU-0000",
        "identity": _Identity(product_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition", sm_count=188),
    }
    with device_binding.bind_device("cuda:3"):
        restored = device_binding.restore_prepared_device(_Detected, state)

    assert restored.ordinal == 3
    assert restored.uuid == "GPU-1234"
    assert restored.identity == _Identity(
        product_name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        sm_count=188,
    )


def test_dynamo_system_info_patch_accepts_canonical_maxq_match_and_rejects_other_gpus(monkeypatch):
    from dataclasses import replace

    import torch
    from torch._dynamo import package

    from ignition.runtime_patches import dynamo

    system_info = getattr(package, "SystemInfo", None)
    if system_info is None:
        pytest.skip("torch._dynamo.package.SystemInfo unavailable in this PyTorch build")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    patched = dict((attr, fn) for owner, attr, fn in dynamo.replacements() if owner is system_info)
    check = patched["check_compatibility"]
    base = system_info.current()
    workstation = replace(base, gpu_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition")
    maxq = replace(base, gpu_name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition")
    other = replace(base, gpu_name="NVIDIA GeForce RTX 5090")

    check(workstation, maxq, device_type="cuda")
    check(maxq, workstation, device_type="cuda")
    with pytest.raises(RuntimeError, match="different GPU"):
        check(workstation, other, device_type="cuda")
