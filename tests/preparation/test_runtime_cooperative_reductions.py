# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""TorchInductor cooperative reductions honor Ignition's active export SM cap."""

import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest
import torch
from torch._inductor.heuristics.triton_codegen.reduction import ReductionHeuristic
from torch._inductor.runtime import triton_heuristics
from torch._inductor.runtime.hints import DeviceProperties, ReductionHint

from ignition import runtime_patches
from ignition.errors import PreparationError
from ignition.preparation import kv_codec
from ignition.runtime_patches import cooperative_reductions


def _device_props(
    multi_processor_count: int | None,
    *,
    device_type: str = "cuda",
    index: int | None = 0,
    cc: int = 121,
    major: int = 12,
) -> DeviceProperties:
    return DeviceProperties(
        type=device_type,
        index=index,
        multi_processor_count=multi_processor_count,  # type: ignore[arg-type]
        cc=cc,
        major=major,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=1536,
        max_threads_per_block=1024,
        warp_size=32,
    )


def _run_subprocess(source: str) -> None:
    subprocess.run([sys.executable, "-c", textwrap.dedent(source)], check=True, timeout=180)


def test_cooperative_reduction_sm_helper_honors_active_sm_cap(monkeypatch):
    from b12x._lib.utils.device import limit_active_sm_count

    props_48 = _device_props(48, index=0)
    assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 48

    with limit_active_sm_count(40, device=0):
        assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 40
        with limit_active_sm_count(32, device=0):
            assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 32
        assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 40
    assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 48

    # A cap above the physical SM count never inflates the reported SM count.
    with limit_active_sm_count(64, device=0):
        assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 48

    # Non-CUDA devices (including missing/None SM counts) are returned unchanged.
    with limit_active_sm_count(16, device=0):
        assert (
            cooperative_reductions.effective_cooperative_reduction_sm_count(
                _device_props(48, device_type="hip", index=0)
            )
            == 48
        )
        assert (
            cooperative_reductions.effective_cooperative_reduction_sm_count(
                _device_props(48, device_type="xpu", index=0)
            )
            == 48
        )
        assert (
            cooperative_reductions.effective_cooperative_reduction_sm_count(
                _device_props(16, device_type="cpu", index=0)
            )
            == 16
        )
        assert (
            cooperative_reductions.effective_cooperative_reduction_sm_count(
                _device_props(None, device_type="cpu", index=0)
            )
            is None
        )
        assert (
            cooperative_reductions.effective_cooperative_reduction_sm_count(
                _device_props(None, device_type="cuda", index=0)
            )
            is None
        )

    # Export codec SM budget (48-SM GB10 with 2-SM codec -> 46 compute SMs) clamps directly.
    gb10 = kv_codec.compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: gb10)
    with kv_codec.reserve_codec_sm_budget(0):
        assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 46
    assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_48) == 48

    # Compile-on-one-rank (index=None) resolves through the current CUDA device.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    props_coor = _device_props(48, index=None)
    with limit_active_sm_count(30, device=0):
        assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_coor) == 30
    assert cooperative_reductions.effective_cooperative_reduction_sm_count(props_coor) == 48


def test_device_properties_create_clamps_dynamically_without_stale_cache(monkeypatch):
    from b12x._lib.utils.device import limit_active_sm_count
    from torch._dynamo.device_interface import CudaInterface

    runtime_patches.apply()
    DeviceProperties.create.cache_clear()
    fake_props = SimpleNamespace(
        multi_processor_count=48,
        major=12,
        minor=1,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=1536,
        max_threads_per_block=1024,
        warp_size=32,
    )
    monkeypatch.setattr(CudaInterface, "get_device_properties", staticmethod(lambda _d: fake_props))
    monkeypatch.setattr(CudaInterface, "get_compute_capability", staticmethod(lambda _d: 121))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    try:
        dev0 = torch.device("cuda", 0)
        dev_coor = torch.device("cuda")

        # Populate the physical cache before entering any SM cap scope.
        assert DeviceProperties.create(dev0).multi_processor_count == 48
        assert DeviceProperties.create(dev_coor).multi_processor_count == 48
        assert DeviceProperties.create(dev_coor).index is None

        with limit_active_sm_count(40, device=0):
            assert DeviceProperties.create(dev0).multi_processor_count == 40
            coor_props = DeviceProperties.create(dev_coor)
            assert coor_props.multi_processor_count == 40
            assert coor_props.index is None
            with limit_active_sm_count(30, device=0):
                assert DeviceProperties.create(dev0).multi_processor_count == 30
                assert DeviceProperties.create(dev_coor).multi_processor_count == 30
            assert DeviceProperties.create(dev0).multi_processor_count == 40

        assert DeviceProperties.create(dev0).multi_processor_count == 48
        assert DeviceProperties.create(dev_coor).multi_processor_count == 48
    finally:
        DeviceProperties.create.cache_clear()


def test_inductor_cooperative_reduction_configs_respect_active_sm_cap(monkeypatch):
    from b12x._lib.utils.device import limit_active_sm_count

    runtime_patches.apply()
    heuristic = ReductionHeuristic()
    inductor_meta = {"persistent_reduction": False}

    # 48-SM GPU: uncapped target is last_power_of_2(48)=32; capping to 30 or 24 lowers target to 16.
    meta_48 = {"device": _device_props(48, index=0)}
    uncapped = heuristic.get_cooperative_configs(
        size_hints={"x": 1, "r0_": 131072},
        reduction_hint=ReductionHint.INNER,
        inductor_meta=inductor_meta,
        triton_meta=meta_48,
    )
    assert uncapped and {cfg.kwargs["RSPLIT"] for cfg in uncapped} == {32}

    with limit_active_sm_count(30, device=0):
        capped_30 = heuristic.get_cooperative_configs(
            size_hints={"x": 1, "r0_": 131072},
            reduction_hint=ReductionHint.INNER,
            inductor_meta=inductor_meta,
            triton_meta=meta_48,
        )
        assert capped_30 and {cfg.kwargs["RSPLIT"] for cfg in capped_30} == {16}

        # Multi-row xnumel=4 under 30-SM cap -> target=16 -> RSPLIT=4 -> total CTAs <= 16 <= 30.
        capped_x4 = heuristic.get_cooperative_configs(
            size_hints={"x": 4, "r0_": 131072},
            reduction_hint=ReductionHint.INNER,
            inductor_meta=inductor_meta,
            triton_meta=meta_48,
        )
        assert capped_x4 and {cfg.kwargs["RSPLIT"] for cfg in capped_x4} == {4}

    # 64-SM GPU with 8-SM GPU KV codec reservation (56 compute SMs): uncapped RSPLIT=64 -> capped RSPLIT=32.
    meta_64 = {"device": _device_props(64, index=0)}
    gpu_64_budget = kv_codec.compute_codec_sm_partition_budget(
        64, min_sm_partition_size=8, sm_coscheduled_alignment=8
    )
    assert gpu_64_budget.target_compute_sms == 56
    monkeypatch.setattr(
        kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: gpu_64_budget
    )
    uncapped_64 = heuristic.get_cooperative_configs(
        size_hints={"x": 1, "r0_": 131072},
        reduction_hint=ReductionHint.INNER,
        inductor_meta=inductor_meta,
        triton_meta=meta_64,
    )
    assert uncapped_64 and {cfg.kwargs["RSPLIT"] for cfg in uncapped_64} == {64}

    with kv_codec.reserve_codec_sm_budget(0):
        capped_56 = heuristic.get_cooperative_configs(
            size_hints={"x": 1, "r0_": 131072},
            reduction_hint=ReductionHint.INNER,
            inductor_meta=inductor_meta,
            triton_meta=meta_64,
        )
        assert capped_56 and {cfg.kwargs["RSPLIT"] for cfg in capped_56} == {32}

    # Exercise the public triton_heuristics.cooperative_reduction entrypoint as well.
    captured_configs = []
    monkeypatch.setattr(
        triton_heuristics,
        "cached_autotune",
        lambda _hints, *, configs, **_kw: captured_configs.append(configs) or configs,
    )
    with limit_active_sm_count(24, device=0):
        triton_heuristics.cooperative_reduction(
            {"x": 1, "r0_": 131072},
            ReductionHint.INNER,
            triton_meta={"device": _device_props(48, index=0)},
            filename="<test>",
            inductor_meta={"persistent_reduction": False},
        )
    assert len(captured_configs) == 1
    assert captured_configs[0] and {cfg.kwargs["RSPLIT"] for cfg in captured_configs[0]} == {16}


def test_fx_graph_cache_hash_distinguishes_active_sm_cap(monkeypatch):
    from b12x._lib.utils.device import limit_active_sm_count
    from torch._inductor.codecache import FxGraphHashDetails, compiled_fx_graph_hash
    from torch._subclasses.fake_tensor import FakeTensorMode

    runtime_patches.apply()
    with FakeTensorMode() as mode:
        x_cuda0 = torch.empty((1, 131072), dtype=torch.float32, device="cuda:0")
        x_cuda1 = torch.empty((1, 131072), dtype=torch.float32, device="cuda:1")
        gm = torch.fx.symbolic_trace(lambda t: t.sum(dim=-1))

    assert mode is not None
    details_uncapped = FxGraphHashDetails(gm, [x_cuda0], {}, [])
    assert details_uncapped.flare_active_sm_cap is None
    key_uncapped_1, _ = compiled_fx_graph_hash(gm, [x_cuda0], {}, [])
    key_uncapped_2, _ = compiled_fx_graph_hash(gm, [x_cuda0], {}, [])
    assert key_uncapped_1 == key_uncapped_2

    with limit_active_sm_count(40, device=0):
        details_40 = FxGraphHashDetails(gm, [x_cuda0], {}, [])
        assert details_40.flare_active_sm_cap == (40,)
        key_40, _ = compiled_fx_graph_hash(gm, [x_cuda0], {}, [])
        with limit_active_sm_count(30, device=0):
            details_30 = FxGraphHashDetails(gm, [x_cuda0], {}, [])
            assert details_30.flare_active_sm_cap == (30,)
            key_30, _ = compiled_fx_graph_hash(gm, [x_cuda0], {}, [])

    gb10 = kv_codec.compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2
    )
    monkeypatch.setattr(kv_codec, "query_codec_sm_partition_budget", lambda *_a, **_kw: gb10)
    with kv_codec.reserve_codec_sm_budget(0):
        details_46 = FxGraphHashDetails(gm, [x_cuda0], {}, [])
        assert details_46.flare_active_sm_cap == (46,)
        key_46, _ = compiled_fx_graph_hash(gm, [x_cuda0], {}, [])

    # Identical cap on another rank ordinal keeps the same portable cap tuple.
    with limit_active_sm_count(40, device=1):
        assert cooperative_reductions.fx_graph_active_sm_cap_key([x_cuda1]) == (40,)

    assert len({key_uncapped_1, key_40, key_30, key_46}) == 4
    key_after, _ = compiled_fx_graph_hash(gm, [x_cuda0], {}, [])
    assert key_after == key_uncapped_1


def test_compile_module_cache_key_distinguishes_active_sm_cap(monkeypatch, tmp_path):
    from b12x._lib.utils.device import limit_active_sm_count
    from torch._inductor import codecache
    from ignition.preparation import compilation

    monkeypatch.setattr(compilation, "DEFAULT_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(compilation.runtime_patches, "identity", lambda: "test-identity")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (12, 1))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_a: "NVIDIA GB10")
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *_a: SimpleNamespace(
            major=12,
            minor=1,
            shared_memory_per_block_optin=101376,
            is_integrated=True,
            multi_processor_count=48,
        ),
    )

    written_paths = []

    class _FakeArtifact:
        def __call__(self, *args):
            return args[0]

        def serialize(self):
            return b"serialized"

    monkeypatch.setattr(
        torch._inductor,
        "standalone_compile",
        lambda *_a, **_kw: _FakeArtifact(),
    )
    monkeypatch.setattr(
        codecache,
        "write_atomic",
        lambda path, _data: written_paths.append(str(path)),
    )

    def _build_module():
        module = torch.fx.GraphModule({}, torch.fx.Graph())
        tensor = torch.ones(4, dtype=torch.float32)
        module.register_buffer("buf", tensor)
        get_buf = module.graph.get_attr("buf")
        module.graph.output(get_buf)
        module.graph.lint()
        return module

    compilation._compile_module(_build_module(), [], None, None)
    with limit_active_sm_count(30, device=0):
        compilation._compile_module(_build_module(), [], None, None)

    assert len(written_paths) == 2
    assert written_paths[0] != written_paths[1]


def test_compile_module_keys_and_binds_on_forward_cuda_device_not_current_device(
    monkeypatch, tmp_path
):
    from contextlib import contextmanager
    import pickle

    from b12x._lib.utils.device import limit_active_sm_count
    from torch._inductor import codecache
    from torch._subclasses.fake_tensor import FakeTensorMode
    from ignition.preparation import aot, compilation, device_binding

    monkeypatch.setattr(compilation, "DEFAULT_CACHE_ROOT", tmp_path)
    monkeypatch.setattr(compilation.runtime_patches, "identity", lambda: "test-identity")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    queried_devices = {"capability": [], "name": [], "properties": []}
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda dev=None: queried_devices["capability"].append(dev) or (12, 1),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_name",
        lambda dev=None: queried_devices["name"].append(dev) or f"NVIDIA GB10 ({dev})",
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev=None: queried_devices["properties"].append(dev)
        or SimpleNamespace(
            major=12,
            minor=1,
            shared_memory_per_block_optin=101376,
            is_integrated=True,
            multi_processor_count=48,
        ),
    )

    class _FakeArtifact:
        def __call__(self, *args):
            return args[0]

        def serialize(self):
            return b"serialized"

    compile_calls = []
    monkeypatch.setattr(
        torch._inductor,
        "standalone_compile",
        lambda *_a, **_kw: compile_calls.append(True) or _FakeArtifact(),
    )

    written = []

    def _write_atomic(path, data):
        path.write_bytes(data)
        written.append((path, pickle.loads(data)))

    monkeypatch.setattr(codecache, "write_atomic", _write_atomic)

    bound_devices = []

    @contextmanager
    def _record_bind_device(device, **_kw):
        bound_devices.append(device)
        yield

    monkeypatch.setattr(device_binding, "bind_device", _record_bind_device)

    loaded_originals = []
    monkeypatch.setattr(
        aot,
        "_load_inductor",
        lambda serialized, original: loaded_originals.append((serialized, original))
        or (_FakeArtifact(), b""),
    )

    with FakeTensorMode():
        cuda1_buf = torch.empty(4, dtype=torch.float32, device="cuda:1")
        cuda0_buf = torch.empty(4, dtype=torch.float32, device="cuda:0")

    def _build_module(buf):
        module = torch.fx.GraphModule({}, torch.fx.Graph())
        module.register_buffer("buf", buf)
        get_buf = module.graph.get_attr("buf")
        module.graph.output(get_buf)
        module.graph.lint()
        return module

    # 1. GPU 0 current, GPU 1 operand, uncapped: misses, queries GPU 1, saves original=cuda:1.
    first = compilation._compile_module(_build_module(cuda1_buf), [], None, None)
    assert first.cache_hit is False
    assert len(written) == 1
    assert written[0][1] == (torch.device("cuda", 1), b"serialized")
    assert queried_devices["properties"] == [torch.device("cuda", 1)]

    # 2. Repeat uncapped with GPU 0 still current: hits cache and rebinds to cuda:1 (not cuda:0).
    second = compilation._compile_module(_build_module(cuda1_buf), [], None, None)
    assert second.cache_hit is True
    assert bound_devices == [torch.device("cuda", 1)]
    assert loaded_originals == [(b"serialized", torch.device("cuda", 1))]

    # 3. GPU 0 stays current and uncapped, ONLY GPU 1's budget changes: must miss and write distinct entry.
    with limit_active_sm_count(30, device=1):
        third = compilation._compile_module(_build_module(cuda1_buf), [], None, None)
    assert third.cache_hit is False
    assert len(written) == 2
    assert written[1][0] != written[0][0]
    assert written[1][1] == (torch.device("cuda", 1), b"serialized")

    # 4. GPU 0 stays current and ONLY GPU 0's budget changes: GPU 1's uncapped cache entry still hits.
    with limit_active_sm_count(30, device=0):
        fourth = compilation._compile_module(_build_module(cuda1_buf), [], None, None)
    assert fourth.cache_hit is True
    assert len(compile_calls) == 2

    # 5. Multiple CUDA ordinals in one standalone forward fail closed before cache lookup.
    mixed = torch.fx.GraphModule({}, torch.fx.Graph())
    mixed.register_buffer("a", cuda0_buf)
    mixed.register_buffer("b", cuda1_buf)
    node_a = mixed.graph.get_attr("a")
    node_b = mixed.graph.get_attr("b")
    mixed.graph.output((node_a, node_b))
    mixed.graph.lint()
    with pytest.raises(ValueError, match="at most one CUDA device"):
        compilation._compile_module(mixed, [], None, None)


def test_compile_pool_submit_payload_honors_explicit_sm_budget(monkeypatch, tmp_path):
    from concurrent.futures import Future

    from b12x._lib.utils.device import limit_active_sm_count
    from ignition.preparation import compile_pool

    submitted_budgets = []

    class _FakePool:
        def submit(self, _fn, _payload, _device, _options, _path, _threads, _grad, _roots, sm_budget):
            submitted_budgets.append(sm_budget)
            fut = Future()
            fut.set_result(None)
            return fut

        def shutdown(self):
            pass

    pool = compile_pool.CompilePool(torch.device("cuda", 0), workers=1)
    pool.pool = _FakePool()
    with limit_active_sm_count(40, device=0):
        # Default (sm_budget=None) snapshots the pool's own device cap (40).
        pool.submit_payload(b"p1", tmp_path / "a.bin")
        # Explicit tighter owner budget overrides the borrower's cap.
        pool.submit_payload(b"p2", tmp_path / "b.bin", sm_budget=(None, 30))
        # Explicit uncapped owner budget (None, None) overrides the borrower's cap too.
        pool.submit_payload(b"p3", tmp_path / "c.bin", sm_budget=(None, None))

    assert submitted_budgets == [(None, 40), (None, 30), (None, None)]


def test_device_properties_create_patch_fails_closed_on_unexpected_descriptor():
    class NotClassMethod:
        def create(self, device):
            return device

    class UncachedCreate:
        @classmethod
        def create(cls, device):
            return device

    with pytest.raises(PreparationError, match="classmethod"):
        cooperative_reductions._patched_device_properties_create(NotClassMethod)
    with pytest.raises(PreparationError, match="cached function"):
        cooperative_reductions._patched_device_properties_create(UncachedCreate)


def test_apply_installs_cooperative_reduction_patches_cleanly_without_cuda_init():
    _run_subprocess(
        """
        from pathlib import Path
        import torch
        from torch._inductor import codecache
        from torch._inductor.heuristics.triton_codegen import reduction
        from torch._inductor.runtime import hints
        from ignition import runtime_patches

        before = {
            Path(mod.__file__): Path(mod.__file__).read_bytes()
            for mod in (hints, reduction, codecache)
        }
        orig_create = vars(hints.DeviceProperties)["create"]
        orig_coop = reduction.ReductionHeuristic.get_cooperative_configs
        orig_fx_hash = codecache.FxGraphHashDetails.__init__

        runtime_patches.apply()
        patched_create = vars(hints.DeviceProperties)["create"]
        patched_coop = reduction.ReductionHeuristic.get_cooperative_configs
        patched_fx_hash = codecache.FxGraphHashDetails.__init__
        assert patched_create is not orig_create
        assert patched_coop is not orig_coop
        assert patched_fx_hash is not orig_fx_hash

        runtime_patches.apply()
        assert vars(hints.DeviceProperties)["create"] is patched_create
        assert reduction.ReductionHeuristic.get_cooperative_configs is patched_coop
        assert codecache.FxGraphHashDetails.__init__ is patched_fx_hash
        assert all(path.read_bytes() == content for path, content in before.items())
        assert not torch.cuda.is_initialized()
        """
    )


def test_compile_pool_worker_honors_sm_budget_in_inductor_cooperative_reductions(
    monkeypatch, tmp_path
):
    from torch._dynamo.device_interface import CudaInterface
    from ignition.preparation import aot, compile_pool, forward_metadata

    budget_30 = kv_codec.compute_codec_sm_partition_budget(
        48, min_sm_partition_size=2, sm_coscheduled_alignment=2, worker_sm_count=16
    )
    assert budget_30.target_compute_sms == 30

    fake_props = SimpleNamespace(
        multi_processor_count=48,
        major=12,
        minor=1,
        regs_per_multiprocessor=65536,
        max_threads_per_multi_processor=1536,
        max_threads_per_block=1024,
        warp_size=32,
    )
    monkeypatch.setattr(CudaInterface, "get_device_properties", staticmethod(lambda _d: fake_props))
    monkeypatch.setattr(CudaInterface, "get_compute_capability", staticmethod(lambda _d: 121))
    monkeypatch.setattr(torch.cuda, "set_device", lambda _d: None)
    monkeypatch.setattr(forward_metadata, "loads", lambda _payload: "forward")
    monkeypatch.setattr(aot, "_save_compiled_function", lambda _artifact, _path: None)

    observed = []

    def _fake_aot_forward(_loaded, *, options=None, example_args=None):
        props = DeviceProperties.create(torch.device("cuda", 0))
        configs = ReductionHeuristic().get_cooperative_configs(
            size_hints={"x": 1, "r0_": 131072},
            reduction_hint=ReductionHint.INNER,
            inductor_meta={"persistent_reduction": False},
            triton_meta={"device": props},
        )
        observed.append((props.multi_processor_count, {cfg.kwargs["RSPLIT"] for cfg in configs}))
        return "artifact"

    monkeypatch.setattr(aot, "aot_forward", _fake_aot_forward)
    DeviceProperties.create.cache_clear()
    try:
        compile_pool._compile_forward(
            b"payload",
            torch.device("cuda", 0),
            {"compile_threads": 1},
            str(tmp_path / "out.bin"),
            1,
            False,
            (),
            (budget_30, 30),
        )
    finally:
        DeviceProperties.create.cache_clear()

    assert observed == [(30, {16})]


def test_inductor_fx_graph_cache_isolates_cooperative_reduction_sm_caps_cuda(
    tmp_path, monkeypatch
):
    if os.environ.get("FLARE_RUN_CUDA_TESTS") != "1" or not torch.cuda.is_available():
        pytest.skip("set FLARE_RUN_CUDA_TESTS=1 with CUDA available for live Inductor FxGraphCache test")

    import warnings
    from b12x._lib.utils.device import limit_active_sm_count, track_capture_min_compute_sms
    from torch._dynamo.utils import counters
    from torch._inductor.runtime.runtime_utils import last_power_of_2
    from ignition.runtime_patches.static_triton import track_capture_cooperative_policies

    runtime_patches.apply()
    physical_sms = torch.cuda.get_device_properties(0).multi_processor_count
    if physical_sms < 32:
        pytest.skip(f"requires >= 32 physical SMs to observe RSPLIT step-down, got {physical_sms}")

    shared_cache = tmp_path / "inductor"
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(shared_cache))
    monkeypatch.delenv("TORCHINDUCTOR_FORCE_DISABLE_CACHES", raising=False)

    orig_get_coop = ReductionHeuristic.get_cooperative_configs
    observed_rsplits: list[list[int]] = []

    def _spy_get_coop(self, *args, **kwargs):
        cfgs = orig_get_coop(self, *args, **kwargs)
        observed_rsplits.append(sorted({cfg.kwargs["RSPLIT"] for cfg in cfgs}))
        return cfgs

    monkeypatch.setattr(ReductionHeuristic, "get_cooperative_configs", _spy_get_coop)

    x = torch.randn(1, 131072, device="cuda", dtype=torch.float32)
    ref = x.sum(dim=-1)

    def _run_capture(cap: int | None):
        torch._dynamo.reset()
        observed_rsplits.clear()
        with (
            torch._inductor.config.patch(
                fx_graph_cache=True,
                force_disable_caches=False,
            ),
            limit_active_sm_count(cap, device=0),
        ):
            compiled = torch.compile(
                lambda t: t.sum(dim=-1),
                options={
                    "triton.cooperative_reductions": True,
                    "triton.force_cooperative_reductions": True,
                    "triton.cudagraphs": False,
                    "compile_threads": 1,
                },
            )
            torch.testing.assert_close(compiled(x), ref, rtol=1e-4, atol=1e-4)
            graph = torch.cuda.CUDAGraph()
            with (
                track_capture_min_compute_sms() as sm_tracker,
                track_capture_cooperative_policies() as policies,
                warnings.catch_warnings(record=True) as caught,
            ):
                warnings.simplefilter("always")
                with torch.cuda.graph(graph):
                    captured_out = compiled(x)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured_out, ref, rtol=1e-4, atol=1e-4)
            coop_warnings = [
                str(w.message)
                for w in caught
                if "unmarked cooperative Triton kernel" in str(w.message)
            ]
            return list(observed_rsplits), sm_tracker["min_compute_sms"], dict(policies), coop_warnings

    # 1. Populate the shared FxGraphCache with an uncapped compile.
    counters.clear()
    expected_uncapped_rsplit = min(last_power_of_2(physical_sms), 64)
    rsplits_uncapped, min_sms_uncapped, policies_uncapped, warnings_uncapped = _run_capture(None)
    assert counters["inductor"]["fxgraph_cache_miss"] >= 1
    assert rsplits_uncapped == [[expected_uncapped_rsplit]]
    assert set(policies_uncapped.values()) == {"fixed"}
    assert warnings_uncapped == []

    # 2. Compile under cap=30 against the SAME populated TORCHINDUCTOR_CACHE_DIR:
    # must miss the stale uncapped entry and step RSPLIT down to 16.
    counters.clear()
    rsplits_30, min_sms_30, policies_30, warnings_30 = _run_capture(30)
    assert counters["inductor"]["fxgraph_cache_miss"] >= 1
    assert counters["inductor"]["fxgraph_cache_hit"] == 0
    assert rsplits_30 == [[16]]
    assert set(policies_30.values()) == {"fixed"}
    assert 0 < min_sms_30 < min_sms_uncapped
    assert min_sms_30 <= 16 <= 30
    assert warnings_30 == []

    # 3. Re-running under cap=30 hits the cap=30 FxGraphCache entry while keeping min_sms_30.
    counters.clear()
    _, min_sms_30_cached, policies_30_cached, warnings_30_cached = _run_capture(30)
    assert counters["inductor"]["fxgraph_cache_hit"] >= 1
    assert set(policies_30_cached.values()) == {"fixed"}
    assert min_sms_30_cached == min_sms_30
    assert warnings_30_cached == []


def test_in_process_compile_pool_honors_uncapped_and_wider_sm_budget_without_mutating_parent(
    tmp_path, monkeypatch,
):
    """Tight-UMA CompilePool runs matching budgets in-process, routes differing b12x limits to a spawned worker, preserves global caps on sibling ordinals, snapshots dynamic parent caps live, and fails closed on in-process b12x relaxation."""
    from concurrent.futures import Future
    from contextlib import nullcontext
    from pathlib import Path
    from types import SimpleNamespace

    from b12x._lib.utils.device import active_sm_count_limit, limit_active_sm_count
    from torch._inductor.compile_worker import subproc_pool
    from ignition.errors import PreparationError
    from ignition.preparation import aot, compile_pool, device_binding, forward_metadata, kv_codec

    gb10 = SimpleNamespace(
        name="NVIDIA GB10",
        major=12,
        minor=1,
        multi_processor_count=48,
        shared_memory_per_block_optin=101376,
        is_integrated=True,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev=None: gb10)
    monkeypatch.setattr(torch.cuda, "set_device", lambda _dev: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(device_binding, "bind_device", lambda _dev: nullcontext())
    monkeypatch.setattr(forward_metadata, "loads", lambda payload: payload)
    monkeypatch.setattr(aot, "_save_compiled_function", lambda artifact, path: Path(path).write_bytes(b"ok"))

    observed_in_process = []
    nested_observed = []
    spawned_submissions = []
    spawned_shutdowns = []

    class _RecordingSpawnPool:
        def __init__(self, workers, **kwargs):
            assert workers == 1
            self.kwargs = kwargs

        def submit(self, fn, *args):
            payload, _device, _options, _path, _threads, _grad, _roots, sm_budget = args
            spawned_submissions.append((fn is compile_pool._compile_forward, payload, sm_budget))
            fut = Future()
            fut.set_result(None)
            return fut

        def shutdown(self):
            spawned_shutdowns.append(True)

    monkeypatch.setattr(subproc_pool, "SubprocPool", _RecordingSpawnPool)
    monkeypatch.setattr(compile_pool, "ProcessPoolExecutor", _RecordingSpawnPool)

    def _fake_aot_forward(loaded, *, options=None, example_args=None):
        dev = torch.device("cuda", 0)
        observed_in_process.append((
            loaded,
            kv_codec.active_codec_sm_budget(dev),
            kv_codec.active_sm_cap(dev),
            active_sm_count_limit(dev),
            active_sm_count_limit(1),
            kv_codec.effective_device_sm_count(dev, 48),
        ))
        if loaded == "matching_nested_job":
            # Nested narrower b12x and kv_codec scopes inside replace=True must take effect
            # on the worker thread without mutating process-global _ACTIVE_CODEC_SM_BUDGETS.
            with limit_active_sm_count(24, device=0):
                nested_observed.append((
                    "nested_b12x",
                    kv_codec.active_sm_cap(dev),
                    active_sm_count_limit(dev),
                    kv_codec.effective_device_sm_count(dev, 48),
                ))
            with kv_codec.bind_active_sm_budget(dev, (None, 20)):
                nested_observed.append((
                    "nested_kv_codec",
                    kv_codec.active_sm_cap(dev),
                    active_sm_count_limit(dev),
                    kv_codec.effective_device_sm_count(dev, 48),
                ))
            nested_observed.append((
                "after_nested",
                kv_codec.active_sm_cap(dev),
                active_sm_count_limit(dev),
                kv_codec.effective_device_sm_count(dev, 48),
            ))
        return SimpleNamespace()

    monkeypatch.setattr(aot, "aot_forward", _fake_aot_forward)

    parent_budget = kv_codec.CodecSmPartitionBudget(
        total_sms=48,
        coscheduled_alignment=2,
        min_partition_size=2,
        codec_sms=18,
        worker_sms=0,
        remaining_compute_sms=30,
        split_by_count_compute_sms=30,
        structured_split=True,
    )
    wider_budget = kv_codec.CodecSmPartitionBudget(
        total_sms=48,
        coscheduled_alignment=2,
        min_partition_size=2,
        codec_sms=8,
        worker_sms=0,
        remaining_compute_sms=40,
        split_by_count_compute_sms=40,
        structured_split=True,
    )

    # 1. Under a global limit_active_sm_count(30) (device=None), matching jobs stay in-process
    #    while differing budgets route to a spawned worker and sibling ordinal cuda:1 keeps its cap.
    with (
        compile_pool.worker_device_bytes_override(1 << 30),
        kv_codec.bind_active_sm_budget(torch.device("cuda", 0), (parent_budget, 30)),
        limit_active_sm_count(30),
    ):
        assert kv_codec.active_sm_cap(0) == 30
        assert active_sm_count_limit(0) == 30
        assert active_sm_count_limit(1) == 30

        # Direct in-process bind_b12x=True fails closed when asked to relax or clear active b12x cap.
        with pytest.raises(PreparationError, match="cannot relax active b12x SM cap"):
            with kv_codec.bind_active_sm_budget(0, (None, None), replace=True, bind_b12x=True):
                pass
        with pytest.raises(PreparationError, match="cannot relax active b12x SM cap"):
            with kv_codec.bind_active_sm_budget(0, (wider_budget, 40), replace=True, bind_b12x=True):
                pass
        # Pure loader bind_b12x=False shadows cuda:0 thread-locally without touching b12x or cuda:1.
        with kv_codec.bind_active_sm_budget(0, (None, None), replace=True, bind_b12x=False):
            assert kv_codec.active_sm_cap(0) is None
            assert active_sm_count_limit(0) == 30
            assert active_sm_count_limit(1) == 30
            assert kv_codec.active_sm_cap(1) == 30

        with compile_pool.CompilePool(torch.device("cuda", 0), workers=1) as pool:
            # Matching 30-SM parent job runs in-process on _DaemonSerialExecutor.
            pool.submit_payload("matching_nested_job", tmp_path / "m.bin").result(timeout=10)
            assert isinstance(pool.pool, compile_pool._DaemonSerialExecutor)
            assert kv_codec._ACTIVE_CODEC_SM_BUDGETS[0] == [parent_budget]
            assert active_sm_count_limit(1) == 30

            # Uncapped, wider, and tighter jobs whose b12x limit differs route to spawned worker.
            pool.submit_payload("uncapped_job", tmp_path / "u.bin", sm_budget=(None, None)).result(timeout=10)
            pool.submit_payload("wider_job", tmp_path / "w.bin", sm_budget=(wider_budget, 40)).result(timeout=10)
            pool.submit_payload("tighter_job", tmp_path / "t.bin", sm_budget=(None, 24)).result(timeout=10)
            assert kv_codec._ACTIVE_CODEC_SM_BUDGETS[0] == [parent_budget]
            assert active_sm_count_limit(0) == 30
            assert active_sm_count_limit(1) == 30
        assert spawned_shutdowns == [True]

    # 2. Reused tight-UMA CompilePool tracks dynamic parent SM-cap updates live across submissions.
    with compile_pool.worker_device_bytes_override(1 << 30):
        with compile_pool.CompilePool(torch.device("cuda", 0), workers=1) as pool:
            pool.submit_payload("dyn_uncapped", tmp_path / "d0.bin").result(timeout=10)
            with limit_active_sm_count(28, device=0):
                pool.submit_payload("dyn_capped_28", tmp_path / "d1.bin").result(timeout=10)
            pool.submit_payload("dyn_uncapped_again", tmp_path / "d2.bin").result(timeout=10)
            # Tighter explicit job from uncapped parent also routes to spawned worker.
            pool.submit_payload("tight_from_uncapped", tmp_path / "d3.bin", sm_budget=(None, 30)).result(timeout=10)
            assert active_sm_count_limit(0) is None
        assert spawned_shutdowns == [True, True]

    assert observed_in_process == [
        ("matching_nested_job", parent_budget, 30, 30, 30, 30),
        ("dyn_uncapped", None, None, None, None, 48),
        ("dyn_capped_28", None, 28, 28, None, 28),
        ("dyn_uncapped_again", None, None, None, None, 48),
    ]
    assert nested_observed == [
        ("nested_b12x", 24, 24, 24),
        ("nested_kv_codec", 20, 20, 20),
        ("after_nested", 30, 30, 30),
    ]
    assert spawned_submissions == [
        (True, "uncapped_job", (None, None)),
        (True, "wider_job", (wider_budget, 40)),
        (True, "tighter_job", (None, 24)),
        (True, "tight_from_uncapped", (None, 30)),
    ]


def test_aot_autograd_cache_details_hash_tracks_active_sm_cap(monkeypatch):
    """AOTAutogradCacheDetails inherits FxGraphHashDetails.flare_active_sm_cap for cache isolation."""
    from types import SimpleNamespace

    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCacheDetails
    from torch._inductor.codecache import FxGraphHashDetails, FxGraphCachePickler

    from b12x._lib.utils.device import limit_active_sm_count
    from ignition import runtime_patches

    runtime_patches.apply()
    assert issubclass(AOTAutogradCacheDetails, FxGraphHashDetails)
    fake_cuda_input = SimpleNamespace(device=torch.device("cuda", 0))
    with monkeypatch.context() as mp:
        mp.setattr(torch, "Tensor", SimpleNamespace)
        details_uncapped = object.__new__(AOTAutogradCacheDetails)
        FxGraphHashDetails.__init__(details_uncapped, None, [fake_cuda_input], {}, [])
        with limit_active_sm_count(30, device=0):
            details_capped = object.__new__(AOTAutogradCacheDetails)
            FxGraphHashDetails.__init__(details_capped, None, [fake_cuda_input], {}, [])

    assert details_uncapped.flare_active_sm_cap is None
    assert details_capped.flare_active_sm_cap == (30,)
    assert FxGraphCachePickler(None).get_hash(details_uncapped) != FxGraphCachePickler(None).get_hash(details_capped)
