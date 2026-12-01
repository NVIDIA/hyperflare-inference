# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Compiled forward sharing and Inductor validation across mixed-SKU and cross-architecture GPUs."""

import hashlib
import multiprocessing
import os
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from filelock import FileLock, Timeout

from ignition.preparation import aot, compile_pool, inductor_tuning
from tests.preparation.test_forward_artifact_sharing import _Artifact, _Forward, _Pool, _replace_gpu_preparation

MAXQ = "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"
WORKSTATION = "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"


def _sku_root(base, gpu_name):
    """Mirror `ForwardCache.__init__`, which hashes the GPU product name into `self.root`."""
    return Path(base) / hashlib.sha256(gpu_name.encode()).hexdigest()[:12]


def _expected_bin_names(root):
    cache = aot.ForwardCache.__new__(aot.ForwardCache)
    cache.root = root
    return sorted(
        cache._path(_Forward("shared"), name=f"{name}.shared", signature=name).name
        for name in "abcd"
    )


def _prepare_rank(rank, world, store, base, identities, hosts, outcome, available_gib=128, precached_skus=()):
    import torch.distributed as dist

    try:
        gpu_name, capability = identities[rank]
        compiled_owners = []
        variant_names = []

        class RecordingPool(_Pool):
            def submit_payload(self, payload, path):
                from ignition.preparation.forward_metadata import loads

                owner_rank = loads(payload).rank
                assert identities[owner_rank][0] == gpu_name, "lent forward crossed GPU SKUs"
                compiled_owners.append(owner_rank)
                return super().submit_payload(payload, path)

        original_path = aot.ForwardCache._path

        def recording_path(self, forward, *, name, signature):
            variant_names.append(name)
            return original_path(self, forward, name=name, signature=signature)

        compile_pool.CompilePool = RecordingPool
        _replace_gpu_preparation()
        compile_pool.compiler_resources = lambda *args, **kwargs: compile_pool.CompilerResources(
            1, available_gib << 30, 16, 32 << 30, 8 << 30
        )
        inductor_tuning.cuda_device_identity = lambda device: (gpu_name, capability)
        aot.ForwardCache._path = recording_path
        aot.ForwardCache._load = lambda self, forward, path, required=False, before_run=None: aot.BoundForward(
            _Artifact(lambda owner: None), forward, True
        )
        aot.ForwardCache._allocation_sizes = lambda self, path: ()
        spans_hosts = len(set(hosts)) > 1
        if spans_hosts:
            host_dir = base / hosts[rank]
            os.chdir(host_dir)
            sku_root = _sku_root(Path("forwards"), gpu_name)
        else:
            sku_root = _sku_root(base, gpu_name)
        sku_root.mkdir(parents=True, exist_ok=True)
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root, cache.device, cache.headroom_bytes, cache.options = sku_root, "cpu", 0, aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        functions = {name: _Forward("shared") for name in "abcd"}
        for forward in functions.values():
            forward.rank = rank
        if gpu_name in precached_skus:
            for name, forward in functions.items():
                original_path(cache, forward, name=f"{name}.shared", signature=name).write_text("cached")
        dist.barrier()
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=tuple(range(world)),
            hosts=hosts,
            spans_hosts=spans_hosts,
            local_ranks=world if not spans_hosts else hosts.count(hosts[rank]),
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        selected = cache._prepare_ranks(
            functions,
            {name: name for name in functions},
            coordinator,
            progress=None,
            materialize=lambda: None,
            warmup=nullcontext,
            before_run=None,
        )
        outcome.put((rank, ("ok", sorted(selected), sorted(compiled_owners), sorted(set(variant_names)))))
    except Exception as error:  # noqa: BLE001 - The parent asserts on rank failures.
        outcome.put((rank, ("error", f"{type(error).__name__}: {error}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _run_prepare(
    tmp_path,
    identities,
    *,
    available_gib=128,
    precached_skus=(),
    hosts=None,
    cache_base=None,
    store_name="store",
):
    context = multiprocessing.get_context("fork")
    hosts = ("host",) * len(identities) if hosts is None else tuple(hosts)
    base = tmp_path / "forwards" if cache_base is None else Path(cache_base)
    if len(set(hosts)) > 1:
        for host in set(hosts):
            (base / host / "forwards").mkdir(parents=True, exist_ok=True)
    else:
        base.mkdir(parents=True, exist_ok=True)
    outcome = context.Queue()
    processes = [
        context.Process(
            target=_prepare_rank,
            args=(
                rank,
                len(identities),
                tmp_path / store_name,
                base,
                identities,
                hosts,
                outcome,
                available_gib,
                precached_skus,
            ),
        )
        for rank in range(len(identities))
    ]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=90) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        if len(set(hosts)) > 1:
            artifacts = {
                host: sorted(str(path.relative_to(base / host / "forwards"))
                             for path in (base / host / "forwards").rglob("*.bin"))
                for host in sorted(set(hosts))
            }
        else:
            artifacts = {
                gpu_name: sorted(path.name for path in _sku_root(base, gpu_name).glob("*.bin"))
                for gpu_name in dict.fromkeys(name for name, _ in identities)
            }
        return results, artifacts
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def test_cuda_device_identity_returns_empty_for_cpu():
    assert inductor_tuning.cuda_device_identity("cpu") == ("", None)
    assert inductor_tuning.cuda_device_identity(torch.device("cpu")) == ("", None)


def test_mixed_sku_same_architecture_keys_forwards_and_isolates_lending(tmp_path):
    identities = ((MAXQ, (12, 0)), (WORKSTATION, (12, 0)), (MAXQ, (12, 0)), (WORKSTATION, (12, 0)))
    results, artifacts = _run_prepare(tmp_path, identities)
    all_variants = set()
    for rank in range(4):
        status, selected, compiled_owners, variant_names = results[rank]
        assert status == "ok", selected
        assert selected == list("abcd")
        all_variants.update(variant_names)
        # Every compiled forward belongs to a rank with the same SKU.
        assert all(identities[owner][0] == identities[rank][0] for owner in compiled_owners)
    # Rank 3 has zero admitted workers under the 3-worker host budget and lends only to rank 1 (same SKU).
    assert results[1][2] == [1, 1, 3, 3]
    assert results[3][2] == []
    # Each SKU writes four un-suffixed forwards into its own GPU-partitioned cache root.
    assert all_variants == {f"{name}.shared" for name in "abcd"}
    assert artifacts[MAXQ] == _expected_bin_names(_sku_root(tmp_path / "forwards", MAXQ))
    assert artifacts[WORKSTATION] == _expected_bin_names(_sku_root(tmp_path / "forwards", WORKSTATION))


def test_homogeneous_cache_is_reused_by_mixed_sku_run_without_recompilation(tmp_path):
    shared_base = tmp_path / "shared_forwards"
    ws_root = _sku_root(shared_base, WORKSTATION)
    maxq_root = _sku_root(shared_base, MAXQ)

    homo_results, homo_artifacts = _run_prepare(
        tmp_path,
        ((WORKSTATION, (12, 0)), (WORKSTATION, (12, 0))),
        cache_base=shared_base,
        store_name="store_homo",
    )
    for rank in range(2):
        status, selected, _, variant_names = homo_results[rank]
        assert status == "ok", selected
        assert selected == list("abcd")
        assert set(variant_names) <= {f"{name}.shared" for name in "abcd"}
    assert homo_artifacts[WORKSTATION] == _expected_bin_names(ws_root)

    mixed_results, mixed_artifacts = _run_prepare(
        tmp_path,
        ((MAXQ, (12, 0)), (WORKSTATION, (12, 0)), (MAXQ, (12, 0)), (WORKSTATION, (12, 0))),
        cache_base=shared_base,
        store_name="store_mixed",
    )
    for rank in range(4):
        status, selected, _, variant_names = mixed_results[rank]
        assert status == "ok", selected
        assert selected == list("abcd")
        assert set(variant_names) <= {f"{name}.shared" for name in "abcd"}
    # Workstation ranks reuse the homogeneous cache with zero compilations; only MAXQ compiles.
    assert mixed_results[1][2] == []
    assert mixed_results[3][2] == []
    assert sorted(mixed_results[0][2] + mixed_results[2][2]) == [0, 0, 2, 2]
    assert mixed_artifacts[WORKSTATION] == _expected_bin_names(ws_root)
    assert mixed_artifacts[MAXQ] == _expected_bin_names(maxq_root)


@pytest.mark.parametrize("available_gib", [12, 39, 40, 41, 42, 71])
def test_allocate_workers_rejects_underbudgeted_multi_sku_hosts(available_gib):
    resources = [compile_pool.CompilerResources(1, available_gib << 30, 16, 32 << 30, 8 << 30)] * 4
    groups = [MAXQ, MAXQ, WORKSTATION, WORKSTATION]
    with pytest.raises(MemoryError, match=r"no capacity.*2 active groups, 32768 MiB/worker"):
        compile_pool.allocate_workers(resources, [2, 2, 2, 2], ["host"] * 4, groups=groups)


def test_allocate_workers_admits_single_active_group_under_minimum_allowance():
    resources = [compile_pool.CompilerResources(1, 10 << 30, 16, 32 << 30, 8 << 30)] * 4
    # Only WORKSTATION has missing forwards, so the single active SKU group uses the 2 GiB fallback.
    assert compile_pool.allocate_workers(
        resources, [0, 0, 2, 2], ["host"] * 4, groups=[MAXQ, MAXQ, WORKSTATION, WORKSTATION]
    ) == [0, 0, 1, 0]
    # A homogeneous host with one active group preserves the same 2 GiB fallback.
    assert compile_pool.allocate_workers(
        resources[:2], [2, 2], ["host"] * 2, groups=[WORKSTATION, WORKSTATION]
    ) == [1, 0]


def test_contiguous_mixed_sku_seeds_each_active_group_under_tight_budget(tmp_path):
    # 72 GiB available - 8 GiB headroom = 64 GiB -> exactly 2 workers at 32 GiB each.
    resources = [compile_pool.CompilerResources(1, 72 << 30, 16, 32 << 30, 8 << 30)] * 4
    groups = [MAXQ, MAXQ, WORKSTATION, WORKSTATION]
    assert compile_pool.allocate_workers(resources, [2, 2, 2, 2], ["host"] * 4, groups=groups) == [1, 0, 1, 0]

    identities = ((MAXQ, (12, 0)), (MAXQ, (12, 0)), (WORKSTATION, (12, 0)), (WORKSTATION, (12, 0)))
    results, artifacts = _run_prepare(tmp_path, identities, available_gib=72)
    for rank in range(4):
        status, selected, compiled_owners, _ = results[rank]
        assert status == "ok", selected
        assert selected == list("abcd")
        assert all(identities[owner][0] == identities[rank][0] for owner in compiled_owners)
    assert results[0][2] == [0, 0, 1, 1]
    assert results[1][2] == []
    assert results[2][2] == [2, 2, 3, 3]
    assert results[3][2] == []
    assert len(artifacts[MAXQ]) == 4
    assert len(artifacts[WORKSTATION]) == 4


def test_allocate_workers_caps_surplus_workers_at_subgroup_missing_count():
    # 104 GiB available - 8 GiB headroom = 96 GiB -> 3 workers at 32 GiB each.
    # Subgroup A has only 1 missing forward (ranks [0, 1], counts [1, 0]) while subgroup B has
    # 20 missing forwards (ranks [2, 3], counts [10, 10]). Seeding gives [1, 0, 1, 0]; the
    # surplus worker must go to subgroup B (rank 3) rather than idle rank 1 in subgroup A.
    resources = [compile_pool.CompilerResources(1, 104 << 30, 16, 32 << 30, 8 << 30)] * 4
    groups = [MAXQ, MAXQ, WORKSTATION, WORKSTATION]
    assert compile_pool.allocate_workers(resources, [1, 0, 10, 10], ["host"] * 4, groups=groups) == [1, 0, 1, 1]


def test_allocate_workers_rejects_worker_limit_smaller_than_active_sku_groups():
    # Ample host RAM (128 GiB) with a worker cap of 1 across 2 active GPU SKU groups must report
    # the worker-limit conflict explicitly rather than raising a misleading MemoryError.
    resources = [compile_pool.CompilerResources(1, 128 << 30, 1, 32 << 30, 8 << 30)] * 4
    groups = [MAXQ, MAXQ, WORKSTATION, WORKSTATION]
    with pytest.raises(ValueError, match="2 active compiler groups but worker limit 1"):
        compile_pool.allocate_workers(resources, [2, 2, 2, 2], ["host"] * 4, groups=groups)


def test_cached_sku_withholds_workers_so_compiling_sku_receives_host_budget(tmp_path):
    # MAXQ ranks are fully cached; WORKSTATION ranks compile under a 1-worker (40 GiB) host budget.
    identities = ((MAXQ, (12, 0)), (MAXQ, (12, 0)), (WORKSTATION, (12, 0)), (WORKSTATION, (12, 0)))
    results, artifacts = _run_prepare(tmp_path, identities, available_gib=40, precached_skus=(MAXQ,))
    for rank in range(4):
        status, selected, _, _ = results[rank]
        assert status == "ok", selected
        assert selected == list("abcd")
    assert results[0][2] == []
    assert results[1][2] == []
    assert results[2][2] == [2, 2, 3, 3]
    assert results[3][2] == []
    assert len(artifacts[MAXQ]) == 4
    assert len(artifacts[WORKSTATION]) == 4


def test_two_host_mixed_sku_share_artifacts_isolates_foreign_cache_roots(tmp_path):
    identities = ((MAXQ, (12, 0)), (WORKSTATION, (12, 0)))
    hosts = ("host_a", "host_b")
    results, artifacts = _run_prepare(tmp_path, identities, hosts=hosts)
    for rank in range(2):
        status, selected, _, variant_names = results[rank]
        assert status == "ok", selected
        assert selected == list("abcd")
        assert set(variant_names) == {f"{name}.shared" for name in "abcd"}
    maxq_dir = _sku_root(Path("forwards"), MAXQ).name
    ws_dir = _sku_root(Path("forwards"), WORKSTATION).name
    assert not (tmp_path / "forwards" / "host_a" / "forwards" / ws_dir).exists()
    assert not (tmp_path / "forwards" / "host_b" / "forwards" / maxq_dir).exists()
    assert len(artifacts["host_a"]) == 4
    assert all(entry.startswith(f"{maxq_dir}/") for entry in artifacts["host_a"])
    assert len(artifacts["host_b"]) == 4
    assert all(entry.startswith(f"{ws_dir}/") for entry in artifacts["host_b"])


def _lock_rank(rank, world, store, roots, outcome):
    import torch.distributed as dist

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root = roots[rank]
        coordinator = SimpleNamespace(group=dist.group.WORLD, ranks=tuple(range(world)), hosts=("host",) * world)
        with cache._publication_lock(coordinator):
            dist.barrier(group=dist.group.WORLD)
            locked = {}
            if rank == 0:
                for path in sorted(set(roots)):
                    probe = FileLock(path / "publication.lock", timeout=0)
                    try:
                        probe.acquire()
                    except Timeout:
                        locked[path.name] = True
                    else:
                        probe.release()
                        locked[path.name] = False
            dist.barrier(group=dist.group.WORLD)
        outcome.put((rank, ("ok", locked)))
    except Exception as error:  # noqa: BLE001 - Parent inspects rank failures.
        outcome.put((rank, ("error", f"{type(error).__name__}: {error}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_publication_lock_acquires_every_distinct_cache_root_on_same_host(tmp_path):
    context = multiprocessing.get_context("fork")
    roots = (tmp_path / "maxq", tmp_path / "workstation", tmp_path / "maxq", tmp_path / "workstation")
    outcome = context.Queue()
    processes = [
        context.Process(target=_lock_rank, args=(rank, 4, tmp_path / "store", roots, outcome))
        for rank in range(4)
    ]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=60) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        assert results[0] == ("ok", {"maxq": True, "workstation": True})
        assert all(status == "ok" for status, _ in results.values())
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def test_homogeneous_gpus_preserve_unsuffixed_forward_sharing(tmp_path):
    identities = ((WORKSTATION, (12, 0)), (WORKSTATION, (12, 0)))
    results, artifacts = _run_prepare(tmp_path, identities)
    all_variants = set()
    for rank in range(2):
        status, selected, _, variant_names = results[rank]
        assert status == "ok", selected
        assert selected == list("abcd")
        all_variants.update(variant_names)
    # Homogeneous ranks share four un-suffixed compiled artifacts across the group.
    assert artifacts[WORKSTATION] == _expected_bin_names(_sku_root(tmp_path / "forwards", WORKSTATION))
    assert all_variants == {f"{name}.shared" for name in "abcd"}


@pytest.mark.parametrize("second_identity", [("NVIDIA GB10", (12, 1)), ("", None)])
def test_cross_architecture_ranks_are_rejected_before_forward_sharing(tmp_path, second_identity):
    identities = ((WORKSTATION, (12, 0)), second_identity)
    results, artifacts = _run_prepare(tmp_path, identities)
    for rank in range(2):
        status, detail = results[rank]
        assert status == "error"
        assert "incompatible CUDA architectures" in detail
    assert all(files == [] for files in artifacts.values())


def _stub_inductor_warm(monkeypatch, gpu_name, capability, gathered_variants, gathered_actual):
    monkeypatch.setattr(inductor_tuning, "cuda_device_identity", lambda device: (gpu_name, capability))
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: SimpleNamespace(synchronize=lambda: None))
    selections = inductor_tuning.InductorSelections("cpu")
    gather_replies = iter([gathered_variants, [None], [(True,)], [None], [None], gathered_actual])
    recorded_gathers = []

    def fake_gather(value):
        recorded_gathers.append(value)
        return next(gather_replies)

    selections._gather = fake_gather
    selections._reconcile_identities = lambda bindings: set()
    callable_bound = type("_Bound", (), {"owner": _Forward("shared"), "__call__": lambda self: None})()
    selections.forwards[id(callable_bound)] = (SimpleNamespace(_tuning_frozen=False), None, {})
    return selections, callable_bound, recorded_gathers


def test_inductor_warm_accepts_distinct_inventories_for_mixed_sku_same_architecture(monkeypatch):
    selections, bound, recorded = _stub_inductor_warm(
        monkeypatch,
        MAXQ,
        (12, 0),
        [
            (("shared", MAXQ), ["kernel_maxq"]),
            (("shared", WORKSTATION), ["kernel_ws"]),
        ],
        [(MAXQ, {}), (WORKSTATION, {})],
    )
    selections.warm(bound, nullcontext)
    assert recorded[0] == (("shared", MAXQ), [])


def test_inductor_warm_rejects_same_sku_inventory_mismatch(monkeypatch):
    selections, bound, recorded = _stub_inductor_warm(
        monkeypatch,
        MAXQ,
        (12, 0),
        [
            (("shared", MAXQ), ["kernel_a"]),
            (("shared", MAXQ), ["kernel_b"]),
        ],
        [(MAXQ, {}), (MAXQ, {})],
    )
    with pytest.raises(RuntimeError, match="different Inductor kernels"):
        selections.warm(bound, nullcontext)
    assert recorded[0] == (("shared", MAXQ), [])


def _distinct_root_share_worker(rank, world, store, roots, scopes, payloads, outcome):
    import torch.distributed as dist

    try:
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        root = Path(roots[rank])
        root.mkdir(parents=True, exist_ok=True)
        owned = [[] for _ in range(world)]
        for rel_name, content in payloads[rank].items():
            target = root / rel_name
            target.write_bytes(content)
            owned[rank].append(rel_name)
        dist.barrier()
        aot._share_artifacts(owned, dist.group.WORLD, tuple(range(world)), root=root, scope=scopes[rank])
        contents = {p.name: p.read_bytes() for p in sorted(root.glob("*.bin"))}
        outcome.put((rank, ("ok", contents)))
    except Exception as error:  # noqa: BLE001
        outcome.put((rank, ("error", f"{type(error).__name__}: {error}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_share_artifacts_distinct_absolute_roots_shares_same_sku_and_isolates_colliding_skus(tmp_path):
    context = multiprocessing.get_context("fork")
    # Ranks 0 and 1 share MAXQ across distinct absolute directories (/alice/... vs /bob/...);
    # Rank 2 is WORKSTATION with a colliding relative filename ("shared.bin") and distinct bytes.
    maxq_scope = _sku_root(Path("forwards"), MAXQ).name
    ws_scope = _sku_root(Path("forwards"), WORKSTATION).name
    roots = (
        tmp_path / "alice_home" / "forwards" / maxq_scope,
        tmp_path / "bob_home" / "forwards" / maxq_scope,
        tmp_path / "carol_home" / "forwards" / ws_scope,
    )
    scopes = (maxq_scope, maxq_scope, ws_scope)
    payloads = (
        {"shared.bin": b"maxq-shared-bytes", "only_r0.bin": b"maxq-r0-bytes"},
        {"only_r1.bin": b"maxq-r1-bytes"},
        {"shared.bin": b"workstation-shared-bytes", "only_ws.bin": b"ws-bytes"},
    )
    outcome = context.Queue()
    processes = [
        context.Process(
            target=_distinct_root_share_worker,
            args=(rank, 3, tmp_path / "store_share", roots, scopes, payloads, outcome),
        )
        for rank in range(3)
    ]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=60) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        expected_maxq = {
            "shared.bin": b"maxq-shared-bytes",
            "only_r0.bin": b"maxq-r0-bytes",
            "only_r1.bin": b"maxq-r1-bytes",
        }
        assert results[0] == ("ok", expected_maxq)
        assert results[1] == ("ok", expected_maxq)
        # Workstation rank keeps its own colliding shared.bin untouched and receives no MAXQ files.
        assert results[2] == ("ok", {"shared.bin": b"workstation-shared-bytes", "only_ws.bin": b"ws-bytes"})
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


class _FakeConfig:
    def __init__(self, label):
        self.label = label


class _FakeKernel:
    def __init__(self, cubin_raw):
        self.cubin_raw = cubin_raw


class _FakeResult:
    def __init__(self, label, cubin_raw):
        self.config = _FakeConfig(label)
        self.kernel = _FakeKernel(cubin_raw)


class _FakeTuner:
    def __init__(self, label, cubin_raw):
        self.selected = _FakeResult(label, cubin_raw)
        self.compile_results = [self.selected]

    def autotune_to_one_config(self, *args, **kwargs):
        return self.selected

    def _combo_sequential_autotune(self, *args, **kwargs):
        return self.selected

    def coordinate_descent_tuning(self, *args, **kwargs):
        return self.selected

    def bench(self, *args, **kwargs):
        return 0.0

    def _precompile_config(self, *args, **kwargs):
        return self.selected


def _reconcile_rank_worker(rank, world, store, gpu_names, initial_winners, outcome):
    import torch.distributed as dist

    try:
        inductor_tuning.cuda_device_identity = lambda device: (gpu_names[rank], (12, 0))
        inductor_tuning._selected = lambda tuner: tuner.selected

        def fake_install(tuner, encoded):
            import pickle
            tuner.selected = pickle.loads(encoded)

        inductor_tuning._install = fake_install
        torch.cuda.current_stream = lambda device: SimpleNamespace(synchronize=lambda: None)

        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        coordinator = SimpleNamespace(group=dist.group.WORLD, ranks=tuple(range(world)))
        selections = inductor_tuning.InductorSelections("cpu", coordinator=coordinator)
        label, cubin = initial_winners[rank]
        tuner = _FakeTuner(label, cubin)
        identity = "shared_triton_kernel_id"
        selections.instances[identity] = {id(tuner): tuner}
        bindings = {"cache_key_0": (identity, None, tuner)}
        bound = type("_Bound", (), {"owner": _Forward("shared"), "__call__": lambda self: None})()
        selections.forwards[id(bound)] = (SimpleNamespace(_tuning_frozen=False), None, bindings)
        selections.warm(bound, nullcontext)
        outcome.put((rank, ("ok", tuner.selected.config.label, tuner.selected.kernel.cubin_raw, sorted(selections.winners))))
    except Exception as error:  # noqa: BLE001
        outcome.put((rank, ("error", f"{type(error).__name__}: {error}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_inductor_reconcile_isolates_winners_per_gpu_sku_with_shared_kernel_identity(tmp_path):
    context = multiprocessing.get_context("fork")
    # Ranks 0 & 2 are MAXQ; ranks 1 & 3 are WORKSTATION. All four emit the same kernel identity,
    # with distinct per-rank initial selections. _reconcile_identities must elect rank 0's winner
    # for MAXQ (ranks 0 & 2) and rank 1's winner for WORKSTATION (ranks 1 & 3) without cross-SKU bleed.
    gpu_names = (MAXQ, WORKSTATION, MAXQ, WORKSTATION)
    initial_winners = (
        ("maxq_r0", b"cubin_maxq_r0"),
        ("ws_r1", b"cubin_ws_r1"),
        ("maxq_r2_divergent", b"cubin_maxq_r2"),
        ("ws_r3_divergent", b"cubin_ws_r3"),
    )
    outcome = context.Queue()
    processes = [
        context.Process(
            target=_reconcile_rank_worker,
            args=(rank, 4, tmp_path / "store_reconcile", gpu_names, initial_winners, outcome),
        )
        for rank in range(4)
    ]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=60) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        expected_keys = sorted([(MAXQ, "shared_triton_kernel_id"), (WORKSTATION, "shared_triton_kernel_id")])
        assert results[0] == ("ok", "maxq_r0", b"cubin_maxq_r0", expected_keys)
        assert results[2] == ("ok", "maxq_r0", b"cubin_maxq_r0", expected_keys)
        assert results[1] == ("ok", "ws_r1", b"cubin_ws_r1", expected_keys)
        assert results[3] == ("ok", "ws_r1", b"cubin_ws_r1", expected_keys)
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)


def _mismatched_root_worker(rank, world, store, roots, outcome):
    import torch.distributed as dist

    try:
        inductor_tuning.cuda_device_identity = lambda device: (WORKSTATION, (12, 0))
        dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world)
        cache = aot.ForwardCache.__new__(aot.ForwardCache)
        cache.root = Path(roots[rank])
        cache.device = "cpu"
        cache.headroom_bytes = 0
        cache.options = aot.MappingProxyType({})
        cache.compile_workers = None
        cache.lock_gpu_clocks = False
        coordinator = SimpleNamespace(
            group=dist.group.WORLD,
            ranks=tuple(range(world)),
            hosts=("host_a", "host_b"),
            spans_hosts=True,
            local_ranks=1,
            barrier=lambda key, ranks: dist.monitored_barrier(group=dist.group.WORLD),
        )
        cache._prepare_ranks(
            {"a": _Forward("shared")},
            {"a": "a"},
            coordinator,
            progress=None,
            materialize=lambda: None,
            warmup=nullcontext,
            before_run=None,
        )
        outcome.put((rank, ("ok", None)))
    except Exception as error:  # noqa: BLE001
        outcome.put((rank, ("error", f"{type(error).__name__}: {error}")))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_same_gpu_sku_with_mismatched_cache_roots_is_rejected(tmp_path):
    context = multiprocessing.get_context("fork")
    roots = (tmp_path / "host_a" / "scope_v1", tmp_path / "host_b" / "scope_v2")
    for root in roots:
        root.mkdir(parents=True)
    outcome = context.Queue()
    processes = [
        context.Process(target=_mismatched_root_worker, args=(rank, 2, tmp_path / "store_mismatch", roots, outcome))
        for rank in range(2)
    ]
    try:
        for process in processes:
            process.start()
        results = dict(outcome.get(timeout=60) for _ in processes)
        for process in processes:
            process.join(timeout=30)
            assert process.exitcode == 0
        for rank in range(2):
            status, detail = results[rank]
            assert status == "error"
            assert "incompatible forward cache roots" in detail
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=30)
