# SPDX-License-Identifier: Apache-2.0
"""Partial tensor-parallel tuning compares complete local components before distributing a race."""

from types import SimpleNamespace

import pytest
import torch
from b12x._lib.compile_pool import CompileJob
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import DetectedDevice, DeviceIdentity, Knob, MemoryRequirements, Plan, TuningContract

from ignition.preparation.collectives import CollectivePreparation
from ignition.preparation.tuning_shards import component_key, local_components, materialization_key


DEVICE = DetectedDevice(0, DeviceIdentity('nvidia', (12, 0), 188, 'RTX PRO 6000 Blackwell'))


def request(name, size, *, dependencies=(), memory=0, factory_value=0, shared=False, override=None,
            component_id='test.projection'):
    contract = TuningContract(component_id=component_id, query_schema_version=1, config_schema_version=1,
        query_fields=frozenset({'size'}), config_fields=frozenset({'width'}),
        encode_query=lambda q: {'size': q}, encode_config=lambda c: {'width': c}, decode_config=lambda d: d['width'],
        validate_query=lambda q, d: None, validate_config=lambda q, c, d: None, default_config=lambda q, d: 1,
        knobs=(Knob(name='width', values=(1, 2)),))
    plan = Plan(contract=contract, query=size, shared=shared, override=override,
        _compile_jobs=lambda c, d: (CompileJob.create('example:compile', size, c, factory_value if c == 2 else 0),),
        _memory_requirements=lambda c, d: MemoryRequirements(scratch=(
            ScratchBufferSpec(name='tiles', shape=(size + (memory if c == 2 else 0),), dtype=torch.uint8, device=torch.device('cuda', d.ordinal)),)),
        _materialize=lambda s, d: s.config)
    return plan.request(name=name, dependencies=dependencies, prepare_call=lambda s: None,
        benchmark_call=lambda s: None)


def test_local_components_keep_aliases_dependencies_and_collective_neighbors():
    from dataclasses import replace
    a, b, alias = request('input', 32), request('consume', 64, dependencies=('input',)), request('input-alias', 32)
    collective = replace(request('exchange', 128), collective=SimpleNamespace(ranks=(0,1)))
    downstream = request('after-exchange', 256, dependencies=('exchange',))
    groups = local_components((b, downstream, collective, alias, a))
    assert [[r.name for r in group] for group in groups] == [['consume', 'input', 'input-alias']]
    assert component_key(groups[0]) == component_key(local_components((a, alias, b))[0])
    unequal_input = request('input', 48)
    assert component_key(groups[0]) != component_key(local_components((unequal_input, b))[0])
    with pytest.raises(ValueError, match='missing'):
        local_components((request('broken', 32, dependencies=('missing',)),))


def test_component_keys_include_pins_and_every_candidate_binding():
    def key(**kwargs):
        return component_key([request('projection', 32, **kwargs)])
    assert key(override=2) != key()
    assert key(shared=True) != key()
    session=SimpleNamespace(device=DEVICE)
    fingerprint=lambda **kwargs: materialization_key(session, [request('projection',32,**kwargs)])
    assert fingerprint(memory=4) != fingerprint()
    assert fingerprint(factory_value=8) != fingerprint()
    shared=''.join(['repeated', ' factory argument'])
    assert fingerprint(factory_value=(shared,shared)) == fingerprint(factory_value=(shared,(' '+shared)[1:]))


def test_metadata_failure_is_reported_from_the_failing_rank(monkeypatch):
    coordinator=object.__new__(CollectivePreparation)
    coordinator.group,coordinator.ranks=object(),(2,5)
    def gather(output,local,*,group):
        assert group is coordinator.group
        output[:] = [('ok',None),local]
    monkeypatch.setattr(torch.distributed,'all_gather_object',gather)
    def fail():
        raise ValueError('invalid dependency')
    with pytest.raises(RuntimeError,match='5.*ValueError: invalid dependency') as error:
        coordinator.gather_tuning_metadata(fail)
    assert isinstance(error.value.__cause__,ValueError)


def _gloo_mixed_batch_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        shard_history = []
        prepared_calls = []

        class _FakeSession:
            _coordinator = coordinator
            device = DEVICE
            autotune = True

            def configure_tuning_shard(self, shard_rank, shard_ranks):
                shard_history.append((shard_rank, tuple(shard_ranks)))

            def _prepare_job(self, reqs, *, progress, autotune):
                names = tuple(r.name for r in reqs)
                prepared_calls.append(("local", names))
                closed = []
                return SimpleNamespace(names=names, closed=closed, close=lambda: closed.append(True))

        session = _FakeSession()
        orig_prepare = coordinator.prepare

        def fake_prepare(sess, reqs, *, progress, autotune):
            names = tuple(r.name for r in reqs)
            prepared_calls.append(("sharded", names))
            return SimpleNamespace(names=names, close=lambda: None)

        coordinator.prepare = fake_prepare
        try:
            common = request("shared_proj", 32)
            reqs = (common, request("rank0_only", 64)) if rank == 0 else (common,)
            batches = RecordedPreparationSession._mixed_tuning_batches(session, reqs)
            assert [(tuple(r.name for r in b), mode) for b, mode in batches] == [
                (("shared_proj",), "sharded"),
                ((("rank0_only",) if rank == 0 else ()), "independent"),
            ]
            results = [RecordedPreparationSession._prepare_mixed_batch(session, b, mode, None)
                       for b, mode in batches]
            assert shard_history == [(rank, (0, 1)), (0, (0,))]
            assert results[0].names == ("shared_proj",)
            assert (results[1].names == ("rank0_only",)) if rank == 0 else (results[1] is None)

            # Failure on rank 0 during an independent remainder propagates to rank 1 and closes peer result.
            def fail_on_rank1(reqs_inner, *, progress, autotune):
                if rank == 1:
                    raise ValueError("remainder boom")
                closed = []
                res = SimpleNamespace(names=tuple(r.name for r in reqs_inner), closed=closed,
                                      close=lambda: closed.append(True))
                prepared_calls.append(("cleanup_target", res))
                return res

            session._prepare_job = fail_on_rank1
            with pytest.raises(RuntimeError, match="1.*ValueError: remainder boom"):
                RecordedPreparationSession._prepare_mixed_batch(
                    session, (request("fail_rem", 16),), "independent", None)
            if rank == 0:
                target = next(v for tag, v in prepared_calls if tag == "cleanup_target")
                assert target.closed == [True]
        finally:
            coordinator.prepare = orig_prepare
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_mixed_tuning_batches_shard_common_components_and_run_remainders_over_gloo(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "gloo_store"
    procs = [ctx.Process(target=_gloo_mixed_batch_worker, args=(rank, str(store), queue)) for rank in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0, 0]
    results = dict(queue.get(timeout=5) for _ in range(2))
    assert results == {0: "ok", 1: "ok"}


def test_sharded_multihost_tune_shares_cache_and_reconciles_divergent_selections(monkeypatch):
    from contextlib import nullcontext
    import torch.distributed as dist
    from ignition.preparation.tuning import RecordedPreparationSession

    req = request("decode1.layer0.moe.experts", 32)
    object.__setattr__(
        req.plan,
        "_prepared",
        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=1)),
    )
    events = []
    shard_calls = []

    class _FakeCoordinator:
        ranks = (0, 1)
        local_ranks = 1
        spans_hosts = True
        group = object()

        def same_on_every_rank(self, value):
            return True

        def gather_tuning_metadata(self, compute):
            return [compute()] * len(self.ranks)

        def share_selections(self, cache, *, device=None):
            events.append(("share_selections", cache, device))

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("prepare", bool(selected_configs), shard_calls[-1] if shard_calls else None))
            if selected_configs:
                for plan, config in selected_configs.items():
                    object.__setattr__(
                        plan,
                        "_prepared",
                        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=config)),
                    )
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        def reconcile_selections(self, requests):
            events.append(("reconcile_selections", len(requests)))
            return {req.plan: 2}, True

        def agree_selections(self, selections):
            events.append(("agree_selections", [item["config"] for item in selections]))

    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name="GB10", is_integrated=False, major=12, minor=1),
    )
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.tuning_limits", lambda *a, **kw: (1, 1 << 20))

    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._recorded_requests = {req.name: req}
    session.is_cancelled = lambda: False
    session.tuning_replica = None
    session._replica_coordinator = None
    session.autotune = True
    session._coordinator = _FakeCoordinator()
    session.device = DEVICE
    session.selection_cache = lambda: "rank-cache"
    session.configure_tuning_shard = lambda rank, ranks: shard_calls.append((rank, tuple(ranks)))
    session._reserve_scratch = lambda reqs: {}
    session.requested_compile_workers = None
    session.compile_workers = 1
    session.configure_compile_workers = lambda count: None
    session.headroom_bytes = 0
    session.race_budget = None
    session.lock_gpu_clocks = False
    session._scratch_arena = None
    session._finalizers = []
    session.synchronize = lambda: None
    session._workload_schema = 1
    session.namespace = SimpleNamespace(to_dict=lambda: {})
    session.autotune_effort = "default"
    session.native_dense_activations = False
    session._benchmark_resources = {}
    session._benchmark_restorers = {}
    session._restore_benchmark_resources = lambda: None
    session._search_limits = {}

    session.tune()

    assert ("share_selections", "rank-cache", DEVICE) in events
    assert ("reconcile_selections", 1) in events
    assert ("prepare", True, (0, (0,))) in events
    assert ("agree_selections", [{"width": 2}]) in events
    assert shard_calls == [(1, (0, 1)), (0, (0,)), (1, (0, 1))]


def _gloo_reconcile_divergent_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Same request name, divergent portable declaration across ranks (size=32 vs size=48)
        # and different selected configs (1 on rank 0, 2 on rank 1).
        divergent = request("decode1.layer10.moe.experts", 32 if rank == 0 else 48)
        object.__setattr__(
            divergent.plan,
            "_prepared",
            SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=1 if rank == 0 else 2)),
        )
        # Different request name across ranks, matching portable declaration (size=64).
        aliased = request(f"rank{rank}.shared_decl", 64)
        object.__setattr__(
            aliased.plan,
            "_prepared",
            SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=1 if rank == 0 else 2)),
        )
        configs, changed = coordinator.reconcile_selections((divergent, aliased))
        assert changed is True
        if rank == 0:
            assert configs == {}
        else:
            assert configs == {divergent.plan: 1, aliased.plan: 1}
            for plan, cfg in configs.items():
                object.__setattr__(
                    plan,
                    "_prepared",
                    SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=cfg)),
                )
        # Once ranks agree on configs (even with divergent declarations), reconcile_selections is a no-op.
        configs_after, changed_after = coordinator.reconcile_selections((divergent, aliased))
        assert changed_after is False
        assert configs_after == {}
        # After adopting rank zero's config, agree_selections passes for the divergent request name.
        coordinator.agree_selections([
            {"name": divergent.name, "component": divergent.plan.component_id,
             "config": divergent.plan.contract.config_payload(divergent.plan.selection.config).to_dict()}
        ])
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_matches_divergent_declarations_by_request_name(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "gloo_reconcile_store"
    procs = [ctx.Process(target=_gloo_reconcile_divergent_worker, args=(rank, str(store), queue))
             for rank in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0, 0]
    results = dict(queue.get(timeout=5) for _ in range(2))
    assert results == {0: "ok", 1: "ok"}


def _set_plan_config(plan, config):
    object.__setattr__(
        plan,
        "_prepared",
        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=config)),
    )


def _selection_entries(requests):
    return [
        {
            "name": req.name,
            "component": req.plan.component_id,
            "config": req.plan.contract.config_payload(req.plan.selection.config).to_dict(),
        }
        for req in requests
    ]


def _run_gloo_workers(worker, world_size, tmp_path, store_name):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / store_name
    procs = [ctx.Process(target=worker, args=(rank, str(store), queue)) for rank in range(world_size)]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
    assert [proc.exitcode for proc in procs] == [0] * world_size
    results = dict(queue.get(timeout=5) for _ in range(world_size))
    assert results == dict.fromkeys(range(world_size), "ok")


def _gloo_reconcile_rotated_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Rotated per-rank declarations: the same request name maps to different portable
        # declarations across ranks, while both declarations are shared across the world.
        req_a = request("prefill.stage_a", 32 if rank == 0 else 64)
        req_b = request("prefill.stage_b", 64 if rank == 0 else 32)
        _set_plan_config(req_a.plan, 1 if rank == 0 else 9)
        _set_plan_config(req_b.plan, 2 if rank == 0 else 8)
        configs, changed = coordinator.reconcile_selections((req_a, req_b))
        assert changed is True
        if rank == 0:
            assert configs == {}
        else:
            # Rank 1's req_a (decl=64) adopts rank 0's decl=64 config (2),
            # and rank 1's req_b (decl=32) adopts rank 0's decl=32 config (1).
            assert configs == {req_a.plan: 2, req_b.plan: 1}
        # Before adopting the reconciled configs, agree_selections rejects intra-cohort
        # disagreement (rank 0 decl=64 has config 2 while rank 1 decl=64 has config 9).
        try:
            coordinator.agree_selections(_selection_entries((req_a, req_b)))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreement within a rotated decl_key cohort")
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        configs_after, changed_after = coordinator.reconcile_selections((req_a, req_b))
        assert changed_after is False
        assert configs_after == {}
        # Once each decl_key cohort matches, agree_selections passes.
        coordinator.agree_selections(_selection_entries((req_a, req_b)))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_reconciles_rotated_declarations_by_decl_key(tmp_path):
    _run_gloo_workers(_gloo_reconcile_rotated_worker, 2, tmp_path, "gloo_reconcile_rotated_store")


def _gloo_reconcile_partially_shared_divergent_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: layer0.proj places decl size=32 into global common_decl, while layer10.proj
        # carries divergent declarations (32 vs rank-unique 48). layer10.proj must still
        # reconcile by request name to rank 0's config without raising ValueError.
        layer0 = request("layer0.proj", 32)
        layer10 = request("layer10.proj", 32 if rank == 0 else 48)
        _set_plan_config(layer0.plan, 1)
        _set_plan_config(layer10.plan, 1 if rank == 0 else 2)
        configs, changed = coordinator.reconcile_selections((layer0, layer10))
        assert changed is True
        assert configs == ({} if rank == 0 else {layer10.plan: 1})
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((layer0, layer10)) == ({}, False)
        coordinator.agree_selections(_selection_entries((layer0, layer10)))

        # Case 2: stage_a has (32 vs rank-unique 48) while rank 1 also carries stage_b(32).
        # stage_a reconciles by request name to rank 0's config; stage_b reconciles by decl=32.
        stage_a = request("stage_a", 32 if rank == 0 else 48)
        _set_plan_config(stage_a.plan, 1 if rank == 0 else 2)
        reqs = (stage_a,)
        if rank == 1:
            stage_b = request("stage_b", 32)
            _set_plan_config(stage_b.plan, 2)
            reqs = (stage_a, stage_b)
        configs2, changed2 = coordinator.reconcile_selections(reqs)
        assert changed2 is True
        if rank == 0:
            assert configs2 == {}
        else:
            assert configs2 == {stage_a.plan: 1, stage_b.plan: 1}
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_preserves_name_key_reconciliation_for_partially_shared_decls(tmp_path):
    _run_gloo_workers(
        _gloo_reconcile_partially_shared_divergent_worker,
        2,
        tmp_path,
        "gloo_reconcile_partially_shared_store",
    )


def _gloo_reconcile_three_rank_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: 3-rank layer-rotated (3, 3, 2) pattern across layer % 3 (matching unpadded
        # TP=3 attention group partitions: two 24-head ranks at size=3072, one 16-head rank
        # at size=2048 per layer). Every declaration appears on all 3 ranks across layers.
        l0 = request("layer0.attn", 2048 if rank == 2 else 3072)
        l1 = request("layer1.attn", 2048 if rank == 1 else 3072)
        l2 = request("layer2.attn", 2048 if rank == 0 else 3072)
        _set_plan_config(l0.plan, 1 if rank == 0 else (9 if rank == 1 else 7))
        _set_plan_config(l1.plan, 1 if rank == 0 else (8 if rank == 1 else 9))
        _set_plan_config(l2.plan, 2 if rank == 0 else 6)
        configs, changed = coordinator.reconcile_selections((l0, l1, l2))
        assert changed is True
        if rank == 0:
            assert configs == {}
        elif rank == 1:
            assert configs == {l0.plan: 1, l1.plan: 2, l2.plan: 1}
        else:
            assert configs == {l0.plan: 2, l1.plan: 1, l2.plan: 1}
        try:
            coordinator.agree_selections(_selection_entries((l0, l1, l2)))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreement across 3-rank rotated cohorts")
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((l0, l1, l2)) == ({}, False)
        coordinator.agree_selections(_selection_entries((l0, l1, l2)))

        # Case 2: 3-rank asymmetric uneven tail without rotation: ranks 0 and 1 carry size=32
        # while rank 2 carries rank-unique size=99. Preserves request-name reconciliation so
        # every rank adopts rank 0's config cleanly without leaving rank 2 unreconciled.
        tail = request("tail.stage", 32 if rank < 2 else 99)
        _set_plan_config(tail.plan, rank + 1)
        tail_configs, tail_changed = coordinator.reconcile_selections((tail,))
        assert tail_changed is True
        assert tail_configs == ({} if rank == 0 else {tail.plan: 1})
        for plan, cfg in tail_configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((tail,)) == ({}, False)
        coordinator.agree_selections(_selection_entries((tail,)))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_handles_three_rank_rotated_and_asymmetric_catalogs(tmp_path):
    _run_gloo_workers(_gloo_reconcile_three_rank_worker, 3, tmp_path, "gloo_reconcile_three_rank_store")


def _gloo_agree_unequal_rotated_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: ranks 0 and 1 share rotated stage_a/stage_b while rank 2 omits both.
        # agree_selections must accept converged cohorts without falsely falling back.
        if rank < 2:
            req_a = request("stage_a", 32 if rank == 0 else 64)
            req_b = request("stage_b", 64 if rank == 0 else 32)
            _set_plan_config(req_a.plan, 1 if rank == 0 else 2)
            _set_plan_config(req_b.plan, 2 if rank == 0 else 1)
            reqs = (req_a, req_b)
        else:
            other = request("other", 99)
            _set_plan_config(other.plan, 3)
            reqs = (other,)
        assert coordinator.reconcile_selections(reqs) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs))

        # Case 2: rank 0 omits the rotated requests while ranks 1 and 2 disagree on both
        # cohorts. agree_selections must flag the mismatch cooperatively on every rank
        # (including rank 0) instead of stranding rank 0 at a later barrier.
        if rank == 0:
            other2 = request("other", 99)
            _set_plan_config(other2.plan, 3)
            reqs2 = (other2,)
        else:
            req_a2 = request("stage_a", 32 if rank == 1 else 64)
            req_b2 = request("stage_b", 64 if rank == 1 else 32)
            _set_plan_config(req_a2.plan, 1 if rank == 1 else 99)
            _set_plan_config(req_b2.plan, 2 if rank == 1 else 88)
            reqs2 = (req_a2, req_b2)
        configs2, changed2 = coordinator.reconcile_selections(reqs2)
        assert changed2 is True
        try:
            coordinator.agree_selections(_selection_entries(reqs2))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must flag rotated cohort mismatch on every rank")
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs2) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs2))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_agree_selections_handles_unequal_catalogs_with_rotated_cohorts(tmp_path):
    _run_gloo_workers(_gloo_agree_unequal_rotated_worker, 3, tmp_path, "gloo_agree_unequal_rotated_store")


def _gloo_agree_cohort_peers_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # Case 1: non-divergent requests (layer0, layer1) supply common_decl entries for a
        # single divergent request (shared_slot). Before adopting reconciled configs,
        # agree_selections must compare shared_slot against layer0/layer1 and reject.
        layer0 = request("layer0", 32)
        layer1 = request("layer1", 64)
        shared_slot = request("shared_slot", 32 if rank == 0 else 64)
        _set_plan_config(layer0.plan, 1)
        _set_plan_config(layer1.plan, 2)
        _set_plan_config(shared_slot.plan, 10 if rank == 0 else 20)
        reqs1 = (layer0, layer1, shared_slot)
        configs1, changed1 = coordinator.reconcile_selections(reqs1)
        assert changed1 is True
        assert configs1 == ({shared_slot.plan: 1} if rank == 0 else {shared_slot.plan: 2})
        try:
            coordinator.agree_selections(_selection_entries(reqs1))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must validate shared_slot against non-divergent cohort peers")
        for plan, cfg in configs1.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs1) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs1))

        # Case 2: rank-unique peer request names (rank0_only, rank1_only) supply common_decl
        # entries for divergent stage_a. agree_selections must catch disagreement across the
        # cross-name cohort before adoption and pass after adoption.
        stage_a = request("stage_a", 32 if rank == 0 else 64)
        peer_only = request(f"rank{rank}_only", 64 if rank == 0 else 32)
        _set_plan_config(stage_a.plan, 1 if rank == 0 else 9)
        _set_plan_config(peer_only.plan, 2 if rank == 0 else 8)
        reqs2 = (stage_a, peer_only)
        configs2, changed2 = coordinator.reconcile_selections(reqs2)
        assert changed2 is True
        assert configs2 == ({} if rank == 0 else {stage_a.plan: 2, peer_only.plan: 1})
        try:
            coordinator.agree_selections(_selection_entries(reqs2))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must validate stage_a against rank-unique cohort peers")
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs2) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs2))

        # Case 3: an unrelated non-divergent common_name request that intentionally kept a
        # different chosen_name config than chosen_decl must not trigger a false cohort failure.
        rot_a = request("rot_a", 32 if rank == 0 else 64)
        rot_b = request("rot_b", 64 if rank == 0 else 32)
        pinned = request("pinned", 32)
        _set_plan_config(rot_a.plan, 10 if rank == 0 else 20)
        _set_plan_config(rot_b.plan, 20 if rank == 0 else 10)
        _set_plan_config(pinned.plan, 1)
        reqs3 = (rot_a, rot_b, pinned)
        assert coordinator.reconcile_selections(reqs3) == ({}, False)
        coordinator.agree_selections(_selection_entries(reqs3))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_agree_selections_validates_non_divergent_and_rank_unique_cohort_peers(tmp_path):
    _run_gloo_workers(_gloo_agree_cohort_peers_worker, 2, tmp_path, "gloo_agree_cohort_peers_store")


def _gloo_reconcile_composite_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from b12x.preparation import CompositePlan

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)

        def make_composite(name, base_size, cfg1, cfg4):
            child1 = request(f"{name}.v1", base_size, component_id="test.composite.child_a").plan
            child4 = request(f"{name}.v4", base_size + 4, component_id="test.composite.child_b").plan
            _set_plan_config(child1, cfg1)
            _set_plan_config(child4, cfg4)
            plan = CompositePlan(
                component_id="test.composite.parent",
                capacity_metadata={"bucket": base_size},
                variants={1: child1, 4: child4},
                _assemble=lambda items, device: items,
            )
            return plan.request(
                name=name,
                prepare_calls={1: lambda s: None, 4: lambda s: None},
            )

        def composite_entries(reqs):
            return [
                {
                    "name": req.name,
                    "component": req.plan.component_id,
                    "config": {
                        str(count): child.contract.config_payload(child.selection.config).to_dict()
                        for count, child in req.plan.variants.items()
                    },
                }
                for req in reqs
            ]

        comp_a = make_composite(
            "prefill.comp_a",
            32 if rank == 0 else 64,
            1 if rank == 0 else 9,
            2 if rank == 0 else 8,
        )
        comp_b = make_composite(
            "prefill.comp_b",
            64 if rank == 0 else 32,
            3 if rank == 0 else 7,
            4 if rank == 0 else 6,
        )
        configs, changed = coordinator.reconcile_selections((comp_a, comp_b))
        assert changed is True
        if rank == 0:
            assert configs == {}
        else:
            assert configs == {
                comp_a.plan.variants[1]: 3,
                comp_a.plan.variants[4]: 4,
                comp_b.plan.variants[1]: 1,
                comp_b.plan.variants[4]: 2,
            }
        try:
            coordinator.agree_selections(composite_entries((comp_a, comp_b)))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreed rotated composite cohorts")
        for plan, cfg in configs.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections((comp_a, comp_b)) == ({}, False)
        coordinator.agree_selections(composite_entries((comp_a, comp_b)))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_keys_composite_cohorts_by_parent_component_id(tmp_path):
    _run_gloo_workers(_gloo_reconcile_composite_worker, 2, tmp_path, "gloo_reconcile_composite_store")


def _gloo_reconcile_asymmetric_composite_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from b12x.preparation import CompositePlan

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=3,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)

        def make_composite(name, spec, cfgs):
            variants = {}
            for idx, (count, size, child_comp) in enumerate(spec):
                child = request(f"{name}.v{count}", size, component_id=child_comp).plan
                _set_plan_config(child, cfgs[idx])
                variants[count] = child
            plan = CompositePlan(
                component_id="test.composite.parent",
                capacity_metadata={"spec": spec},
                variants=variants,
                _assemble=lambda items, device: items,
            )
            return plan.request(
                name=name,
                prepare_calls={count: (lambda s: None) for count in variants},
            )

        def composite_entries(reqs):
            return [
                {
                    "name": req.name,
                    "component": req.plan.component_id,
                    "config": {
                        str(count): child.contract.config_payload(child.selection.config).to_dict()
                        for count, child in req.plan.variants.items()
                    },
                }
                for req in reqs
            ]

        # Case 1: 3-rank rotated CompositePlans with asymmetric variant keys ({1, 4} vs {1})
        # and an earlier C1 request on rank 0 setting a different config (77) for majority-only
        # variant 4. Both comp_a and comp_b must classify as rotated and reconcile variant 4 to
        # chosen_decl (77) rather than chosen_name (10).
        c1_spec = ((1, 32, "test.child_a"), (4, 36, "test.child_b"))
        c2_spec = ((1, 64, "test.child_a"),)
        reqs1 = []
        if rank == 0:
            comp_0 = make_composite("prefill.comp_0", c1_spec, (1, 77))
            reqs1.append(comp_0)
        if rank < 2:
            comp_a = make_composite("prefill.comp_a", c1_spec, (1, 10))
            comp_b = make_composite("prefill.comp_b", c2_spec, (2,))
        else:
            comp_a = make_composite("prefill.comp_a", c2_spec, (9,))
            comp_b = make_composite("prefill.comp_b", c1_spec, (8, 10))
        reqs1.extend((comp_a, comp_b))

        configs1, changed1 = coordinator.reconcile_selections(tuple(reqs1))
        assert changed1 is True
        if rank < 2:
            assert configs1 == {comp_a.plan.variants[4]: 77}
        else:
            assert configs1 == {
                comp_a.plan.variants[1]: 2,
                comp_b.plan.variants[1]: 1,
                comp_b.plan.variants[4]: 77,
            }
        try:
            coordinator.agree_selections(composite_entries(reqs1))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreed 3-rank asymmetric composite cohorts")
        for plan, cfg in configs1.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(tuple(reqs1)) == ({}, False)
        coordinator.agree_selections(composite_entries(reqs1))

        # Case 2: 3-rank rotated CompositePlans keeping the same variant key {1} with distinct
        # child component_ids ("test.child_a" vs "test.child_b"). Both comp_a and comp_b must
        # enter divergent_shared_requests and pass agree_selections once each cohort converges.
        d1_spec = ((1, 32, "test.child_a"),)
        d2_spec = ((1, 64, "test.child_b"),)
        if rank < 2:
            same_key_a = make_composite("prefill.same_key_a", d1_spec, (1 if rank == 0 else 5,))
            same_key_b = make_composite("prefill.same_key_b", d2_spec, (2 if rank == 0 else 6,))
        else:
            same_key_a = make_composite("prefill.same_key_a", d2_spec, (7,))
            same_key_b = make_composite("prefill.same_key_b", d1_spec, (8,))
        reqs2 = (same_key_a, same_key_b)
        configs2, changed2 = coordinator.reconcile_selections(reqs2)
        assert changed2 is True
        if rank == 0:
            assert configs2 == {}
        elif rank == 1:
            assert configs2 == {
                same_key_a.plan.variants[1]: 1,
                same_key_b.plan.variants[1]: 2,
            }
        else:
            assert configs2 == {
                same_key_a.plan.variants[1]: 2,
                same_key_b.plan.variants[1]: 1,
            }
        try:
            coordinator.agree_selections(composite_entries(reqs2))
        except RuntimeError as exc:
            assert "kernel selections differ across matching rank cohorts" in str(exc)
        else:
            raise AssertionError("agree_selections must reject disagreed distinct-child composite cohorts")
        for plan, cfg in configs2.items():
            _set_plan_config(plan, cfg)
        assert coordinator.reconcile_selections(reqs2) == ({}, False)
        coordinator.agree_selections(composite_entries(reqs2))
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_handles_three_rank_asymmetric_rotated_composites(tmp_path):
    _run_gloo_workers(
        _gloo_reconcile_asymmetric_composite_worker,
        3,
        tmp_path,
        "gloo_reconcile_asymmetric_composite_store",
    )


def _gloo_reconcile_cross_component_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{store_path}", rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        # First reconcile rotated declarations for component "test.projection".
        req_a = request("prefill.stage_a", 32 if rank == 0 else 64)
        req_b = request("prefill.stage_b", 64 if rank == 0 else 32)
        _set_plan_config(req_a.plan, 1 if rank == 0 else 2)
        _set_plan_config(req_b.plan, 2 if rank == 0 else 1)
        _, changed = coordinator.reconcile_selections((req_a, req_b))
        assert changed is False
        # Passing the same request name with a DIFFERENT component must NOT inherit the rotated
        # cohort exemption and must still reject differing configs across ranks.
        try:
            coordinator.agree_selections([
                {"name": "prefill.stage_a", "component": "other.component",
                 "config": {"width": 1 if rank == 0 else 2}},
            ])
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("divergent cohorts must be keyed by (name, component)")
        # When only one rank reports a different component for the rotated request name,
        # both ranks must reject symmetrically rather than only one rank taking the cohort path.
        try:
            coordinator.agree_selections([
                {"name": "prefill.stage_a",
                 "component": req_a.plan.component_id if rank == 0 else "other.component",
                 "config": {"width": 1 if rank == 0 else 2}},
            ])
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("asymmetric component mismatch must fail on every rank")
        # Calling reconcile_selections again with non-rotated identical declarations must reset
        # prior cohort state so differing configs on the original component are rejected.
        same = request("prefill.stage_a", 32)
        _set_plan_config(same.plan, 1)
        _, changed_same = coordinator.reconcile_selections((same,))
        assert changed_same is False
        try:
            coordinator.agree_selections([
                {"name": "prefill.stage_a", "component": same.plan.component_id,
                 "config": {"width": 1 if rank == 0 else 2}},
            ])
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("reconcile_selections must reset prior _divergent_decl_cohorts")
        # If reconcile_selections raises due to conflicting targets on one aliased Plan object,
        # the coordinator must keep its reset empty cohort state rather than publishing partial cohorts.
        if rank == 0:
            r_x = request("conflict.x", 32)
            r_y = request("conflict.y", 32)
            _set_plan_config(r_x.plan, 1)
            _set_plan_config(r_y.plan, 2)
            conflict_reqs = (r_x, r_y)
        else:
            shared_plan = request("conflict.x", 32).plan
            _set_plan_config(shared_plan, 9)
            r_x = shared_plan.request(name="conflict.x", prepare_call=lambda s: None, benchmark_call=lambda s: None)
            r_y = shared_plan.request(name="conflict.y", prepare_call=lambda s: None, benchmark_call=lambda s: None)
            conflict_reqs = (r_x, r_y)
        rot_x = request("conflict.rot_a", 48 if rank == 0 else 64)
        rot_y = request("conflict.rot_b", 64 if rank == 0 else 48)
        _set_plan_config(rot_x.plan, 1 if rank == 0 else 2)
        _set_plan_config(rot_y.plan, 2 if rank == 0 else 1)
        if rank == 0:
            coordinator.reconcile_selections((*conflict_reqs, rot_x, rot_y))
        else:
            try:
                coordinator.reconcile_selections((*conflict_reqs, rot_x, rot_y))
            except ValueError as exc:
                assert "conflicting rank-shared configurations" in str(exc)
            else:
                raise AssertionError("aliased plan with conflicting rank-shared configs must raise ValueError")
            assert coordinator._divergent_decl_cohorts == {}
            assert coordinator._decl_key_members == {}
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_reconcile_selections_keys_divergent_cohorts_by_name_and_component(tmp_path):
    _run_gloo_workers(_gloo_reconcile_cross_component_worker, 2, tmp_path, "gloo_reconcile_cross_comp_store")


def test_tuning_hardware_key_matches_same_silicon_across_product_names(monkeypatch):
    from ignition.preparation.tuning import _tuning_hardware_key

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(is_integrated=False),
    )
    workstation = DetectedDevice(
        0,
        DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"),
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=101376,
        physical_sm_count=188,
        l2_cache_size=134_217_728,
    )
    maxq = DetectedDevice(
        1,
        DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"),
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=101376,
        physical_sm_count=188,
        l2_cache_size=134_217_728,
    )
    # Different product names with verified equal enforced TDP cap match cleanly.
    assert _tuning_hardware_key(workstation, power_limit_mw=250_000) == _tuning_hardware_key(
        maxq, power_limit_mw=250_000
    )
    # Differing enforced TDP caps separate keys to prevent cross-TDP latency bias.
    assert _tuning_hardware_key(workstation, power_limit_mw=600_000) != _tuning_hardware_key(
        maxq, power_limit_mw=300_000
    )
    # Fail closed when NVML power limit is unavailable across differing product names
    # (both None or only one rank None), while identical product names still match.
    assert _tuning_hardware_key(workstation, query_power_limit=False) != _tuning_hardware_key(
        maxq, query_power_limit=False
    )
    assert _tuning_hardware_key(workstation, power_limit_mw=250_000) != _tuning_hardware_key(
        maxq, query_power_limit=False
    )
    assert _tuning_hardware_key(workstation, query_power_limit=False) == _tuning_hardware_key(
        DetectedDevice(
            2,
            workstation.identity,
            max_shared_memory_per_block=101376,
            max_shared_memory_per_multiprocessor=101376,
            physical_sm_count=188,
            l2_cache_size=134_217_728,
        ),
        query_power_limit=False,
    )
    assert _tuning_hardware_key(DetectedDevice(0, None)) is None

    # Every silicon-geometry difference must separate keys.
    variants = [
        DetectedDevice(
            1, DeviceIdentity("nvidia", (12, 1), 188, workstation.identity.product_name),
            max_shared_memory_per_block=101376, max_shared_memory_per_multiprocessor=101376,
            physical_sm_count=188, l2_cache_size=134_217_728,
        ),
        DetectedDevice(
            1, DeviceIdentity("nvidia", (12, 0), 170, workstation.identity.product_name),
            max_shared_memory_per_block=101376, max_shared_memory_per_multiprocessor=101376,
            physical_sm_count=170, l2_cache_size=134_217_728,
        ),
        DetectedDevice(
            1, DeviceIdentity("nvidia", (12, 0), 188, workstation.identity.product_name),
            max_shared_memory_per_block=65536, max_shared_memory_per_multiprocessor=101376,
            physical_sm_count=188, l2_cache_size=134_217_728,
        ),
        DetectedDevice(
            1, DeviceIdentity("nvidia", (12, 0), 188, workstation.identity.product_name),
            max_shared_memory_per_block=101376, max_shared_memory_per_multiprocessor=101376,
            physical_sm_count=188, l2_cache_size=67_108_864,
        ),
    ]
    base_key = _tuning_hardware_key(workstation, power_limit_mw=250_000)
    for other in variants:
        assert _tuning_hardware_key(other, power_limit_mw=250_000) != base_key
    assert _tuning_hardware_key(workstation, is_integrated=True, power_limit_mw=250_000) != base_key


def test_materialization_key_normalizes_product_name_inside_compile_jobs():
    from dataclasses import asdict

    workstation = DetectedDevice(
        0,
        DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"),
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=101376,
        physical_sm_count=188,
        l2_cache_size=134_217_728,
    )
    maxq = DetectedDevice(
        1,
        DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition"),
        max_shared_memory_per_block=101376,
        max_shared_memory_per_multiprocessor=101376,
        physical_sm_count=188,
        l2_cache_size=134_217_728,
    )
    contract = TuningContract(
        component_id="test.paged_like",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"size"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda q: {"size": q},
        encode_config=lambda c: {"width": c},
        decode_config=lambda d: d["width"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 1,
        knobs=(Knob(name="width", values=(1, 2)),),
    )
    plan = Plan(
        contract=contract,
        query=32,
        _compile_jobs=lambda c, d: (CompileJob.create("example:paged", c, asdict(d.identity)),),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: s.config,
    )
    req = plan.request(name="paged_attn", prepare_call=lambda s: None, benchmark_call=lambda s: None)
    assert materialization_key(SimpleNamespace(device=workstation), [req]) == materialization_key(
        SimpleNamespace(device=maxq), [req]
    )

    # Contracts whose parameters() actually branch on product_name must NOT be masked.
    from b12x.preparation import ParameterSpace

    branching_contract = TuningContract(
        component_id="test.product_branch",
        query_schema_version=1,
        config_schema_version=1,
        query_fields=frozenset({"size"}),
        config_fields=frozenset({"width"}),
        encode_query=lambda q: {"size": q},
        encode_config=lambda c: {"width": c},
        decode_config=lambda d: d["width"],
        validate_query=lambda q, d: None,
        validate_config=lambda q, c, d: None,
        default_config=lambda q, d: 1,
        knobs=(Knob(name="width", values=None),),
        parameters=lambda q, d: ParameterSpace(
            knobs=(Knob(name="width", values=(1, 3) if "max-q" in d.product_name.lower() else (1, 2)),)
        ),
    )
    branch_plan = Plan(
        contract=branching_contract,
        query=32,
        _compile_jobs=lambda c, d: (CompileJob.create("example:branch", c),),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: s.config,
    )
    branch_req = branch_plan.request(name="branch_op", prepare_call=lambda s: None, benchmark_call=lambda s: None)
    assert materialization_key(SimpleNamespace(device=workstation), [branch_req]) != materialization_key(
        SimpleNamespace(device=maxq), [branch_req]
    )


def _gloo_mixed_branding_sharding_worker(rank, store_path, mode, queue):
    from contextlib import nullcontext
    from datetime import timedelta
    import torch.distributed as dist
    from b12x.preparation.types import CollectiveRequirement
    from ignition.preparation import host_memory, tuning as tuning_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    orig_props = torch.cuda.get_device_properties
    orig_dev_mem = host_memory.device_memory_info
    orig_os_name = host_memory.os.name
    orig_dev = torch.cuda.device
    orig_empty = torch.cuda.empty_cache
    orig_host_empty = torch.accelerator.memory.empty_host_cache
    orig_release = tuning_mod.release_unused
    orig_limits = tuning_mod.tuning_limits
    orig_power = tuning_mod._nvml_enforced_power_limit_mw
    try:
        split_rank0 = mode == "unsharded_asymmetric_jobs"
        props_by_rank = {
            0: SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition", is_integrated=split_rank0, major=12, minor=0),
            1: SimpleNamespace(name="NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition", is_integrated=False, major=12, minor=0),
        }
        if split_rank0:
            host_memory.os.name = "posix"
            host_memory.device_memory_info = lambda _dev: (8 << 30, 16 << 30)
        torch.cuda.get_device_properties = lambda ordinal: props_by_rank[rank]
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning_mod.release_unused = lambda: None
        tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)
        tuning_mod._nvml_enforced_power_limit_mw = lambda uuid: (
            (600_000 if rank == 0 else 300_000) if mode == "mismatch_tdp" else 250_000
        )

        coordinator = CollectivePreparation(dist.group.WORLD)
        shard_calls = []
        modes_seen = []

        def fake_prepare(sess, job, *, progress=None, autotune=None, selected_configs=None):
            modes_seen.append(("coordinator.prepare", tuple(r.name for r in job)))
            for r in job:
                _set_plan_config(r.plan, 1)
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        coordinator.prepare = fake_prepare
        coordinator.reconcile_selections = lambda reqs: (
            ({shared_req.plan: 1}, True)
            if mode == "unsharded_asymmetric_jobs"
            else ({}, False)
        )
        coordinator.agree_selections = lambda selections: None

        sm_count = (
            188
            if (mode not in ("mismatch_sm", "unsharded_subgroup", "unsharded_asymmetric_jobs") or rank == 0)
            else 170
        )
        product = props_by_rank[rank].name
        device = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 0), sm_count, product),
            uuid=f"GPU-{rank}",
            max_shared_memory_per_block=101376,
            max_shared_memory_per_multiprocessor=101376,
            physical_sm_count=sm_count,
            l2_cache_size=134_217_728,
        )
        shared_req = request("shared_proj", 32)
        reqs = [shared_req]
        if mode == "partial" and rank == 0:
            extra = request("rank0_only", 64)
            reqs.append(extra)
        if mode == "unsharded_subgroup" and rank == 0:
            from dataclasses import replace as dc_replace
            sub = dc_replace(request("subgroup_ar", 16), collective=CollectiveRequirement("subgroup_ar", (0,)))
            reqs.append(sub)
        if mode == "unsharded_asymmetric_jobs" and rank == 0:
            from dataclasses import replace as dc_replace
            for idx in range(97):
                reqs.append(
                    dc_replace(
                        request(f"sub_coll_{idx}", 16),
                        collective=CollectiveRequirement(f"sub_coll_{idx}", (0,)),
                    )
                )

        session = object.__new__(RecordedPreparationSession)
        session._require_collecting = lambda: None
        session._recorded_requests = {r.name: r for r in reqs}
        session.is_cancelled = lambda: False
        session.tuning_replica = None
        session._replica_coordinator = None
        session._sharded = False
        session.autotune = True
        session._coordinator = coordinator
        session.device = device
        session._scratch_limit = 1 << 30
        session.configure_tuning_shard = lambda r, rs: shard_calls.append((r, tuple(rs)))
        session._reserve_scratch = lambda items: {}
        session.requested_compile_workers = None
        session.compile_workers = 1
        session.configure_compile_workers = lambda count: None
        session.headroom_bytes = 0
        session.race_budget = None
        session.lock_gpu_clocks = False
        session._scratch_arena = None
        session._finalizers = []
        session.synchronize = lambda: None
        session._workload_schema = 1
        session.namespace = SimpleNamespace(to_dict=lambda: {})
        session.autotune_effort = "default"
        session.native_dense_activations = False
        session._benchmark_resources = {}
        session._benchmark_restorers = {}
        session._restore_benchmark_resources = lambda: None
        session._search_limits = {}

        def fake_local_prepare(reqs_inner, *, progress, autotune):
            modes_seen.append(("local", tuple(r.name for r in reqs_inner)))
            for r in reqs_inner:
                _set_plan_config(r.plan, 1)
            return SimpleNamespace(
                coverage={}, cache_hits=0, benchmarked_candidates=0, restored_candidates=0,
                rejected_candidates=0, elapsed_seconds=0.0, parent_cute_compilations=0,
                parent_triton_compilations=0, close=lambda: None,
            )

        session._prepare_job = fake_local_prepare

        session.tune()
        queue.put((rank, ("ok", session._sharded, shard_calls, modes_seen)))
    except BaseException as exc:
        queue.put((rank, ("err", repr(exc))))
        raise
    finally:
        torch.cuda.get_device_properties = orig_props
        host_memory.device_memory_info = orig_dev_mem
        host_memory.os.name = orig_os_name
        torch.cuda.device = orig_dev
        torch.cuda.empty_cache = orig_empty
        torch.accelerator.memory.empty_host_cache = orig_host_empty
        tuning_mod.release_unused = orig_release
        tuning_mod.tuning_limits = orig_limits
        tuning_mod._nvml_enforced_power_limit_mw = orig_power
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "mode",
    ["full", "partial", "mismatch_sm", "mismatch_tdp", "unsharded_subgroup", "unsharded_asymmetric_jobs"],
)
def test_mixed_branding_same_silicon_sharding_over_gloo(tmp_path, mode):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / f"gloo_branding_{mode}"
    procs = [
        ctx.Process(target=_gloo_mixed_branding_sharding_worker, args=(rank, str(store), mode, queue))
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
    assert [proc.exitcode for proc in procs] == [0, 0]
    results = dict(queue.get(timeout=5) for _ in range(2))
    for rank in range(2):
        status, sharded, shard_calls, modes_seen = results[rank]
        assert status == "ok"
        if mode == "full":
            assert sharded is True
            assert shard_calls == [(rank, (0, 1))]
        elif mode == "partial":
            assert sharded is False
            assert (rank, (0, 1)) in shard_calls
            assert ("coordinator.prepare", ("shared_proj",)) in modes_seen
        elif mode in ("unsharded_subgroup", "unsharded_asymmetric_jobs"):
            # Rank 1 lacks the subgroup collective(s) (and has fewer split jobs)
            # yet still enters coordinator.prepare for every main-pass job to
            # relay peers without deadlocking; heterogeneous SMs skip selection
            # reconciliation.
            assert sharded is False
            assert shard_calls == []
            coord_calls = [names for tag, names in modes_seen if tag == "coordinator.prepare"]
            assert len(coord_calls) == (2 if mode == "unsharded_asymmetric_jobs" else 1)
        else:
            assert sharded is False
            assert shard_calls == []
            assert ("local", ("shared_proj",)) in modes_seen


def _gloo_tuning_clocks_worker(rank, store_path, fail_rank1, queue):
    from contextlib import contextmanager
    from datetime import timedelta
    import torch.distributed as dist
    from ignition.preparation import clocks as clocks_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    orig_max = clocks_mod.max_graphics_clock_mhz
    orig_lock = clocks_mod.locked_gpu_clocks
    try:
        locked_targets = []

        def fake_max(uuid):
            if fail_rank1 and rank == 1:
                raise RuntimeError("nvml query failed")
            return 2617 if rank == 0 else 2350

        @contextmanager
        def fake_lock(uuid, *, clock_mhz=None):
            locked_targets.append((uuid, clock_mhz))
            yield

        clocks_mod.max_graphics_clock_mhz = fake_max
        clocks_mod.locked_gpu_clocks = fake_lock

        session = object.__new__(RecordedPreparationSession)
        session.lock_gpu_clocks = True
        session.autotune = True
        session._replica_coordinator = None
        session._coordinator = CollectivePreparation(dist.group.WORLD)
        session.device = SimpleNamespace(uuid=f"GPU-{rank}")

        with session._tuning_clocks():
            pass
        queue.put((rank, ("ok", locked_targets)))
    except BaseException as exc:
        queue.put((rank, ("err", type(exc).__name__, str(exc))))
    finally:
        clocks_mod.max_graphics_clock_mhz = orig_max
        clocks_mod.locked_gpu_clocks = orig_lock
        dist.destroy_process_group()


@pytest.mark.parametrize("fail_rank1", [False, True])
def test_tuning_clocks_coordinates_common_minimum_and_propagates_failure(tmp_path, fail_rank1):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / f"gloo_clocks_{fail_rank1}"
    procs = [
        ctx.Process(target=_gloo_tuning_clocks_worker, args=(rank, str(store), fail_rank1, queue))
        for rank in range(2)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=30)
    assert [proc.exitcode for proc in procs] == [0, 0]
    results = dict(queue.get(timeout=5) for _ in range(2))
    if not fail_rank1:
        assert results[0] == ("ok", [("GPU-0", 2350)])
        assert results[1] == ("ok", [("GPU-1", 2350)])
    else:
        assert results[0][0] == "err" and results[0][1] == "PreparationError"
        assert results[1][0] == "err" and results[1][1] == "RuntimeError"


def _run_tune_parity_case(
    rank,
    coordinator,
    *,
    device,
    requests,
    scratch_limit,
    selected_config=1,
    autotune=True,
    spans_hosts=True,
    sm_cap=None,
):
    from contextlib import ExitStack, nullcontext
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.preparation import PreparationSession
    from ignition.preparation import tuning as tuning_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    events = []
    shard_calls = []

    def fake_result():
        return SimpleNamespace(
            coverage={},
            cache_hits=0,
            benchmarked_candidates=0,
            restored_candidates=0,
            rejected_candidates=0,
            elapsed_seconds=0.0,
            parent_cute_compilations=0,
            parent_triton_compilations=0,
            close=lambda: None,
        )

    def apply_selections(job, selected_configs):
        for req in job:
            cfg = selected_configs[req.plan] if selected_configs and req.plan in selected_configs else selected_config
            source = "autotuned" if autotune else "default"
            object.__setattr__(
                req.plan,
                "_prepared",
                SimpleNamespace(closed=False, device=device, selection=SimpleNamespace(source=source, config=cfg)),
            )

    class _FakeArena:
        nbytes = 0

        def parallel_nbytes(self, fn):
            return 0

        def trim(self, required, *, reallocate=False):
            pass

        def freeze(self):
            pass

        def finalize(self, *, group=None):
            events.append(("arena.finalize", group is not None))

    orig_same = coordinator.same_on_every_rank
    orig_share = coordinator.share_selections
    orig_prepare = coordinator.prepare
    orig_reconcile = coordinator.reconcile_selections
    orig_agree = coordinator.agree_selections
    orig_hosts = coordinator.hosts
    orig_base_prepare = PreparationSession.prepare
    orig_get_props = torch.cuda.get_device_properties
    orig_cuda_device = torch.cuda.device
    orig_empty_cache = torch.cuda.empty_cache
    orig_empty_host_cache = torch.accelerator.memory.empty_host_cache
    orig_release_unused = tuning_mod.release_unused
    orig_tuning_limits = tuning_mod.tuning_limits

    def tracked_same(value):
        events.append(("same_on_every_rank",))
        return orig_same(value)

    def tracked_share(cache, *, device=None):
        events.append(("share_selections", cache))

    def tracked_coord_prepare(sess, job, *, progress=None, autotune=None, selected_configs=None):
        events.append(("coordinator.prepare", tuple(r.name for r in job), bool(selected_configs)))
        apply_selections(job, selected_configs)
        return fake_result()

    def tracked_local_prepare(sess, job, *, progress=None, autotune=None, selected_configs=None):
        events.append(("local.prepare", tuple(r.name for r in job), bool(selected_configs)))
        apply_selections(job, selected_configs)
        return fake_result()

    def tracked_reconcile(reqs):
        events.append(("reconcile_selections",))
        return orig_reconcile(reqs)

    def tracked_agree(selections):
        events.append(("agree_selections",))
        return orig_agree(selections)

    coordinator.hosts = ("host0", "host1") if spans_hosts else ("host0", "host0")
    coordinator.same_on_every_rank = tracked_same
    coordinator.share_selections = tracked_share
    coordinator.prepare = tracked_coord_prepare
    coordinator.reconcile_selections = tracked_reconcile
    coordinator.agree_selections = tracked_agree
    PreparationSession.prepare = tracked_local_prepare
    torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(
        name="NVIDIA GB10", is_integrated=False, major=12, minor=1
    )
    torch.cuda.device = lambda ordinal: nullcontext()
    torch.cuda.empty_cache = lambda: None
    torch.accelerator.memory.empty_host_cache = lambda: None
    tuning_mod.release_unused = lambda: None
    tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)

    try:
        session = object.__new__(RecordedPreparationSession)
        session._require_collecting = lambda: None
        session._recorded_requests = {req.name: req for req in requests}
        session.is_cancelled = lambda: False
        session.tuning_replica = None
        session._replica_coordinator = None
        session._sharded = False
        session.autotune = autotune
        session._coordinator = coordinator
        session.device = device
        session._scratch_limit = None
        session.selection_cache = lambda: f"rank-{rank}-cache"
        session.configure_tuning_shard = lambda r, rs: shard_calls.append((r, tuple(rs)))

        def fake_reserve_scratch(reqs):
            events.append(("reserve_scratch",))
            session._scratch_limit = scratch_limit
            return {"candidate_reserved_bytes": 0}

        orig_mixed = RecordedPreparationSession._mixed_tuning_batches

        def tracked_mixed(reqs):
            events.append(("mixed_tuning_batches",))
            return orig_mixed(session, reqs)

        session._reserve_scratch = fake_reserve_scratch
        session._mixed_tuning_batches = tracked_mixed
        session.requested_compile_workers = None
        session.compile_workers = 1
        session.configure_compile_workers = lambda count: None
        session.headroom_bytes = 0
        session.race_budget = None
        session.lock_gpu_clocks = False
        session._scratch_arena = _FakeArena()
        session._finalizers = []
        session.synchronize = lambda: None
        session._workload_schema = 1
        session.namespace = SimpleNamespace(to_dict=lambda: {})
        session.autotune_effort = "default" if autotune else "off"
        session.native_dense_activations = False
        session._benchmark_resources = {}
        session._benchmark_restorers = {}
        session._restore_benchmark_resources = lambda: None
        session._search_limits = {}

        with ExitStack() as stack:
            if sm_cap is not None:
                stack.enter_context(limit_active_sm_count(sm_cap, device=device.ordinal))
            report = session.tune()
        selected_by_name = {item["name"]: item["config"] for item in report["selections"]}
        return session._sharded, shard_calls, events, selected_by_name
    finally:
        coordinator.hosts = orig_hosts
        coordinator.same_on_every_rank = orig_same
        coordinator.share_selections = orig_share
        coordinator.prepare = orig_prepare
        coordinator.reconcile_selections = orig_reconcile
        coordinator.agree_selections = orig_agree
        PreparationSession.prepare = orig_base_prepare
        torch.cuda.get_device_properties = orig_get_props
        torch.cuda.device = orig_cuda_device
        torch.cuda.empty_cache = orig_empty_cache
        torch.accelerator.memory.empty_host_cache = orig_empty_host_cache
        tuning_mod.release_unused = orig_release_unused
        tuning_mod.tuning_limits = orig_tuning_limits


def _gloo_sharding_hardware_parity_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)
        gb10_48 = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=232448,
        )
        gb10_40 = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=232448,
        )
        gb10_small_block_smem = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
            max_shared_memory_per_block=101376,
            max_shared_memory_per_multiprocessor=232448,
        )
        gb10_small_mp_smem = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=101376,
        )
        unknown_device = DetectedDevice(rank, None)
        # Distinct per-rank local selections expose any unintended post-tuning
        # overwrite from rank 0 onto rank 1 on mismatched hardware.
        divergent_cfg = 2 if rank == 0 else 1
        expected_local_cfg = {"width": divergent_cfg}

        def assert_unsharded_independent(sharded, shard_calls, events, selected, req_name):
            assert sharded is False
            assert shard_calls == []
            assert ("mixed_tuning_batches",) not in events
            assert not any(ev[0] == "share_selections" for ev in events)
            assert ("reconcile_selections",) not in events
            assert ("agree_selections",) not in events
            assert ("arena.finalize", False) in events
            assert not any(ev[0] == "coordinator.prepare" for ev in events)
            assert any(ev[0] == "local.prepare" for ev in events)
            assert selected[req_name] == expected_local_cfg

        # Case 1: Identical hardware, effective SM count, SMEM, scratch_limit, and catalog -> full sharding
        # plus post-tuning reconciliation, agreement, and group scratch finalization.
        sharded, shard_calls, events, selected = _run_tune_parity_case(
            rank,
            coordinator,
            device=gb10_48,
            requests=(request("layer0.proj", 32),),
            scratch_limit=1 << 28,
            selected_config=divergent_cfg,
        )
        assert sharded is True
        assert shard_calls == [(rank, (0, 1)), (0, (0,)), (rank, (0, 1))]
        reserve_idx = events.index(("reserve_scratch",))
        same_indices = [idx for idx, ev in enumerate(events) if ev == ("same_on_every_rank",)]
        assert any(idx < reserve_idx for idx in same_indices)
        assert any(idx > reserve_idx for idx in same_indices)
        assert ("share_selections", f"rank-{rank}-cache") in events
        assert ("coordinator.prepare", ("layer0.proj",), False) in events
        assert ("reconcile_selections",) in events
        assert ("agree_selections",) in events
        assert ("arena.finalize", True) in events
        assert ("mixed_tuning_batches",) not in events
        assert not any(ev[0] == "local.prepare" for ev in events)
        assert selected["layer0.proj"] == {"width": 2}

        # Case 2: Identical hardware/SM/SMEM/scratch_limit with unequal catalogs -> partial sharding
        # plus reconciliation and group scratch finalization.
        unequal_reqs = (
            (request("shared.proj", 32), request("rank0.only", 64))
            if rank == 0
            else (request("shared.proj", 32),)
        )
        sharded, shard_calls, events, selected = _run_tune_parity_case(
            rank,
            coordinator,
            device=gb10_48,
            requests=unequal_reqs,
            scratch_limit=1 << 28,
            selected_config=divergent_cfg,
        )
        assert sharded is False
        assert ("mixed_tuning_batches",) in events
        assert ("share_selections", f"rank-{rank}-cache") in events
        assert ("reconcile_selections",) in events
        assert ("agree_selections",) in events
        assert ("arena.finalize", True) in events
        assert shard_calls == [(rank, (0, 1)), (0, (0,))]
        assert selected["shared.proj"] == {"width": 2}

        # Case 3: Same marketing name ("NVIDIA GB10") with different SM counts (48 vs 40) across
        # both multi-host (`spans_hosts=True`) and single-host (`spans_hosts=False`): unsharded
        # fallback retains rank 1's own config (1) without rank 0 overwriting it.
        for spans_hosts in (True, False):
            sharded, shard_calls, events, selected = _run_tune_parity_case(
                rank,
                coordinator,
                device=gb10_48 if rank == 0 else gb10_40,
                requests=(request("layer0.proj", 32),),
                scratch_limit=1 << 28,
                selected_config=divergent_cfg,
                spans_hosts=spans_hosts,
            )
            assert_unsharded_independent(sharded, shard_calls, events, selected, "layer0.proj")

        # Case 4: Same marketing name and DeviceIdentity (48 SMs), different active SM cap (48 vs 40):
        # disables full sharding, partial sharding, and reconciliation on both equal and unequal catalogs.
        sharded, shard_calls, events, selected = _run_tune_parity_case(
            rank,
            coordinator,
            device=gb10_48,
            requests=(request("layer0.proj", 32),),
            scratch_limit=1 << 28,
            selected_config=divergent_cfg,
            sm_cap=None if rank == 0 else 40,
        )
        assert_unsharded_independent(sharded, shard_calls, events, selected, "layer0.proj")

        unequal_capped_reqs = (
            (request("shared.proj", 32), request("rank0.only", 64))
            if rank == 0
            else (request("shared.proj", 32),)
        )
        sharded, shard_calls, events, selected = _run_tune_parity_case(
            rank,
            coordinator,
            device=gb10_48,
            requests=unequal_capped_reqs,
            scratch_limit=1 << 28,
            selected_config=divergent_cfg,
            sm_cap=None if rank == 0 else 40,
        )
        assert_unsharded_independent(sharded, shard_calls, events, selected, "shared.proj")

        # Case 5: Same marketing name, SM count, and SMEM, different post-_reserve_scratch scratch_limit.
        sharded, shard_calls, events, selected = _run_tune_parity_case(
            rank,
            coordinator,
            device=gb10_48,
            requests=(request("layer0.proj", 32),),
            scratch_limit=(1 << 28) if rank == 0 else (1 << 26),
            selected_config=divergent_cfg,
        )
        reserve_idx = events.index(("reserve_scratch",))
        assert any(idx > reserve_idx for idx, ev in enumerate(events) if ev == ("same_on_every_rank",))
        assert_unsharded_independent(sharded, shard_calls, events, selected, "layer0.proj")

        # Case 6: Different max_shared_memory_per_block or max_shared_memory_per_multiprocessor.
        for mismatched_device in (gb10_small_block_smem, gb10_small_mp_smem):
            sharded, shard_calls, events, selected = _run_tune_parity_case(
                rank,
                coordinator,
                device=gb10_48 if rank == 0 else mismatched_device,
                requests=(request("layer0.proj", 32),),
                scratch_limit=1 << 28,
                selected_config=divergent_cfg,
            )
            assert_unsharded_independent(sharded, shard_calls, events, selected, "layer0.proj")

        # Case 7: Missing DeviceIdentity on all ranks or on one rank disables sharding and reconciliation cleanly.
        for dev in (unknown_device, gb10_48 if rank == 0 else unknown_device):
            sharded, shard_calls, events, selected = _run_tune_parity_case(
                rank,
                coordinator,
                device=dev,
                requests=(request("layer0.proj", 32),),
                scratch_limit=1 << 28,
                selected_config=divergent_cfg,
            )
            assert_unsharded_independent(sharded, shard_calls, events, selected, "layer0.proj")

        # Case 8: `autotune=False` on heterogeneous hardware preserves each rank's default selection.
        sharded, shard_calls, events, selected = _run_tune_parity_case(
            rank,
            coordinator,
            device=gb10_48 if rank == 0 else gb10_40,
            requests=(request("layer0.proj", 32),),
            scratch_limit=1 << 28,
            selected_config=divergent_cfg,
            autotune=False,
        )
        assert_unsharded_independent(sharded, shard_calls, events, selected, "layer0.proj")

        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_sharded_tuning_requires_hardware_effective_sm_smem_and_scratch_parity(tmp_path):
    _run_gloo_workers(
        _gloo_sharding_hardware_parity_worker,
        2,
        tmp_path,
        "gloo_sharding_hardware_parity_store",
    )


def _gloo_subgroup_nonmember_worker(rank, store_path, queue):
    from contextlib import nullcontext
    from dataclasses import replace
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from b12x.preparation.types import CollectiveRequirement
    from ignition.preparation import tuning as tuning_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    orig_get_props = torch.cuda.get_device_properties
    orig_cuda_device = torch.cuda.device
    orig_empty_cache = torch.cuda.empty_cache
    orig_empty_host_cache = torch.accelerator.memory.empty_host_cache
    orig_release_unused = tuning_mod.release_unused
    orig_tuning_limits = tuning_mod.tuning_limits
    try:
        torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(
            name="NVIDIA GB10", is_integrated=False, major=12, minor=1
        )
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning_mod.release_unused = lambda: None
        tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)

        coordinator = CollectivePreparation(dist.group.WORLD)
        device = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 48 if rank < 2 else 40, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=232448,
        )
        local_req = request(f"rank{rank}.local", 32)
        requests = [local_req]
        if rank in (2, 3):
            requests.append(
                replace(
                    request("dcp2.merge", 64),
                    collective=CollectiveRequirement("dcp2.merge", (2, 3)),
                )
            )

        shard_calls = []
        authorized_collectives = []

        class _FakeJob:
            def __init__(self, job_requests):
                self._requests = tuple(job_requests)
                self._collective_reqs = [req.collective for req in self._requests if req.collective is not None]
                self._step = 0

            def advance(self, *, collective_key=None, **_kwargs):
                if self._collective_reqs and self._step == 0:
                    if collective_key == self._collective_reqs[0].key:
                        authorized_collectives.append(collective_key)
                        self._step = 1
                    else:
                        return SimpleNamespace(
                            done=False,
                            ready_collectives=(self._collective_reqs[0],),
                            ready_cache=None,
                            ready_tuning=(),
                            ready_collective_tuning=None,
                        )
                for req in self._requests:
                    object.__setattr__(
                        req.plan,
                        "_prepared",
                        SimpleNamespace(
                            closed=False,
                            device=device,
                            selection=SimpleNamespace(source="autotuned", config=rank + 1),
                        ),
                    )
                return SimpleNamespace(
                    done=True,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )

            def result(self):
                return SimpleNamespace(
                    coverage={req.name: {} for req in self._requests},
                    cache_hits=0,
                    benchmarked_candidates=1,
                    restored_candidates=0,
                    rejected_candidates=0,
                    elapsed_seconds=0.0,
                    parent_cute_compilations=0,
                    parent_triton_compilations=0,
                    close=lambda: None,
                )

            def close(self):
                pass

        session = object.__new__(RecordedPreparationSession)
        session._require_collecting = lambda: None
        session._recorded_requests = {req.name: req for req in requests}
        session.is_cancelled = lambda: False
        session.tuning_replica = None
        session._replica_coordinator = None
        session._sharded = False
        session.autotune = True
        session._coordinator = coordinator
        session.device = device
        session._scratch_limit = None
        session.configure_tuning_shard = lambda r, rs: shard_calls.append((r, tuple(rs)))
        session.begin = lambda job_reqs, **_kw: _FakeJob(job_reqs)
        session.requested_compile_workers = None
        session.compile_workers = 1
        session.configure_compile_workers = lambda count: None
        session.headroom_bytes = 0
        session.race_budget = None
        session.lock_gpu_clocks = False
        session._scratch_arena = None
        session._finalizers = []
        session.synchronize = lambda: None
        session._workload_schema = 1
        session.namespace = SimpleNamespace(to_dict=lambda: {})
        session.autotune_effort = "default"
        session.native_dense_activations = False
        session._benchmark_resources = {}
        session._benchmark_restorers = {}
        session._restore_benchmark_resources = lambda: None
        session._search_limits = {}

        report = session.tune()
        selected = {item["name"]: item["config"] for item in report["selections"]}
        assert session._sharded is False
        assert session._hardware_matches is False
        assert shard_calls == []
        assert selected[f"rank{rank}.local"] == {"width": rank + 1}
        if rank in (2, 3):
            assert authorized_collectives == ["dcp2.merge"]
            assert selected["dcp2.merge"] == {"width": rank + 1}
        else:
            assert authorized_collectives == []
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        torch.cuda.get_device_properties = orig_get_props
        torch.cuda.device = orig_cuda_device
        torch.cuda.empty_cache = orig_empty_cache
        torch.accelerator.memory.empty_host_cache = orig_empty_host_cache
        tuning_mod.release_unused = orig_release_unused
        tuning_mod.tuning_limits = orig_tuning_limits
        dist.destroy_process_group()


def test_heterogeneous_subgroup_collective_keeps_local_only_nonmembers_in_exchange(tmp_path):
    _run_gloo_workers(
        _gloo_subgroup_nonmember_worker,
        4,
        tmp_path,
        "gloo_subgroup_nonmember_store",
    )


def _gloo_unequal_scratch_reservation_worker(rank, store_path, queue):
    from contextlib import nullcontext
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from b12x.preparation.session import PreparationSession
    from b12x.preparation.types import MemoryRequirements
    from ignition.preparation import tuning as tuning_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    orig_get_props = torch.cuda.get_device_properties
    orig_cuda_device = torch.cuda.device
    orig_empty_cache = torch.cuda.empty_cache
    orig_empty_host_cache = torch.accelerator.memory.empty_host_cache
    orig_release_unused = tuning_mod.release_unused
    orig_tuning_limits = tuning_mod.tuning_limits
    orig_scratch_limit = tuning_mod.candidate_scratch_limit
    orig_base_prepare = PreparationSession.prepare

    def run_case(*, device, local_budget, fixed_required, has_arena=True):
        class _Arena:
            def __init__(self):
                self.nbytes = 0
                self.finalized_groups = []

            def parallel_nbytes(self, fn):
                return 0

            def reserve(self, nbytes):
                self.nbytes = max(self.nbytes, nbytes)

            def trim(self, nbytes, *, reallocate=False):
                self.nbytes = nbytes

            def freeze(self):
                pass

            def finalize(self, *, group=None):
                self.finalized_groups.append(group is not None)

        req = request("layer0.proj", fixed_required)
        arena = _Arena() if has_arena else None
        configured_limits = []

        def fake_local_prepare(sess, job, *, progress=None, autotune=None, selected_configs=None):
            for item in job:
                object.__setattr__(
                    item.plan,
                    "_prepared",
                    SimpleNamespace(
                        closed=False,
                        device=device,
                        selection=SimpleNamespace(source="autotuned", config=2 if rank == 0 else 1),
                    ),
                )
            return SimpleNamespace(
                coverage={item.name: {} for item in job},
                cache_hits=0,
                benchmarked_candidates=1,
                restored_candidates=0,
                rejected_candidates=0,
                elapsed_seconds=0.0,
                parent_cute_compilations=0,
                parent_triton_compilations=0,
                close=lambda: None,
            )

        PreparationSession.prepare = fake_local_prepare
        tuning_mod.candidate_scratch_limit = lambda *a, **kw: local_budget
        session = object.__new__(RecordedPreparationSession)
        session._require_collecting = lambda: None
        session._recorded_requests = {req.name: req}
        session.is_cancelled = lambda: False
        session.tuning_replica = None
        session._replica_coordinator = None
        session._sharded = False
        session.autotune = True
        session._coordinator = coordinator
        session.device = device
        session._scratch_limit = None
        session.configure_scratch_limit = lambda limit: (
            configured_limits.append(limit),
            setattr(session, "_scratch_limit", limit),
        )
        fixed_spec = ScratchBufferSpec(
            name="tiles",
            shape=(fixed_required,),
            dtype=torch.uint8,
            device=torch.device("cuda", device.ordinal),
        )
        session.candidate_memory_envelope = lambda group: MemoryRequirements(scratch=(fixed_spec,))
        session.configure_tuning_shard = lambda r, rs: None
        session.requested_compile_workers = None
        session.compile_workers = 1
        session.configure_compile_workers = lambda count: None
        session.headroom_bytes = 0
        session.race_budget = None
        session.lock_gpu_clocks = False
        session._scratch_arena = arena
        session._finalizers = []
        session.synchronize = lambda: None
        session._workload_schema = 1
        session.namespace = SimpleNamespace(to_dict=lambda: {})
        session.autotune_effort = "default"
        session.native_dense_activations = False
        session._benchmark_resources = {}
        session._benchmark_restorers = {}
        session._restore_benchmark_resources = lambda: None
        session._search_limits = {}
        report = session.tune()
        return session, arena, configured_limits, report

    try:
        torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(
            name="NVIDIA GB10", is_integrated=False, major=12, minor=1
        )
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning_mod.release_unused = lambda: None
        tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)

        coordinator = CollectivePreparation(dist.group.WORLD)
        gb10_48 = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=232448,
        )
        gb10_40 = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 40, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=232448,
        )

        # Case A: Heterogeneous GPUs — rank 0 needs 512 MiB with 1 GiB budget,
        # rank 1 needs 128 MiB with 256 MiB budget. Rank 0 keeps its local 1 GiB
        # budget and is never clamped to rank 1's 256 MiB budget.
        session, arena, configured_limits, report = run_case(
            device=gb10_48 if rank == 0 else gb10_40,
            local_budget=(1 << 30) if rank == 0 else (256 << 20),
            fixed_required=(512 << 20) if rank == 0 else (128 << 20),
        )
        assert session._hardware_matches is False
        assert session._sharded is False
        assert configured_limits == [(1 << 30) if rank == 0 else (256 << 20)]
        assert arena.finalized_groups == [False]
        assert report["scratch_arena"]["candidate_reserved_bytes"] == ((512 << 20) if rank == 0 else (128 << 20))

        # Case B: Homogeneous GPUs — rank 0 needs 512 MiB with 1 GiB budget while
        # rank 1 has a 256 MiB budget and needs 128 MiB. The common 256 MiB budget
        # cannot fit rank 0, so both ranks fall back to independent local limits
        # instead of rejecting rank 0's locally feasible job.
        session, arena, configured_limits, report = run_case(
            device=gb10_48,
            local_budget=(1 << 30) if rank == 0 else (256 << 20),
            fixed_required=(512 << 20) if rank == 0 else (128 << 20),
        )
        assert session._hardware_matches is False
        assert session._sharded is False
        assert configured_limits[-1] == ((1 << 30) if rank == 0 else (256 << 20))
        assert arena.finalized_groups == [False]
        assert report["scratch_arena"]["candidate_reserved_bytes"] == ((512 << 20) if rank == 0 else (128 << 20))

        # Case C: Locally infeasible requirement on rank 0 raises MemoryError on rank 0
        # and fails symmetrically on rank 1 instead of stranding rank 1 in later collectives.
        if rank == 0:
            with pytest.raises(MemoryError, match="local tuning budget"):
                run_case(
                    device=gb10_48,
                    local_budget=256 << 20,
                    fixed_required=512 << 20,
                )
        else:
            with pytest.raises(MemoryError, match="another preparation rank"):
                run_case(
                    device=gb10_48,
                    local_budget=256 << 20,
                    fixed_required=128 << 20,
                )

        # Case D: Asymmetric _scratch_arena with autotune=True where arena-holding rank 0
        # overflows local_limit while rank 1 has _scratch_arena=None raises MemoryError
        # symmetrically on both ranks instead of stranding rank 1 in the next collective.
        if rank == 0:
            with pytest.raises(MemoryError, match="local tuning budget"):
                run_case(
                    device=gb10_48,
                    local_budget=256 << 20,
                    fixed_required=512 << 20,
                    has_arena=True,
                )
        else:
            with pytest.raises(MemoryError, match="another preparation rank"):
                run_case(
                    device=gb10_48,
                    local_budget=256 << 20,
                    fixed_required=128 << 20,
                    has_arena=False,
                )

        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        PreparationSession.prepare = orig_base_prepare
        torch.cuda.get_device_properties = orig_get_props
        torch.cuda.device = orig_cuda_device
        torch.cuda.empty_cache = orig_empty_cache
        torch.accelerator.memory.empty_host_cache = orig_empty_host_cache
        tuning_mod.release_unused = orig_release_unused
        tuning_mod.tuning_limits = orig_tuning_limits
        tuning_mod.candidate_scratch_limit = orig_scratch_limit
        dist.destroy_process_group()


def test_unequal_scratch_budgets_preserve_locally_feasible_ranks(tmp_path):
    _run_gloo_workers(
        _gloo_unequal_scratch_reservation_worker,
        2,
        tmp_path,
        "gloo_unequal_scratch_reservation_store",
    )


def _gloo_mixed_integrated_discrete_jobs_worker(rank, store_path, queue):
    from contextlib import nullcontext
    from dataclasses import replace
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from b12x.preparation.types import CollectiveRequirement
    from ignition.preparation import host_memory, tuning as tuning_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    orig_get_props = torch.cuda.get_device_properties
    orig_dev_mem = host_memory.device_memory_info
    orig_os_name = host_memory.os.name
    orig_cuda_device = torch.cuda.device
    orig_empty_cache = torch.cuda.empty_cache
    orig_empty_host_cache = torch.accelerator.memory.empty_host_cache
    orig_release_unused = tuning_mod.release_unused
    orig_tuning_limits = tuning_mod.tuning_limits
    try:
        # Rank 0 is a <= 16 GiB integrated SoC; rank 1 is discrete (e.g. RTX PRO 6000).
        host_memory.os.name = "posix"
        host_memory.device_memory_info = lambda ordinal: (8 << 30, 16 << 30)
        torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(
            name="NVIDIA GB10" if rank == 0 else "RTX PRO 6000 Blackwell",
            is_integrated=(rank == 0),
            major=12,
            minor=1 if rank == 0 else 0,
        )
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning_mod.release_unused = lambda: None
        tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)

        coordinator = CollectivePreparation(dist.group.WORLD)
        device = DetectedDevice(
            rank,
            DeviceIdentity(
                "nvidia",
                (12, 1) if rank == 0 else (12, 0),
                48 if rank == 0 else 188,
                "NVIDIA GB10" if rank == 0 else "RTX PRO 6000 Blackwell",
            ),
            max_shared_memory_per_block=232448 if rank == 0 else 101376,
            max_shared_memory_per_multiprocessor=232448 if rank == 0 else 101376,
        )
        # More than _COLLECTIVES_PER_JOB (96) shared collectives so the integrated rank splits
        # into 2 jobs and the discrete rank must split at the exact same collective boundary.
        total_collectives = tuning_mod._COLLECTIVES_PER_JOB + 4
        requests = [
            replace(
                request(f"layer{i}.allreduce", 32),
                collective=CollectiveRequirement(f"ar.{i}", (0, 1)),
            )
            for i in range(total_collectives)
        ]
        if rank == 0:
            requests.append(request("rank0.sample", 64))

        job_collective_counts = []
        authorized_collectives = []

        class _FakeJob:
            def __init__(self, job_requests):
                self._requests = tuple(job_requests)
                self._collective_reqs = [req.collective for req in self._requests if req.collective is not None]
                job_collective_counts.append(len(self._collective_reqs))
                self._index = 0

            def advance(self, *, collective_key=None, **_kwargs):
                if self._index < len(self._collective_reqs):
                    current = self._collective_reqs[self._index]
                    if collective_key == current.key:
                        authorized_collectives.append(collective_key)
                        self._index += 1
                    else:
                        return SimpleNamespace(
                            done=False,
                            ready_collectives=(current,),
                            ready_cache=None,
                            ready_tuning=(),
                            ready_collective_tuning=None,
                        )
                if self._index < len(self._collective_reqs):
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(self._collective_reqs[self._index],),
                        ready_cache=None,
                        ready_tuning=(),
                        ready_collective_tuning=None,
                    )
                for req in self._requests:
                    object.__setattr__(
                        req.plan,
                        "_prepared",
                        SimpleNamespace(
                            closed=False,
                            device=device,
                            selection=SimpleNamespace(source="autotuned", config=rank + 1),
                        ),
                    )
                return SimpleNamespace(
                    done=True,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )

            def result(self):
                return SimpleNamespace(
                    coverage={req.name: {} for req in self._requests},
                    cache_hits=0,
                    benchmarked_candidates=1,
                    restored_candidates=0,
                    rejected_candidates=0,
                    elapsed_seconds=0.0,
                    parent_cute_compilations=0,
                    parent_triton_compilations=0,
                    close=lambda: None,
                )

            def close(self):
                pass

        session = object.__new__(RecordedPreparationSession)
        session._require_collecting = lambda: None
        session._recorded_requests = {req.name: req for req in requests}
        session.is_cancelled = lambda: False
        session.tuning_replica = None
        session._replica_coordinator = None
        session._sharded = False
        session.autotune = True
        session._coordinator = coordinator
        session.device = device
        session._scratch_limit = None
        session.configure_tuning_shard = lambda r, rs: None
        session.begin = lambda job_reqs, **_kw: _FakeJob(job_reqs)
        session.requested_compile_workers = None
        session.compile_workers = 1
        session.configure_compile_workers = lambda count: None
        session.headroom_bytes = 0
        session.race_budget = None
        session.lock_gpu_clocks = False
        session._scratch_arena = None
        session._finalizers = []
        session.synchronize = lambda: None
        session._workload_schema = 1
        session.namespace = SimpleNamespace(to_dict=lambda: {})
        session.autotune_effort = "default"
        session.native_dense_activations = False
        session._benchmark_resources = {}
        session._benchmark_restorers = {}
        session._restore_benchmark_resources = lambda: None
        session._search_limits = {}

        report = session.tune()
        assert session._hardware_matches is False
        assert session._sharded is False
        assert job_collective_counts == [tuning_mod._COLLECTIVES_PER_JOB, 4]
        assert authorized_collectives == [f"ar.{i}" for i in range(total_collectives)]
        assert len(report["selections"]) == len(requests)
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        torch.cuda.get_device_properties = orig_get_props
        host_memory.device_memory_info = orig_dev_mem
        host_memory.os.name = orig_os_name
        torch.cuda.device = orig_cuda_device
        torch.cuda.empty_cache = orig_empty_cache
        torch.accelerator.memory.empty_host_cache = orig_empty_host_cache
        tuning_mod.release_unused = orig_release_unused
        tuning_mod.tuning_limits = orig_tuning_limits
        dist.destroy_process_group()


def test_mixed_integrated_and_discrete_ranks_align_collective_job_splits_over_gloo(tmp_path):
    _run_gloo_workers(
        _gloo_mixed_integrated_discrete_jobs_worker,
        2,
        tmp_path,
        "gloo_mixed_integrated_discrete_jobs_store",
    )


def _gloo_asymmetric_arena_no_autotune_worker(rank, store_path, queue):
    from contextlib import nullcontext
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from b12x.preparation.session import PreparationSession
    from b12x.preparation.types import MemoryRequirements
    from ignition.preparation import tuning as tuning_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    orig_get_props = torch.cuda.get_device_properties
    orig_cuda_device = torch.cuda.device
    orig_empty_cache = torch.cuda.empty_cache
    orig_empty_host_cache = torch.accelerator.memory.empty_host_cache
    orig_release_unused = tuning_mod.release_unused
    orig_tuning_limits = tuning_mod.tuning_limits
    orig_base_prepare = PreparationSession.prepare
    try:
        torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(
            name="NVIDIA GB10", is_integrated=False, major=12, minor=1
        )
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning_mod.release_unused = lambda: None
        tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)

        coordinator = CollectivePreparation(dist.group.WORLD)
        device = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=232448,
        )
        req = request("layer0.proj", 64)

        class _Arena:
            def __init__(self):
                self.nbytes = 0
                self.finalized_groups = []

            def parallel_nbytes(self, fn):
                return 0

            def reserve(self, nbytes):
                self.nbytes = max(self.nbytes, nbytes)

            def trim(self, nbytes, *, reallocate=False):
                self.nbytes = nbytes

            def freeze(self):
                pass

            def finalize(self, *, group=None):
                self.finalized_groups.append(group is not None)

        def fake_local_prepare(sess, job, *, progress=None, autotune=None, selected_configs=None):
            for item in job:
                object.__setattr__(
                    item.plan,
                    "_prepared",
                    SimpleNamespace(
                        closed=False,
                        device=device,
                        selection=SimpleNamespace(source="default", config=1),
                    ),
                )
            return SimpleNamespace(
                coverage={item.name: {} for item in job},
                cache_hits=0,
                benchmarked_candidates=0,
                restored_candidates=0,
                rejected_candidates=0,
                elapsed_seconds=0.0,
                parent_cute_compilations=0,
                parent_triton_compilations=0,
                close=lambda: None,
            )

        PreparationSession.prepare = fake_local_prepare
        arena = _Arena() if rank == 0 else None

        session = object.__new__(RecordedPreparationSession)
        session._require_collecting = lambda: None
        session._recorded_requests = {req.name: req}
        session.is_cancelled = lambda: False
        session.tuning_replica = None
        session._replica_coordinator = None
        session._sharded = False
        session.autotune = False
        session._coordinator = coordinator
        session.device = device
        session._scratch_limit = None
        fixed_spec = ScratchBufferSpec(
            name="tiles",
            shape=(64,),
            dtype=torch.uint8,
            device=torch.device("cuda", device.ordinal),
        )
        session.candidate_memory_envelope = lambda group: MemoryRequirements(scratch=(fixed_spec,))
        session.configure_tuning_shard = lambda r, rs: None
        session.requested_compile_workers = None
        session.compile_workers = 1
        session.configure_compile_workers = lambda count: None
        session.headroom_bytes = 0
        session.race_budget = None
        session.lock_gpu_clocks = False
        session._scratch_arena = arena
        session._finalizers = []
        session.synchronize = lambda: None
        session._workload_schema = 1
        session.namespace = SimpleNamespace(to_dict=lambda: {})
        session.autotune_effort = "off"
        session.native_dense_activations = False
        session._benchmark_resources = {}
        session._benchmark_restorers = {}
        session._restore_benchmark_resources = lambda: None
        session._search_limits = {}

        session.tune()
        assert session._all_have_scratch_arena is False
        assert session._hardware_matches is True
        if rank == 0:
            assert arena.finalized_groups == [False]
        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        PreparationSession.prepare = orig_base_prepare
        torch.cuda.get_device_properties = orig_get_props
        torch.cuda.device = orig_cuda_device
        torch.cuda.empty_cache = orig_empty_cache
        torch.accelerator.memory.empty_host_cache = orig_empty_host_cache
        tuning_mod.release_unused = orig_release_unused
        tuning_mod.tuning_limits = orig_tuning_limits
        dist.destroy_process_group()


def test_asymmetric_scratch_arena_with_autotune_false_finalizes_locally_over_gloo(tmp_path):
    _run_gloo_workers(
        _gloo_asymmetric_arena_no_autotune_worker,
        2,
        tmp_path,
        "gloo_asymmetric_arena_no_autotune_store",
    )


def _gloo_split_job_alignment_and_replay_worker(rank, store_path, queue):
    from contextlib import nullcontext
    from dataclasses import replace
    from datetime import timedelta
    import torch
    import torch.distributed as dist
    from b12x.preparation.types import CollectiveRequirement, MemoryRequirements
    from ignition.preparation import host_memory, tuning as tuning_mod
    from ignition.preparation.tuning import RecordedPreparationSession

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    orig_get_props = torch.cuda.get_device_properties
    orig_dev_mem = host_memory.device_memory_info
    orig_os_name = host_memory.os.name
    orig_cuda_device = torch.cuda.device
    orig_empty_cache = torch.cuda.empty_cache
    orig_empty_host_cache = torch.accelerator.memory.empty_host_cache
    orig_release_unused = tuning_mod.release_unused
    orig_tuning_limits = tuning_mod.tuning_limits

    def run_case(*, device, is_integrated, requests, initial_config, with_arena=False):
        host_memory.os.name = "posix"
        host_memory.device_memory_info = lambda ordinal: (8 << 30, 16 << 30)
        torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(
            name="NVIDIA GB10" if is_integrated else "RTX PRO 6000 Blackwell",
            is_integrated=is_integrated,
            major=12,
            minor=1 if is_integrated else 0,
        )
        coordinator = CollectivePreparation(dist.group.WORLD)
        job_collective_counts = []
        replay_job_sizes = []
        authorized_collectives = []

        class _FakeJob:
            def __init__(self, job_requests, selected_configs=None):
                self._requests = tuple(job_requests)
                self._selected_configs = selected_configs or {}
                self._collective_reqs = [req.collective for req in self._requests if req.collective is not None]
                if selected_configs is None:
                    job_collective_counts.append(len(self._collective_reqs))
                else:
                    replay_job_sizes.append(len(self._requests))
                self._index = 0

            def advance(self, *, collective_key=None, **_kwargs):
                if self._index < len(self._collective_reqs):
                    current = self._collective_reqs[self._index]
                    if collective_key == current.key:
                        authorized_collectives.append(collective_key)
                        self._index += 1
                    else:
                        return SimpleNamespace(
                            done=False,
                            ready_collectives=(current,),
                            ready_cache=None,
                            ready_tuning=(),
                            ready_collective_tuning=None,
                        )
                if self._index < len(self._collective_reqs):
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(self._collective_reqs[self._index],),
                        ready_cache=None,
                        ready_tuning=(),
                        ready_collective_tuning=None,
                    )
                for req in self._requests:
                    cfg = self._selected_configs.get(req.plan, initial_config)
                    object.__setattr__(
                        req.plan,
                        "_prepared",
                        SimpleNamespace(
                            closed=False,
                            device=device,
                            selection=SimpleNamespace(source="autotuned", config=cfg),
                        ),
                    )
                return SimpleNamespace(
                    done=True,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )

            def result(self):
                return SimpleNamespace(
                    coverage={req.name: {} for req in self._requests},
                    cache_hits=0,
                    benchmarked_candidates=1,
                    restored_candidates=0,
                    rejected_candidates=0,
                    elapsed_seconds=0.0,
                    parent_cute_compilations=0,
                    parent_triton_compilations=0,
                    close=lambda: None,
                )

            def close(self):
                pass

        class _Arena:
            def __init__(self):
                self.nbytes = 0
                self.finalized_groups = []

            def parallel_nbytes(self, fn):
                return 0

            def reserve(self, nbytes):
                self.nbytes = max(self.nbytes, nbytes)

            def trim(self, nbytes, *, reallocate=False):
                self.nbytes = nbytes

            def freeze(self):
                pass

            def finalize(self, *, group=None):
                self.finalized_groups.append(group is not None)

        arena = _Arena() if with_arena else None
        session = object.__new__(RecordedPreparationSession)
        session._require_collecting = lambda: None
        session._recorded_requests = {req.name: req for req in requests}
        session.is_cancelled = lambda: False
        session.tuning_replica = None
        session._replica_coordinator = None
        session._sharded = False
        session.autotune = True
        session._coordinator = coordinator
        session.device = device
        session._scratch_limit = None
        session.configure_tuning_shard = lambda r, rs: None
        session.begin = lambda job_reqs, *, autotune=None, selected_configs=None: _FakeJob(
            job_reqs, selected_configs=selected_configs
        )
        if with_arena:
            fixed_spec = ScratchBufferSpec(
                name="tiles",
                shape=(64,),
                dtype=torch.uint8,
                device=torch.device("cuda", device.ordinal),
            )
            session.candidate_memory_envelope = lambda group: MemoryRequirements(scratch=(fixed_spec,))
            session.configure_scratch_limit = lambda limit: setattr(session, "_scratch_limit", limit)
            session._reserve_scratch = lambda reqs: {"candidate_reserved_bytes": 0}
        session.requested_compile_workers = None
        session.compile_workers = 1
        session.configure_compile_workers = lambda count: None
        session.headroom_bytes = 0
        session.race_budget = None
        session.lock_gpu_clocks = False
        session._scratch_arena = arena
        session._finalizers = []
        session.synchronize = lambda: None
        session._workload_schema = 1
        session.namespace = SimpleNamespace(to_dict=lambda: {})
        session.autotune_effort = "default"
        session.native_dense_activations = False
        session._benchmark_resources = {}
        session._benchmark_restorers = {}
        session._restore_benchmark_resources = lambda: None
        session._search_limits = {}

        report = session.tune()
        return session, arena, report, job_collective_counts, replay_job_sizes, authorized_collectives

    try:
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning_mod.release_unused = lambda: None
        tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)

        gb10_48 = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"),
            max_shared_memory_per_block=232448,
            max_shared_memory_per_multiprocessor=232448,
        )
        discrete_rtx = DetectedDevice(
            rank,
            DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell"),
            max_shared_memory_per_block=101376,
            max_shared_memory_per_multiprocessor=101376,
        )
        total_shared = tuning_mod._COLLECTIVES_PER_JOB + 4

        # Case 1: Symmetric hybrid TP+DCP (mixed integrated + discrete, split_jobs=True).
        # Subgroup (0, 1) and subgroup (2, 3) each declare 1 subgroup collective before 100
        # shared (0, 1, 2, 3) collectives. Every (key, ranks) lands in identical job indices
        # across its participants, so GB10's 2-job split is preserved cleanly.
        sub_ranks = (0, 1) if rank < 2 else (2, 3)
        sub_key = "dcp01.0" if rank < 2 else "dcp23.0"
        sym_reqs = [
            replace(request(sub_key, 32), collective=CollectiveRequirement(sub_key, sub_ranks)),
            *(
                replace(
                    request(f"ar.{i}", 32),
                    collective=CollectiveRequirement(f"ar.{i}", (0, 1, 2, 3)),
                )
                for i in range(total_shared)
            ),
        ]
        _, _, _, job_counts, _, authorized = run_case(
            device=gb10_48 if rank == 0 else discrete_rtx,
            is_integrated=(rank == 0),
            requests=sym_reqs,
            initial_config=rank + 1,
        )
        assert job_counts == [tuning_mod._COLLECTIVES_PER_JOB, 5]
        assert authorized == [sub_key, *(f"ar.{i}" for i in range(total_shared))]

        # Case 2: Asymmetric subgroup collective (dcp23.0 only on ranks 2, 3) + 100 shared
        # (0, 1, 2, 3) collectives with split_jobs=True. Naive per-rank counting places ar.95
        # in job 0 on ranks (0, 1) and job 1 on ranks (2, 3); per-collective alignment detects
        # the conflict and falls back to one unsplit job on all 4 ranks instead of aborting.
        asym_reqs = [
            *(
                [replace(request("dcp23.0", 32), collective=CollectiveRequirement("dcp23.0", (2, 3)))]
                if rank >= 2
                else []
            ),
            *(
                replace(
                    request(f"ar.{i}", 32),
                    collective=CollectiveRequirement(f"ar.{i}", (0, 1, 2, 3)),
                )
                for i in range(total_shared)
            ),
        ]
        _, _, _, job_counts, _, authorized = run_case(
            device=gb10_48 if rank == 0 else discrete_rtx,
            is_integrated=(rank == 0),
            requests=asym_reqs,
            initial_config=rank + 1,
        )
        assert job_counts == ([total_shared] if rank < 2 else [total_shared + 1])
        expected_auth = (
            [f"ar.{i}" for i in range(total_shared)]
            if rank < 2
            else ["dcp23.0", *(f"ar.{i}" for i in range(total_shared))]
        )
        assert authorized == expected_auth

        # Case 3: Homogeneous integrated GPUs with identical local catalogs (self._sharded=True)
        # and unequal independent subgroup collective counts (0 on ranks 0, 1 vs 100 on ranks 2, 3).
        # Unequal job lengths under _sharded=True fall back to one unsplit job on all 4 ranks.
        sharded_asym_reqs = [
            request("shared.proj", 32),
            *(
                [
                    replace(
                        request(f"dcp23.{i}", 32),
                        collective=CollectiveRequirement(f"dcp23.{i}", (2, 3)),
                    )
                    for i in range(total_shared)
                ]
                if rank >= 2
                else []
            ),
        ]
        session, _, _, job_counts, _, _ = run_case(
            device=gb10_48,
            is_integrated=True,
            requests=sharded_asym_reqs,
            initial_config=1,
        )
        assert session._sharded is True
        assert job_counts == ([0] if rank < 2 else [total_shared])

        # Case 4: Padded reconcile_selections replay (Should Fix #1).
        # Homogeneous integrated GPUs, unequal local catalogs (partial_shards=True, _sharded=False),
        # ranks (0, 1) have only local requests (1 raw job) while ranks (2, 3) have 100 subgroup
        # collectives (2 raw jobs). Divergent initial selections trigger reconcile_selections
        # replay (changed=True); all 4 ranks must replay over the same 2 padded jobs without
        # desynchronizing Gloo before agree_selections / collective arena.finalize.
        replay_reqs = [request("shared.proj", 32)]
        if rank == 0:
            replay_reqs.append(request("rank0.only", 64))
        elif rank >= 2:
            replay_reqs.extend(
                replace(
                    request(f"dcp23.{i}", 32),
                    collective=CollectiveRequirement(f"dcp23.{i}", (2, 3)),
                )
                for i in range(total_shared)
            )
        session, arena, report, job_counts, replay_sizes, _ = run_case(
            device=gb10_48,
            is_integrated=True,
            requests=replay_reqs,
            initial_config=1 if rank == 0 else 2,
            with_arena=True,
        )
        assert session._hardware_matches is True
        assert session._sharded is False
        assert len(replay_sizes) == 2
        if rank < 2:
            assert replay_sizes == [len(replay_reqs), 0]
        else:
            assert replay_sizes[0] > 0 and replay_sizes[1] > 0
            assert sum(replay_sizes) == len(replay_reqs)
        selected = {item["name"]: item["config"] for item in report["selections"]}
        assert selected["shared.proj"] == {"width": 1}
        assert arena.finalized_groups == [True]

        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        torch.cuda.get_device_properties = orig_get_props
        host_memory.device_memory_info = orig_dev_mem
        host_memory.os.name = orig_os_name
        torch.cuda.device = orig_cuda_device
        torch.cuda.empty_cache = orig_empty_cache
        torch.accelerator.memory.empty_host_cache = orig_empty_host_cache
        tuning_mod.release_unused = orig_release_unused
        tuning_mod.tuning_limits = orig_tuning_limits
        dist.destroy_process_group()


def test_split_job_alignment_and_padded_reconcile_replay_over_gloo(tmp_path):
    _run_gloo_workers(
        _gloo_split_job_alignment_and_replay_worker,
        4,
        tmp_path,
        "gloo_split_job_alignment_and_replay_store",
    )
