# SPDX-License-Identifier: Apache-2.0

"""Independent context groups retain their own collective selection checks."""

from types import SimpleNamespace

import pytest
import torch.distributed as dist

from ignition.preparation.collectives import CollectivePreparation


@pytest.mark.parametrize("rank,mismatch", [(0, 1), (8, 9)])
@pytest.mark.parametrize("event", ["pending", "collective_tuning", "tuning", "callback_pending", "callback_tuning"])
def test_selection_checks_follow_local_group_after_readiness_exchange(monkeypatch, rank, mismatch, event):
    owner = object.__new__(CollectivePreparation)
    owner.group = None
    owner.ranks = tuple(range(16))
    owner.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    name = "layer.attention.combine"
    states = []
    for peer in owner.ranks:
        ranks = tuple(range(peer // 8 * 8, peer // 8 * 8 + 8))
        pending = ((name, ranks),)
        contribution = SimpleNamespace(key=name, ranks=ranks)
        states.append({
            "pending": (False, pending, None, None, (), None),
            "collective_tuning": (False, (), None, None, (), contribution),
            "tuning": (False, (), None, None, (contribution,), None),
            "callback_pending": (pending, None),
            "callback_tuning": ((), contribution),
        }[event])
    owner._remember_operation_ranks(states)

    def gather(output, local, *, group):
        for peer in owner.ranks:
            if peer == rank:
                output[peer] = local
            else:
                peer_ranks = tuple(range(peer // 8 * 8, peer // 8 * 8 + 8))
                output[peer] = (
                    {name: ("comm", '"different"' if peer == mismatch else '"same"')},
                    {name: peer_ranks},
                )

    monkeypatch.setattr(dist, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="kernel selections differ"):
        owner.agree_selections([{"name": name, "component": "comm", "config": "same"}])


@pytest.mark.parametrize("rank", [0, 8])
def test_selection_checks_allow_different_choices_between_context_groups(monkeypatch, rank):
    owner = object.__new__(CollectivePreparation)
    owner.group = None
    owner.ranks = tuple(range(16))
    owner.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    name = "layer.attention.combine"
    states = [
        (False, ((name, tuple(range(peer // 8 * 8, peer // 8 * 8 + 8))),), None, None, (), None)
        for peer in owner.ranks
    ]
    owner._remember_operation_ranks(states)

    def gather(output, local, *, group):
        for peer in owner.ranks:
            if peer == rank:
                output[peer] = local
            else:
                peer_ranks = tuple(range(peer // 8 * 8, peer // 8 * 8 + 8))
                output[peer] = (
                    {name: ("comm", '"group-a"' if peer < 8 else '"group-b"')},
                    {name: peer_ranks},
                )

    monkeypatch.setattr(dist, "all_gather_object", gather)
    owner.agree_selections([{"name": name, "component": "comm",
                             "config": "group-a" if rank < 8 else "group-b"}])


def test_prepare_raises_on_deadlocked_collective_keys(monkeypatch):
    owner = object.__new__(CollectivePreparation)
    owner.group = None
    owner.ranks = (0, 1)
    owner.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    req0 = SimpleNamespace(key="op.a", step="catalog", ranks=(0, 1))
    req1 = SimpleNamespace(key="op.b", step="catalog", ranks=(0, 1))

    class FakeJob:
        def __init__(self):
            self.closed = False

        def advance(self, **kwargs):
            return SimpleNamespace(
                done=False, ready_collectives=(), ready_cache=None,
                ready_tuning=(), ready_collective_tuning=req0,
            )

        def close(self):
            self.closed = True

    job = FakeJob()
    session = SimpleNamespace(begin=lambda requests, autotune=None: job)
    owner._exchange_progress = lambda local: [
        local,
        (False, (), None, None, (), req1),
    ]
    with pytest.raises(RuntimeError, match="collective preparation deadlocked across ranks:.*op\\.a.*op\\.b"):
        owner.prepare(session, ())
    assert job.closed


def test_prepare_allows_one_subgroup_to_advance_while_other_waits(monkeypatch):
    owner = object.__new__(CollectivePreparation)
    owner.group = None
    owner.ranks = (0, 1, 2, 3)
    owner.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    req_all = SimpleNamespace(key="tp.all", step="catalog", ranks=(0, 1, 2, 3))
    req_sub = SimpleNamespace(key="dcp.sub", step="catalog", ranks=(2, 3))

    class FakeJob:
        def __init__(self):
            self.calls = 0

        def advance(self, **kwargs):
            self.calls += 1
            if kwargs.get("collective_tuning") is not None:
                return SimpleNamespace(
                    done=True, ready_collectives=(), ready_cache=None,
                    ready_tuning=(), ready_collective_tuning=None,
                )
            return SimpleNamespace(
                done=False, ready_collectives=(), ready_cache=None,
                ready_tuning=(), ready_collective_tuning=req_all,
            )

        def result(self):
            return "ok"

        def close(self):
            pass

    job = FakeJob()
    session = SimpleNamespace(begin=lambda requests, autotune=None: job)
    round_num = {"value": 0}

    def exchange(local):
        round_num["value"] += 1
        if round_num["value"] == 1:
            # Ranks 0,1 wait on TP collective while ranks 2,3 advance their DCP subgroup.
            return [
                local,
                (False, (), None, None, (), req_all),
                (False, (), None, None, (), req_sub),
                (False, (), None, None, (), req_sub),
            ]
        if round_num["value"] == 2:
            # All 4 ranks now match on req_all.
            return [local] * 4
        return [(True, (), None, None, (), None)] * 4

    owner._exchange_progress = exchange
    assert owner.prepare(session, ()) == "ok"


def test_collective_tuning_polling_strips_heavy_payload_and_exchanges_in_subgroup(monkeypatch):
    import pickle
    from ignition.preparation.collectives import _CollectiveTuningHeader

    owner = object.__new__(CollectivePreparation)
    owner.group = "tp4"
    owner.ranks = (0, 1, 2, 3)
    owner.control_groups = {(0, 1, 2, 3): "tp4", (2, 3): "dcp2"}
    owner.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    heavy_payload = {"candidates": [f"cand-{i:04d}-" + ("x" * 200) for i in range(512)]}
    req_all = SimpleNamespace(key="tp.all", step="catalog", ranks=(0, 1, 2, 3), payload=heavy_payload)
    header_all = _CollectiveTuningHeader("tp.all", (0, 1, 2, 3), "catalog")
    header_sub = _CollectiveTuningHeader("dcp.sub", (2, 3), "queued/1")
    received_authorizations = []

    class FakeJob:
        def advance(self, **kwargs):
            received_authorizations.append(kwargs)
            if kwargs.get("collective_tuning") is not None:
                return SimpleNamespace(
                    done=True, ready_collectives=(), ready_cache=None,
                    ready_tuning=(), ready_collective_tuning=None,
                )
            return SimpleNamespace(
                done=False, ready_collectives=(), ready_cache=None,
                ready_tuning=(), ready_collective_tuning=req_all,
            )

        def result(self):
            return "ok"

        def close(self):
            pass

    polled_sizes = []
    subgroup_calls = []

    def exchange_progress(local):
        polled_sizes.append(len(pickle.dumps(local)))
        assert isinstance(local[5], _CollectiveTuningHeader) or local[0]
        if len(polled_sizes) <= 3:
            # Ranks 0,1 wait on giant TP4 catalog while ranks 2,3 advance their DCP2 subgroup.
            return [
                local,
                (False, (), None, None, (), header_all),
                (False, (), None, None, (), header_sub),
                (False, (), None, None, (), header_sub),
            ]
        if len(polled_sizes) == 4:
            return [local] * 4
        return [(True, (), None, None, (), None)] * 4

    def exchange_subgroup(value, ranks):
        subgroup_calls.append((ranks, value))
        return tuple(value for _ in ranks)

    owner._exchange_progress = exchange_progress
    owner._exchange_subgroup_payload = exchange_subgroup
    job = FakeJob()
    session = SimpleNamespace(begin=lambda requests, autotune=None: job)

    assert owner.prepare(session, ()) == "ok"
    # Every progress-polling packet stayed well under the 2040-byte fast-path limit (no 100 KiB catalog broadcast).
    assert max(polled_sizes) < 512
    assert len(pickle.dumps(req_all)) > 100_000
    # Heavy catalog payload was exchanged exactly once, only after all 4 ranks matched.
    assert subgroup_calls == [((0, 1, 2, 3), req_all)]
    assert received_authorizations[4]["collective_tuning"] == (req_all,) * 4


def test_collective_tuning_requires_matching_step_before_authorization(monkeypatch):
    owner = object.__new__(CollectivePreparation)
    owner.group = None
    owner.ranks = (0, 1)
    owner.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: 0)

    req_step0 = SimpleNamespace(key="op.a", step="queued/0", ranks=(0, 1))
    req_step1 = SimpleNamespace(key="op.a", step="queued/1", ranks=(0, 1))

    class FakeJob:
        def __init__(self):
            self.closed = False

        def advance(self, **kwargs):
            return SimpleNamespace(
                done=False, ready_collectives=(), ready_cache=None,
                ready_tuning=(), ready_collective_tuning=req_step0,
            )

        def close(self):
            self.closed = True

    job = FakeJob()
    session = SimpleNamespace(begin=lambda requests, autotune=None: job)
    owner._exchange_progress = lambda local: [
        local,
        (False, (), None, None, (), req_step1),
    ]
    with pytest.raises(RuntimeError, match="collective preparation deadlocked across ranks"):
        owner.prepare(session, ())
    assert job.closed


def _check_full_group_reports(coordinator, rank):
    import pickle
    from unittest.mock import patch
    from b12x.preparation.types import (
        CollectiveTuningRequirement, FrozenMapping, PreparationProgress, TuningCacheRequirement,
    )

    def prepare(progress):
        received = []

        def advance(*, collective_key=None, collective_tuning=None, cache=None):
            if collective_tuning is None and cache is None:
                return progress
            received.extend(collective_tuning if cache is None else cache)
            return PreparationProgress(False, False, (), True)

        job = SimpleNamespace(advance=advance, result=lambda: received, close=lambda: None)
        return coordinator.prepare(SimpleNamespace(begin=lambda *a, **kw: job), ())

    def report(exchange, step, **payload):
        req = CollectiveTuningRequirement("tp4.reduce", coordinator.ranks, step, FrozenMapping(payload))
        peers = exchange(PreparationProgress(True, False, (), False, ready_collective_tuning=req))
        assert [peer.step for peer in peers] == [step] * 4
        return [peer.payload for peer in peers]

    # prepare polls once more per job to confirm completion on all ranks.
    for exchange, polls in ((coordinator, 1), (prepare, 2)):
        with patch.object(dist, "all_gather", wraps=dist.all_gather) as gather:
            queued = report(exchange, "queued/1/0/0/0", indices=(0,))
            assert all(item["indices"] == (0,) for item in queued)
            samples = report(exchange, "samples/1/0/0", indices=(0,), samples=((rank + 1.0, rank + 2.0),),
                             cancel=rank == 2)
            assert [item["samples"] for item in samples] == [((i + 1.0, i + 2.0),) for i in range(4)]
            assert [item["cancel"] for item in samples] == [False, False, True, False]
            assert gather.call_count == 2 * polls

        # Only rank 3 overflows. All ranks must defer the report, never the whole poll.
        count = 512 if rank == 3 else 2
        with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as objects:
            large = report(exchange, "samples/2/0/0", indices=(1,), samples=((1.0,) * count,), cancel=False)
            assert [len(item["samples"][0]) for item in large] == [2, 2, 2, 512]
            assert objects.call_count == 1
            assert isinstance(objects.call_args.args[1], CollectiveTuningRequirement)

    # A large cache record has no inline report to demote. Encode each poll once.
    cache = TuningCacheRequirement(coordinator.ranks, {}, {"rank": rank, "record": "x" * 4096})
    with patch.object(pickle, "dumps", wraps=pickle.dumps) as encode:
        entries = prepare(PreparationProgress(True, False, (), False, ready_cache=cache))
        assert [entry.records["rank"] for entry in entries] == [0, 1, 2, 3]
        assert encode.call_count == 2  # cache and completion


def _gloo_subgroup_worker(rank, rendezvous, result_queue):
    import time
    from datetime import timedelta
    from b12x.preparation.types import CollectiveTuningRequirement, FrozenMapping

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=4, timeout=timedelta(seconds=30))
    try:
        coordinator = CollectivePreparation(dist.group.WORLD, timeout=timedelta(seconds=30))
        subgroups = [dist.new_group(ranks=[0, 1], backend="gloo"), dist.new_group(ranks=[2, 3], backend="gloo")]
        coordinator.register_group((0, 1), subgroups[0])
        coordinator.register_group((2, 3), subgroups[1])

        _check_full_group_reports(coordinator, rank)

        heavy = tuple(f"cand-{i:04d}-" + ("x" * 200) for i in range(600))
        req_tp4 = CollectiveTuningRequirement(
            "tp4.reduce", (0, 1, 2, 3), "catalog", FrozenMapping({"rank": rank, "candidates": heavy}),
        )

        class FakeJob:
            def __init__(self):
                self.sub_step = 0
                self.sub_steps_total = 0 if rank < 2 else 150
                self.tp4_done = False

            def advance(self, **kwargs):
                ct = kwargs.get("collective_tuning")
                if self.sub_step < self.sub_steps_total:
                    if ct is not None:
                        assert len(ct) == 2
                        assert [item.payload["rank"] for item in ct] == [2, 3]
                        assert all(item.step == f"queued/{self.sub_step}" for item in ct)
                        self.sub_step += 1
                        ct = None
                    if self.sub_step < self.sub_steps_total:
                        req = CollectiveTuningRequirement(
                            "dcp2.merge", (2, 3), f"queued/{self.sub_step}",
                            FrozenMapping({"rank": rank, "step": self.sub_step}),
                        )
                        return SimpleNamespace(
                            done=False, ready_collectives=(), ready_cache=None,
                            ready_tuning=(), ready_collective_tuning=req,
                        )
                if not self.tp4_done:
                    if ct is not None:
                        assert len(ct) == 4
                        assert [item.payload["rank"] for item in ct] == [0, 1, 2, 3]
                        assert len(ct[0].payload["candidates"]) == 600
                        self.tp4_done = True
                        return SimpleNamespace(
                            done=True, ready_collectives=(), ready_cache=None,
                            ready_tuning=(), ready_collective_tuning=None,
                        )
                    return SimpleNamespace(
                        done=False, ready_collectives=(), ready_cache=None,
                        ready_tuning=(), ready_collective_tuning=req_tp4,
                    )
                return SimpleNamespace(
                    done=True, ready_collectives=(), ready_cache=None,
                    ready_tuning=(), ready_collective_tuning=None,
                )

            def result(self):
                return f"ok-{rank}"

            def close(self):
                pass

        t0 = time.perf_counter()
        out = coordinator.prepare(SimpleNamespace(begin=lambda *a, **k: FakeJob()), ())
        elapsed = time.perf_counter() - t0
        result_queue.put((rank, out, elapsed))
    finally:
        dist.destroy_process_group()


def test_collective_tuning_subgroup_exchange_over_gloo(tmp_path):
    import torch.multiprocessing as mp

    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    rendezvous = (tmp_path / "gloo-subgroup-exchange").as_uri()
    mp.spawn(_gloo_subgroup_worker, args=(rendezvous, queue), nprocs=4, join=True)
    results = sorted(queue.get(timeout=5) for _ in range(4))
    assert [r[:2] for r in results] == [(i, f"ok-{i}") for i in range(4)]
    assert max(r[2] for r in results) < 5.0


def _local_pair_worker(rank, rendezvous, sockets):
    from datetime import timedelta
    from unittest.mock import patch
    from b12x.preparation.types import CollectiveTuningRequirement, FrozenMapping, PreparationProgress
    from ignition.preparation.collectives import local_progress_pair

    timeout = timedelta(seconds=15)
    sockets[1 - rank].close()
    connection = sockets[rank]
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timeout)
    try:
        coordinator = CollectivePreparation(dist.group.WORLD)

        def report(step, size):
            req = CollectiveTuningRequirement("reduce", (0, 1), step, FrozenMapping({"data": bytes(size)}))
            return coordinator(PreparationProgress(True, False, (), False, ready_collective_tuning=req))

        def prepare(fail):
            calls = 0

            def advance(**kwargs):
                nonlocal calls
                calls += 1
                if fail and rank == 1 and calls == 2:
                    raise ValueError("sample failed")
                return PreparationProgress(False, False, (), calls == 1 + rank)

            job = SimpleNamespace(advance=advance, result=lambda: job, close=lambda: None)
            coordinator.prepare(SimpleNamespace(begin=lambda *a, **kw: job), ())
            assert calls == 1 + rank

        with local_progress_pair(connection, timeout):
            with patch.object(dist, "all_gather", wraps=dist.all_gather) as gather:
                for step in ("queued/0", "samples/0"):
                    values = report(step, rank + 1)
                    assert [len(value.payload["data"]) for value in values] == [1, 2]
                prepare(False)
                with pytest.raises(RuntimeError, match="rank preparation failed.*1.*sample failed"):
                    prepare(True)
                assert gather.call_count == 0

            # One large sender makes both ranks defer the payload to the Gloo group.
            with patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as objects:
                values = report("samples/1", 4096 if rank else 1)
                assert [len(value.payload["data"]) for value in values] == [1, 4096]
                assert objects.call_count == 1
                assert isinstance(objects.call_args.args[1], CollectiveTuningRequirement)

        assert connection.gettimeout() is None
        with patch.object(dist, "all_gather", wraps=dist.all_gather) as gather:
            report("queued/2", 1)
            assert gather.call_count == 1
        connection.sendall(b"h")
        assert connection.recv(1) == b"h"
    finally:
        connection.close()
        dist.destroy_process_group()


def test_local_pair_progress_and_socket_handoff(tmp_path):
    import socket
    import torch.multiprocessing as mp

    root, peer = socket.socketpair()
    with root, peer:
        mp.spawn(_local_pair_worker, args=((tmp_path / "pair").as_uri(), (root, peer)), nprocs=2, join=True)


def test_collective_preparation_prevents_asymmetric_release_across_simultaneous_ops(monkeypatch):
    from ignition.preparation.collectives import _authorize_operations, _rank_can_advance

    all_ranks = (0, 1, 2, 3)
    cache_02 = SimpleNamespace(ranks=(0, 2), label="cache-02")
    cache_tp4 = SimpleNamespace(ranks=all_ranks, label="cache-tp4")
    contrib_02_r0 = SimpleNamespace(key="race", ranks=(0, 2), candidate_index=0, latency_us=10.0, assignment="a")
    contrib_02_r2 = SimpleNamespace(key="race", ranks=(0, 2), candidate_index=1, latency_us=8.0, assignment="b")
    contrib_tp4 = SimpleNamespace(key="race", ranks=all_ranks, candidate_index=0, latency_us=10.0, assignment="a")
    ct_tp4 = SimpleNamespace(key="tp.tune", step="catalog", ranks=all_ranks)
    ct_12 = SimpleNamespace(key="dcp.tune", step="catalog", ranks=(1, 2))

    # Ready cache (op 3) on (0, 2) diverts rank 0; rank 1 must wait on (0, 1) pending collective.
    ready_cache_states = [
        (False, (("dcp.gather", (0, 1)),), None, cache_02, (), None),
        (False, (("dcp.gather", (0, 1)),), None, None, (), None),
        (False, (), None, cache_02, (), None),
        (False, (), None, None, (), None),
    ]
    assert _authorize_operations(ready_cache_states, all_ranks, 0, operations=(5, 3, 4, 1)) == {
        "cache": (cache_02, cache_02)
    }
    assert _authorize_operations(ready_cache_states, all_ranks, 2, operations=(5, 3, 4, 1)) == {
        "cache": (cache_02, cache_02)
    }
    assert _authorize_operations(ready_cache_states, all_ranks, 1, operations=(5, 3, 4, 1)) == {
        "collective_key": None
    }
    assert _rank_can_advance(ready_cache_states, all_ranks, 0, ready_cache_states[0]) is True
    assert _rank_can_advance(ready_cache_states, all_ranks, 1, ready_cache_states[1]) is False

    # Ready tuning (op 4) on (0, 2) also diverts rank 0 while rank 1 waits on (0, 1).
    ready_tuning_states = [
        (False, (("dcp.gather", (0, 1)),), None, None, (contrib_02_r0,), None),
        (False, (("dcp.gather", (0, 1)),), None, None, (), None),
        (False, (), None, None, (contrib_02_r2,), None),
        (False, (), None, None, (), None),
    ]
    assert _authorize_operations(ready_tuning_states, all_ranks, 0, operations=(5, 3, 4, 1))["tuning"] is contrib_02_r2
    assert _authorize_operations(ready_tuning_states, all_ranks, 2, operations=(5, 3, 4, 1))["tuning"] is contrib_02_r2
    assert _authorize_operations(ready_tuning_states, all_ranks, 1, operations=(5, 3, 4, 1)) == {
        "collective_key": None
    }
    assert _rank_can_advance(ready_tuning_states, all_ranks, 1, ready_tuning_states[1]) is False

    # Unready higher-priority cache/tuning/collective_tuning on rank 0 falls through symmetrically
    # so both ranks 0 and 1 release their ready (0, 1) subgroup collective together.
    for unready_r0 in (
        (False, (("dcp.gather", (0, 1)),), None, cache_tp4, (), None),
        (False, (("dcp.gather", (0, 1)),), None, None, (contrib_tp4,), None),
        (False, (("dcp.gather", (0, 1)),), None, None, (), ct_tp4),
    ):
        fallthrough_states = [
            unready_r0,
            (False, (("dcp.gather", (0, 1)),), None, None, (), None),
            (False, (), None, None, (), None),
            (False, (), None, None, (), None),
        ]
        for rank in (0, 1):
            assert _authorize_operations(fallthrough_states, all_ranks, rank, operations=(5, 3, 4, 1)) == {
                "collective_key": "dcp.gather"
            }
            assert _rank_can_advance(fallthrough_states, all_ranks, rank, fallthrough_states[rank]) is True

    # Premature completion on rank 0 is detected even when rank 1 also carries unrelated
    # collective_tuning on (1, 2), and rank 2 does not enter (1, 2) against raising rank 1.
    shadowed_done = [
        (True, (), None, None, (), None),
        (False, (("dcp.gather", (0, 1)),), None, None, (), ct_12),
        (False, (), None, None, (), ct_12),
        (False, (), None, None, (), None),
    ]
    for rank in (0, 1):
        with pytest.raises(RuntimeError, match="finished before its peer's collective declaration"):
            _authorize_operations(shadowed_done, all_ranks, rank, operations=(5, 3, 4, 1))
    assert _authorize_operations(shadowed_done, all_ranks, 2, operations=(5, 3, 4, 1)) == {
        "collective_key": None
    }

    # End-to-end CollectivePreparation.prepare() on rank 1 waits on round 1 while rank 0 takes
    # cache on (0, 2), then releases dcp.gather on round 2 once rank 0 clears ready_cache.
    owner = object.__new__(CollectivePreparation)
    owner.group = None
    owner.ranks = all_ranks
    owner.operation_ranks = {}
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    seen_auths = []

    class _Rank1Job:
        def __init__(self):
            self.done = False

        def advance(self, **kwargs):
            seen_auths.append(dict(kwargs))
            if kwargs.get("collective_key") == "dcp.gather":
                self.done = True
                return SimpleNamespace(
                    done=True,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            return SimpleNamespace(
                done=False,
                ready_collectives=(SimpleNamespace(key="dcp.gather", ranks=(0, 1)),),
                ready_cache=None,
                ready_tuning=(),
                ready_collective_tuning=None,
            )

        def result(self):
            return "rank1-ok"

        def close(self):
            pass

    poll = {"n": 0}

    def exchange(local):
        poll["n"] += 1
        if poll["n"] == 1:
            return [
                (False, (("dcp.gather", (0, 1)),), None, cache_02, (), None),
                local,
                (False, (), None, cache_02, (), None),
                (False, (), None, None, (), None),
            ]
        if poll["n"] == 2:
            return [
                (False, (("dcp.gather", (0, 1)),), None, None, (), None),
                local,
                (True, (), None, None, (), None),
                (True, (), None, None, (), None),
            ]
        return [(True, (), None, None, (), None)] * 4

    owner._exchange_progress = exchange
    assert owner.prepare(SimpleNamespace(begin=lambda *a, **k: _Rank1Job()), ()) == "rank1-ok"
    assert seen_auths == [
        {"collective_key": None},
        {"collective_key": None},
        {"collective_key": "dcp.gather"},
    ]
