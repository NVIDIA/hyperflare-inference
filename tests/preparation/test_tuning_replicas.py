# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Local tuning replica coordination and cross-rank selection agreement."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch
from b12x._lib.compile_pool import CompileJob
from b12x._lib.scratch import ScratchBufferSpec
from b12x.preparation import DetectedDevice, DeviceIdentity, Knob, MemoryRequirements, Plan, TuningContract

from ignition.preparation.tuning import RecordedPreparationSession, _local_tuning_catalog
from ignition.preparation.tuning_replicas import (
    ReplicaPreparation,
    TuningComplete,
    TuningReplica,
    _any_replica_can_advance,
    authorization,
)


DEVICE_A = DetectedDevice(0, DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell"))
DEVICE_B = DetectedDevice(1, DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090"))


def _request(name, size):
    contract = TuningContract(
        component_id="test.attention",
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
        query=size,
        _compile_jobs=lambda c, d: (CompileJob.create("example:compile", size, c),),
        _memory_requirements=lambda c, d: MemoryRequirements(
            scratch=(
                ScratchBufferSpec(
                    name="tiles",
                    shape=(size * c,),
                    dtype=torch.uint8,
                    device=torch.device("cuda", d.ordinal),
                ),
            )
        ),
        _materialize=lambda s, d: s.config,
    )
    return plan.request(name=name, prepare_call=lambda s: None, benchmark_call=lambda s: None)


def _contribution(key, candidate_index, latency_us, assignment="cfg"):
    return SimpleNamespace(
        key=key,
        candidate_index=candidate_index,
        latency_us=latency_us,
        assignment=assignment,
    )


def _state(*, done=False, pending=(), error=None, cache=None, tuning=(), collective_tuning=None):
    return (done, pending, error, cache, tuning, collective_tuning)


def test_authorization_shares_local_tuning_across_all_ranks_when_enabled():
    # 2 replicas x TP2 = 4 processes.
    # Cache exchange waits for all 4 processes when share_across_ranks=True.
    partial_cache = [
        _state(cache="c0"),
        _state(),
        _state(cache="c2"),
        _state(),
    ]
    assert authorization(
        partial_cache, replica=0, rank=0, tensor_parallel=2, ranks=(0, 1), share_across_ranks=True
    ) == {"collective_key": None}

    full_cache = [_state(cache=f"c{i}") for i in range(4)]
    assert authorization(
        full_cache, replica=0, rank=0, tensor_parallel=2, ranks=(0, 1), share_across_ranks=True
    ) == {"cache": ("c0", "c1", "c2", "c3")}

    # Local tuning selects one global winner across all 4 processes.
    tuning_states = [
        _state(tuning=(_contribution("gqa", 0, 320.0, "cfg0"),)),
        _state(tuning=(_contribution("gqa", 1, 315.0, "cfg1"),)),
        _state(tuning=(_contribution("gqa", 2, 318.0, "cfg2"),)),
        _state(tuning=(_contribution("gqa", 3, 305.0, "cfg3"),)),
    ]
    for replica in range(2):
        for rank in range(2):
            allowed = authorization(
                tuning_states,
                replica=replica,
                rank=rank,
                tensor_parallel=2,
                ranks=(0, 1),
                share_across_ranks=True,
            )
            assert allowed["tuning"].candidate_index == 3
            assert allowed["tuning"].assignment == "cfg3"

    # While replica 0 waits at a local race, replica 1 still advances its replica-local collective.
    mixed_states = [
        _state(tuning=(_contribution("gqa", 0, 320.0, "cfg0"),)),
        _state(tuning=(_contribution("gqa", 1, 315.0, "cfg1"),)),
        _state(pending=(("ar0", (0, 1)),)),
        _state(pending=(("ar0", (0, 1)),)),
    ]
    assert authorization(
        mixed_states, replica=0, rank=0, tensor_parallel=2, ranks=(0, 1), share_across_ranks=True
    ) == {"collective_key": None}
    assert authorization(
        mixed_states, replica=1, rank=0, tensor_parallel=2, ranks=(0, 1), share_across_ranks=True
    ) == {"collective_key": "ar0"}

    # Mismatched race keys across TP ranks raise explicitly.
    mismatched = [
        _state(tuning=(_contribution("gqa", 0, 320.0),)),
        _state(tuning=(_contribution("other", 1, 315.0),)),
        _state(tuning=(_contribution("gqa", 2, 318.0),)),
        _state(tuning=(_contribution("gqa", 3, 305.0),)),
    ]
    with pytest.raises(RuntimeError, match="tuning ranks declared different candidate races"):
        authorization(mismatched, replica=0, rank=0, tensor_parallel=2, ranks=(0, 1), share_across_ranks=True)


def test_authorization_corresponding_rank_mode_scopes_to_replica_peers():
    # Rank 0 peers (processes 0 and 2) can exchange while rank 1 peers (1 and 3) are busy.
    states = [
        _state(tuning=(_contribution("gqa", 0, 320.0, "cfg0"),)),
        _state(),
        _state(tuning=(_contribution("gqa", 1, 310.0, "cfg1"),)),
        _state(),
    ]
    allowed = authorization(states, replica=0, rank=0, tensor_parallel=2, ranks=(0, 1), share_across_ranks=False)
    assert allowed["tuning"].candidate_index == 1
    assert authorization(
        states, replica=0, rank=1, tensor_parallel=2, ranks=(0, 1), share_across_ranks=False
    ) == {"collective_key": None}


def _gloo_replica_worker(replica, rank, store_path, queue):
    role = TuningReplica(store_path, replica, replicas=2, tensor_parallel=2)
    coord = ReplicaPreparation(role, rank, ranks=(0, 1), share_across_ranks=True)
    global_idx = replica * 2 + rank
    latencies = (320.0, 315.0, 318.0, 302.5)
    received = {}

    class _FakeJob:
        def __init__(self):
            self.step = 0

        def advance(self, **allowed):
            if self.step == 0:
                self.step = 1
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(),
                    ready_cache=f"cache-{global_idx}",
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            if self.step == 1:
                if "cache" not in allowed:
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(),
                        ready_cache=f"cache-{global_idx}",
                        ready_tuning=(),
                        ready_collective_tuning=None,
                    )
                received["cache"] = allowed["cache"]
                self.step = 2
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(_contribution("gqa", global_idx, latencies[global_idx], f"cfg-{global_idx}"),),
                    ready_collective_tuning=None,
                )
            if self.step == 2:
                if "tuning" not in allowed:
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(),
                        ready_cache=None,
                        ready_tuning=(
                            _contribution("gqa", global_idx, latencies[global_idx], f"cfg-{global_idx}"),
                        ),
                        ready_collective_tuning=None,
                    )
                received["tuning"] = (allowed["tuning"].candidate_index, allowed["tuning"].assignment)
                self.step = 3
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(SimpleNamespace(key="ar-0", ranks=(0, 1)),),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            if self.step == 3:
                if allowed.get("collective_key") != "ar-0":
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(SimpleNamespace(key="ar-0", ranks=(0, 1)),),
                        ready_cache=None,
                        ready_tuning=(),
                        ready_collective_tuning=None,
                    )
                received["collective"] = allowed["collective_key"]
                self.step = 4
                return SimpleNamespace(
                    done=True,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            raise AssertionError(f"unexpected step {self.step}")

        def result(self):
            return received

        def close(self):
            pass

    class _FakeSession:
        def begin(self, requests, *, autotune):
            return _FakeJob()

    try:
        out = coord.prepare(_FakeSession(), (), progress=None, autotune=True)
        queue.put((global_idx, ("ok", out)))
    except BaseException as exc:
        queue.put((global_idx, ("err", repr(exc))))
        raise


def test_replica_preparation_over_gloo_shares_single_winner_across_all_ranks(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "replica_gloo_store"
    procs = [
        ctx.Process(target=_gloo_replica_worker, args=(replica, rank, str(store), queue))
        for replica in range(2)
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0, 0, 0, 0]
    results = dict(queue.get(timeout=5) for _ in range(4))
    for idx in range(4):
        status, payload = results[idx]
        assert status == "ok", payload
        assert payload["cache"] == ("cache-0", "cache-1", "cache-2", "cache-3")
        assert payload["tuning"] == (3, "cfg-3")
        assert payload["collective"] == "ar-0"


def _make_replica_session(
    monkeypatch,
    *,
    req,
    replica_index,
    rank,
    gathered_reports,
    reconcile_return,
    events,
    shard_calls,
    replica_holder,
):
    import torch.distributed as dist

    class _FakeCoordinator:
        ranks = (0, 1)
        local_ranks = 2
        spans_hosts = False
        group = object()

        def prepare(self, session, job, *, progress=None, autotune=None, selected_configs=None):
            events.append(("coordinator.prepare", bool(selected_configs), shard_calls[-1] if shard_calls else None))
            if selected_configs:
                for plan, config in selected_configs.items():
                    object.__setattr__(
                        plan,
                        "_prepared",
                        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=config)),
                    )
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

        def reconcile_selections(self, requests):
            events.append(("reconcile_selections", len(requests)))
            return reconcile_return

        def agree_selections(self, selections):
            events.append(("agree_selections", [item["config"] for item in selections]))

        def barrier(self, name, ranks):
            events.append(("barrier", name, tuple(ranks)))

    class _FakeReplicaPreparation:
        def __init__(self, role, r, *, ranks, share_across_ranks=False):
            self.role = role
            self.rank = r
            self.ranks = tuple(ranks)
            self.share_across_ranks = share_across_ranks
            replica_holder.append(self)

        def gather(self, value):
            if isinstance(value, tuple):
                return gathered_reports
            return [value] * self.role.processes

        def prepare(self, session, requests, *, progress=None, autotune=None):
            events.append(("replica.prepare", self.share_across_ranks, shard_calls[-1] if shard_calls else None))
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

    monkeypatch.setattr(dist, "get_rank", lambda: rank)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name="RTX PRO 6000 Blackwell", is_integrated=False, major=12, minor=0),
    )
    monkeypatch.setattr("ignition.preparation.tuning_replicas.ReplicaPreparation", _FakeReplicaPreparation)
    monkeypatch.setattr(torch.cuda, "device", lambda ordinal: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.accelerator.memory, "empty_host_cache", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.release_unused", lambda: None)
    monkeypatch.setattr("ignition.preparation.tuning.tuning_limits", lambda *a, **kw: (1, 1 << 20))
    monkeypatch.setattr("ignition.preparation.tuning.cpu_workers", lambda *a, **kw: 1)

    object.__setattr__(
        req.plan,
        "_prepared",
        SimpleNamespace(closed=False, selection=SimpleNamespace(source="autotuned", config=1)),
    )

    session = object.__new__(RecordedPreparationSession)
    session._require_collecting = lambda: None
    session._recorded_requests = {req.name: req}
    session.is_cancelled = lambda: False
    session.tuning_replica = TuningReplica("unused", replica_index, replicas=2, tensor_parallel=2)
    session._replica_coordinator = None
    session._sharded = False
    session.autotune = True
    session._coordinator = _FakeCoordinator()
    session.device = DEVICE_A
    session.configure_tuning_shard = lambda r, rs: shard_calls.append((r, tuple(rs)))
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
    session.close = lambda: events.append(("close",))
    return session


def test_recorded_session_tune_with_homogeneous_replicas_shards_across_all_processes(monkeypatch):
    req = _request("prefill4096.layer0.attention", 32)
    catalog = _local_tuning_catalog((req,))
    events, shard_calls, holder = [], [], []
    session = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=0,
        rank=1,
        gathered_reports=[(DEVICE_A.identity, catalog)] * 4,
        reconcile_return=({}, False),
        events=events,
        shard_calls=shard_calls,
        replica_holder=holder,
    )

    session.tune()

    assert holder[0].share_across_ranks is True
    assert shard_calls == [(1, (0, 1, 2, 3))]
    assert ("replica.prepare", True, (1, (0, 1, 2, 3))) in events
    assert ("reconcile_selections", 1) in events
    assert ("agree_selections", [{"width": 1}]) in events


def test_recorded_session_tune_with_unequal_replica_catalogs_reconciles_serving_replica(monkeypatch):
    req = _request("prefill4096.layer0.attention", 32)
    other = _request("prefill4096.layer0.attention", 64)
    cat0 = _local_tuning_catalog((req,))
    cat1 = _local_tuning_catalog((other,))
    events, shard_calls, holder = [], [], []
    session = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=0,
        rank=0,
        # Corresponding ranks match (0==2, 1==3), but TP rank 0 != TP rank 1.
        gathered_reports=[
            (DEVICE_A.identity, cat0),
            (DEVICE_B.identity, cat1),
            (DEVICE_A.identity, cat0),
            (DEVICE_B.identity, cat1),
        ],
        reconcile_return=({req.plan: 2}, True),
        events=events,
        shard_calls=shard_calls,
        replica_holder=holder,
    )

    session.tune()

    assert holder[0].share_across_ranks is False
    # Sharded across replicas (0, 1), temporarily reset to (0, (0,)) for reconciliation replay, then restored.
    assert shard_calls == [(0, (0, 1)), (0, (0,)), (0, (0, 1))]
    assert ("replica.prepare", False, (0, (0, 1))) in events
    assert ("reconcile_selections", 1) in events
    assert ("coordinator.prepare", True, (0, (0,))) in events
    assert all(ev[0] != "agree_selections" for ev in events)


def test_recorded_session_tune_non_serving_replica_skips_reconcile_and_raises_tuning_complete(monkeypatch):
    req = _request("prefill4096.layer0.attention", 32)
    catalog = _local_tuning_catalog((req,))
    events, shard_calls, holder = [], [], []
    session = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=1,
        rank=1,
        gathered_reports=[(DEVICE_A.identity, catalog)] * 4,
        reconcile_return=({req.plan: 2}, True),
        events=events,
        shard_calls=shard_calls,
        replica_holder=holder,
    )

    with pytest.raises(TuningComplete):
        session.tune()

    assert holder[0].share_across_ranks is True
    assert shard_calls == [(3, (0, 1, 2, 3))]
    assert all(ev[0] not in ("reconcile_selections", "agree_selections") for ev in events)
    assert ("barrier", "tuning_complete", (0, 1)) in events
    assert ("close",) in events


def test_authorization_2x_tp4_dcp2_subgroups_advance_independently_per_replica():
    # 2 replicas x TP4 = 8 processes; DCP=2 subgroups are (0, 1) and (2, 3) within each replica.
    ranks = (0, 1, 2, 3)
    req_dcp01_r0 = SimpleNamespace(key="dcp.combine", step="catalog", ranks=(0, 1), replica=0)
    req_dcp23_r0 = SimpleNamespace(key="dcp.combine", step="catalog", ranks=(2, 3), replica=0)
    req_tp4_r0 = SimpleNamespace(key="tp.reduce", step="catalog", ranks=(0, 1, 2, 3), replica=0)

    # Replica 0 subgroup (0, 1) advances a DCP=2 collective while (2, 3) compiles and replica 1 is at local tuning.
    states = [
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(),
        _state(),
        _state(tuning=(_contribution("gqa", 4, 300.0, "cfg4"),)),
        _state(tuning=(_contribution("gqa", 5, 301.0, "cfg5"),)),
        _state(tuning=(_contribution("gqa", 6, 302.0, "cfg6"),)),
        _state(tuning=(_contribution("gqa", 7, 303.0, "cfg7"),)),
    ]
    for rank in (0, 1):
        assert authorization(
            states, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": "dcp.gather"}
    for rank in (2, 3):
        assert authorization(
            states, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": None}
    for rank in range(4):
        assert authorization(
            states, replica=1, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": None}

    # Both DCP=2 subgroups in replica 0 advance concurrently with disjoint member tuples.
    both_subgroups = [
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("dcp.gather", (2, 3)),)),
        _state(pending=(("dcp.gather", (2, 3)),)),
        _state(),
        _state(),
        _state(),
        _state(),
    ]
    for rank in range(4):
        assert authorization(
            both_subgroups, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": "dcp.gather"}

    # Subgroup (0, 1) waits at full-TP4 collective tuning while subgroup (2, 3) advances its DCP=2 tuning first.
    staggered = [
        _state(collective_tuning=req_tp4_r0),
        _state(collective_tuning=req_tp4_r0),
        _state(collective_tuning=req_dcp23_r0),
        _state(collective_tuning=req_dcp23_r0),
        _state(collective_tuning=req_dcp01_r0),
        _state(collective_tuning=req_dcp01_r0),
        _state(),
        _state(),
    ]
    for rank in (0, 1):
        assert authorization(
            staggered, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": None}
    for rank in (2, 3):
        assert authorization(
            staggered, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_tuning": (req_dcp23_r0, req_dcp23_r0)}
    # Replica 1's subgroup (0, 1) advances independently of replica 0.
    for rank in (0, 1):
        assert authorization(
            staggered, replica=1, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_tuning": (req_dcp01_r0, req_dcp01_r0)}

    # Premature completion in subgroup (2, 3) does not fail subgroup (0, 1), but fails its own subgroup.
    done_in_23 = [
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(done=True),
        _state(pending=(("dcp.gather", (2, 3)),)),
        _state(),
        _state(),
        _state(),
        _state(),
    ]
    assert authorization(
        done_in_23, replica=0, rank=0, tensor_parallel=4, ranks=ranks, share_across_ranks=True
    ) == {"collective_key": "dcp.gather"}
    with pytest.raises(RuntimeError, match="finished before its replica's collective"):
        authorization(
            done_in_23, replica=0, rank=2, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        )
    with pytest.raises(RuntimeError, match="finished before its replica's collective"):
        authorization(
            done_in_23, replica=0, rank=3, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        )

    # Subgroup outside TP group or not containing calling rank raises ValueError.
    bad_group = [_state(pending=(("bad", (2, 3)),))] + [_state()] * 7
    with pytest.raises(ValueError, match="subgroup containing the local rank"):
        authorization(
            bad_group, replica=0, rank=0, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        )
    outside_group = [_state(pending=(("bad", (0, 4)),))] + [_state()] * 7
    with pytest.raises(ValueError, match="subgroup containing the local rank"):
        authorization(
            outside_group, replica=0, rank=0, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        )


def _gloo_2x_tp4_dcp2_worker(replica, rank, store_path, queue):
    role = TuningReplica(store_path, replica, replicas=2, tensor_parallel=4)
    coord = ReplicaPreparation(role, rank, ranks=(0, 1, 2, 3), share_across_ranks=True)
    global_idx = replica * 4 + rank
    subgroup = (0, 1) if rank < 2 else (2, 3)
    latencies = (340.0, 330.0, 320.0, 310.0, 305.0, 299.0, 315.0, 325.0)
    received = {}

    class _FakeHybridDcpJob:
        def __init__(self):
            self.step = 0
            # Subgroup (2, 3) executes an extra collective_tuning step before TP4 so (0, 1) must wait.
            self.extra_sub_steps = 2 if rank >= 2 else 0

        def advance(self, **allowed):
            if self.step == 0:
                self.step = 1
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(),
                    ready_cache=f"cache-{global_idx}",
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            if self.step == 1:
                if "cache" not in allowed:
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(),
                        ready_cache=f"cache-{global_idx}",
                        ready_tuning=(),
                        ready_collective_tuning=None,
                    )
                received["cache"] = allowed["cache"]
                self.step = 2
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(_contribution("mla", global_idx, latencies[global_idx], f"cfg-{global_idx}"),),
                    ready_collective_tuning=None,
                )
            if self.step == 2:
                if "tuning" not in allowed:
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(),
                        ready_cache=None,
                        ready_tuning=(
                            _contribution("mla", global_idx, latencies[global_idx], f"cfg-{global_idx}"),
                        ),
                        ready_collective_tuning=None,
                    )
                received["tuning"] = (allowed["tuning"].candidate_index, allowed["tuning"].assignment)
                self.step = 3
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(SimpleNamespace(key="dcp.gather", ranks=subgroup),),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            if self.step == 3:
                if allowed.get("collective_key") != "dcp.gather":
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(SimpleNamespace(key="dcp.gather", ranks=subgroup),),
                        ready_cache=None,
                        ready_tuning=(),
                        ready_collective_tuning=None,
                    )
                received["dcp_gather"] = subgroup
                self.step = 4
            if self.step == 4:
                if self.extra_sub_steps > 0:
                    ct = allowed.get("collective_tuning")
                    if ct is not None:
                        assert len(ct) == 2
                        assert tuple(item.rank for item in ct) == subgroup
                        self.extra_sub_steps -= 1
                        ct = None
                    if self.extra_sub_steps > 0:
                        req = SimpleNamespace(
                            key="dcp.combine",
                            ranks=subgroup,
                            step=f"queued/{self.extra_sub_steps}",
                            rank=rank,
                        )
                        return SimpleNamespace(
                            done=False,
                            ready_collectives=(),
                            ready_cache=None,
                            ready_tuning=(),
                            ready_collective_tuning=req,
                        )
                self.step = 5
                return SimpleNamespace(
                    done=False,
                    ready_collectives=(SimpleNamespace(key="tp4.reduce", ranks=(0, 1, 2, 3)),),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            if self.step == 5:
                if allowed.get("collective_key") != "tp4.reduce":
                    return SimpleNamespace(
                        done=False,
                        ready_collectives=(SimpleNamespace(key="tp4.reduce", ranks=(0, 1, 2, 3)),),
                        ready_cache=None,
                        ready_tuning=(),
                        ready_collective_tuning=None,
                    )
                received["tp4_reduce"] = (0, 1, 2, 3)
                self.step = 6
                return SimpleNamespace(
                    done=True,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )
            raise AssertionError(f"unexpected step {self.step}")

        def result(self):
            return received

        def close(self):
            pass

    class _FakeSession:
        def begin(self, requests, *, autotune):
            return _FakeHybridDcpJob()

    try:
        out = coord.prepare(_FakeSession(), (), progress=None, autotune=True)
        queue.put((global_idx, ("ok", out, dict(coord.operation_ranks))))
    except BaseException as exc:
        queue.put((global_idx, ("err", repr(exc), {})))
        raise


def test_replica_preparation_2x_tp4_dcp2_over_gloo(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "replica_2x_tp4_dcp2_store"
    procs = [
        ctx.Process(target=_gloo_2x_tp4_dcp2_worker, args=(replica, rank, str(store), queue))
        for replica in range(2)
        for rank in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0] * 8
    results = dict(queue.get(timeout=5) for _ in range(8))
    for replica in range(2):
        for rank in range(4):
            idx = replica * 4 + rank
            subgroup = (0, 1) if rank < 2 else (2, 3)
            status, payload, op_ranks = results[idx]
            assert status == "ok", payload
            assert payload["cache"] == tuple(f"cache-{i}" for i in range(8))
            assert payload["tuning"] == (5, "cfg-5")
            assert payload["dcp_gather"] == subgroup
            assert payload["tp4_reduce"] == (0, 1, 2, 3)
            assert op_ranks["dcp.gather"] == subgroup
            assert op_ranks["tp4.reduce"] == (0, 1, 2, 3)
            if rank >= 2:
                assert op_ranks["dcp.combine"] == (2, 3)


def test_any_replica_can_advance_handles_simultaneous_ready_tuning_or_cache_and_collectives():
    # Replica 0 has both ready_tuning/ready_cache and a ready DCP subgroup collective, while
    # replica 1 waits at an unmatched subgroup collective. Replica 0 advances its collective in
    # authorization(), so _any_replica_can_advance() must return True instead of declaring deadlock.
    ranks = (0, 1, 2, 3)
    for extra in (
        {"tuning": (_contribution("gqa", 0, 100.0, "cfg0"),)},
        {"cache": "cache-r0"},
    ):
        states = [
            _state(pending=(("dcp.gather", (0, 1)),), **extra),
            _state(pending=(("dcp.gather", (0, 1)),), **extra),
            _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
            _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
            _state(pending=(("dcp.gather", (0, 1)),)),
            _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
            _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
            _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
        ]
        assert authorization(
            states, replica=0, rank=0, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": "dcp.gather"}
        assert authorization(
            states, replica=1, rank=0, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": None}
        assert _any_replica_can_advance(
            states, replicas=2, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) is True

    # Genuine deadlock: no replica can advance cache, tuning, or any subgroup collective.
    deadlocked = [
        _state(pending=(("dcp.gather", (0, 1)),), tuning=(_contribution("gqa", 0, 100.0, "cfg0"),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),), tuning=(_contribution("gqa", 1, 100.0, "cfg1"),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
    ]
    assert _any_replica_can_advance(
        deadlocked, replicas=2, tensor_parallel=4, ranks=ranks, share_across_ranks=True
    ) is False


def test_authorization_simultaneous_collective_tuning_and_pending_collectives():
    ranks = (0, 1, 2, 3)
    req_tp4 = SimpleNamespace(key="tp.tune", step="catalog", ranks=(0, 1, 2, 3))
    req_02 = SimpleNamespace(key="dcp.tune", step="catalog", ranks=(0, 2))
    req_12 = SimpleNamespace(key="dcp.tune", step="catalog", ranks=(1, 2))

    # Unready collective_tuning on rank 0 falls through symmetrically so both (0, 1) ranks
    # release the ready subgroup collective together instead of releasing rank 1 alone.
    unready_ct_sub = [
        _state(collective_tuning=req_tp4, pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
        _state(pending=(("tp.reduce", (0, 1, 2, 3)),)),
        _state(),
        _state(),
        _state(),
        _state(),
    ]
    for rank in (0, 1):
        assert authorization(
            unready_ct_sub, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": "dcp.gather"}
    assert _any_replica_can_advance(
        unready_ct_sub, replicas=2, tensor_parallel=4, ranks=ranks, share_across_ranks=True
    ) is True

    # Full-TP4 collective also releases symmetrically across all 4 ranks when rank 0 holds
    # an unready collective_tuning requirement.
    unready_ct_full = [
        _state(collective_tuning=req_tp4, pending=(("tp.barrier", (0, 1, 2, 3)),)),
        _state(pending=(("tp.barrier", (0, 1, 2, 3)),)),
        _state(pending=(("tp.barrier", (0, 1, 2, 3)),)),
        _state(pending=(("tp.barrier", (0, 1, 2, 3)),)),
        _state(),
        _state(),
        _state(),
        _state(),
    ]
    for rank in range(4):
        assert authorization(
            unready_ct_full, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_key": "tp.barrier"}

    # Ready collective_tuning on overlapping subgroup (0, 2) diverts rank 0 on this poll;
    # rank 1 must wait instead of entering the (0, 1) collective barrier without rank 0.
    overlapping_ready_ct = [
        _state(collective_tuning=req_02, pending=(("dcp.gather", (0, 1)),)),
        _state(pending=(("dcp.gather", (0, 1)),)),
        _state(collective_tuning=req_02),
        _state(),
        _state(),
        _state(),
        _state(),
        _state(),
    ]
    for rank in (0, 2):
        assert authorization(
            overlapping_ready_ct, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
        ) == {"collective_tuning": (req_02, req_02)}
    assert authorization(
        overlapping_ready_ct, replica=0, rank=1, tensor_parallel=4, ranks=ranks, share_across_ranks=True
    ) == {"collective_key": None}
    assert _any_replica_can_advance(
        overlapping_ready_ct, replicas=2, tensor_parallel=4, ranks=ranks, share_across_ranks=True
    ) is True

    # An unrelated collective_tuning on rank 1 (1, 2) cannot shadow pending (0, 1) when rank 0
    # finished prematurely, and rank 2 must not enter (1, 2) while rank 1 raises.
    shadowed_done = [
        _state(done=True),
        _state(collective_tuning=req_12, pending=(("dcp.gather", (0, 1)),)),
        _state(collective_tuning=req_12),
        _state(),
        _state(),
        _state(),
        _state(),
        _state(),
    ]
    for rank in (0, 1):
        with pytest.raises(RuntimeError, match="finished before its replica's collective"):
            authorization(
                shadowed_done, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=True
            )
    assert authorization(
        shadowed_done, replica=0, rank=2, tensor_parallel=4, ranks=ranks, share_across_ranks=True
    ) == {"collective_key": None}


@pytest.mark.parametrize("cross_op", ["tuning", "cache"])
@pytest.mark.parametrize("sub_op", ["pending", "collective_tuning"])
def test_authorization_corresponding_rank_mode_prevents_asymmetric_subgroup_release(cross_op, sub_op):
    ranks = (0, 1, 2, 3)
    req_dcp01 = SimpleNamespace(key="dcp.combine", step="catalog", ranks=(0, 1))
    req_dcp23 = SimpleNamespace(key="dcp.combine", step="catalog", ranks=(2, 3))

    r0_cross = (
        {"tuning": (_contribution("gqa", 0, 320.0, "cfg0"),)}
        if cross_op == "tuning"
        else {"cache": "cache-r0-0"}
    )
    r1_cross = (
        {"tuning": (_contribution("gqa", 4, 305.0, "cfg4"),)}
        if cross_op == "tuning"
        else {"cache": "cache-r1-0"}
    )
    sub01 = (
        {"pending": (("dcp.gather", (0, 1)),)}
        if sub_op == "pending"
        else {"collective_tuning": req_dcp01}
    )
    sub23 = (
        {"pending": (("dcp.gather", (2, 3)),)}
        if sub_op == "pending"
        else {"collective_tuning": req_dcp23}
    )

    # Replica 0 rank 0 is ready for cross-replica tuning/cache with replica 1 rank 0 while
    # also declaring subgroup (0, 1) work with replica 0 rank 1. Rank 1 must wait while rank 0
    # takes the cross-replica exchange, whereas disjoint subgroup (2, 3) still advances.
    states = [
        _state(**r0_cross, **sub01),
        _state(**sub01),
        _state(**sub23),
        _state(**sub23),
        _state(**r1_cross),
        _state(),
        _state(),
        _state(),
    ]
    allowed_r0_0 = authorization(
        states, replica=0, rank=0, tensor_parallel=4, ranks=ranks, share_across_ranks=False
    )
    allowed_r1_0 = authorization(
        states, replica=1, rank=0, tensor_parallel=4, ranks=ranks, share_across_ranks=False
    )
    if cross_op == "tuning":
        assert allowed_r0_0["tuning"].candidate_index == 4
        assert allowed_r1_0["tuning"].candidate_index == 4
    else:
        assert allowed_r0_0 == {"cache": ("cache-r0-0", "cache-r1-0")}
        assert allowed_r1_0 == {"cache": ("cache-r0-0", "cache-r1-0")}

    assert authorization(
        states, replica=0, rank=1, tensor_parallel=4, ranks=ranks, share_across_ranks=False
    ) == {"collective_key": None}
    expected_23 = (
        {"collective_key": "dcp.gather"}
        if sub_op == "pending"
        else {"collective_tuning": (req_dcp23, req_dcp23)}
    )
    for rank in (2, 3):
        assert authorization(
            states, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=False
        ) == expected_23
    assert _any_replica_can_advance(
        states, replicas=2, tensor_parallel=4, ranks=ranks, share_across_ranks=False
    ) is True

    # On the next poll after rank 0 consumes its cross-replica exchange, both members of
    # subgroup (0, 1) authorize together.
    next_states = [
        _state(**sub01),
        _state(**sub01),
        _state(),
        _state(),
        _state(),
        _state(),
        _state(),
        _state(),
    ]
    expected_01 = (
        {"collective_key": "dcp.gather"}
        if sub_op == "pending"
        else {"collective_tuning": (req_dcp01, req_dcp01)}
    )
    for rank in (0, 1):
        assert authorization(
            next_states, replica=0, rank=rank, tensor_parallel=4, ranks=ranks, share_across_ranks=False
        ) == expected_01


def _gloo_2x_tp4_dcp2_corresponding_simultaneous_worker(replica, rank, store_path, queue):
    role = TuningReplica(store_path, replica, replicas=2, tensor_parallel=4)
    coord = ReplicaPreparation(role, rank, ranks=(0, 1, 2, 3), share_across_ranks=False)
    global_idx = replica * 4 + rank
    subgroup = (0, 1) if rank < 2 else (2, 3)
    received = {"order": []}

    class _SimultaneousJob:
        def __init__(self):
            self.need_tuning = rank == 0
            self.need_cache = rank == 0
            self.need_dcp_barrier = replica == 0
            self.need_dcp_ct = replica == 0

        def advance(self, **allowed):
            if "tuning" in allowed:
                assert self.need_tuning
                received["tuning"] = allowed["tuning"].assignment
                received["order"].append("tuning")
                self.need_tuning = False
            if "cache" in allowed:
                assert self.need_cache
                received["cache"] = allowed["cache"]
                received["order"].append("cache")
                self.need_cache = False
            if allowed.get("collective_key") == "dcp.gather":
                assert self.need_dcp_barrier
                received["order"].append("dcp.gather")
                self.need_dcp_barrier = False
            if "collective_tuning" in allowed:
                assert self.need_dcp_ct
                ct = allowed["collective_tuning"]
                assert len(ct) == 2
                assert tuple(item.rank for item in ct) == subgroup
                received["order"].append("dcp.combine")
                self.need_dcp_ct = False

            if not (self.need_tuning or self.need_cache or self.need_dcp_barrier or self.need_dcp_ct):
                return SimpleNamespace(
                    done=True,
                    ready_collectives=(),
                    ready_cache=None,
                    ready_tuning=(),
                    ready_collective_tuning=None,
                )

            ready_tuning = (
                (_contribution("r0.race", replica, 320.0 - replica * 20.0, f"cfg-{replica}"),)
                if self.need_tuning
                else ()
            )
            ready_cache = f"cache-{replica}" if (not self.need_tuning and self.need_cache) else None
            ready_collectives = (
                (SimpleNamespace(key="dcp.gather", ranks=subgroup),)
                if self.need_dcp_barrier
                else ()
            )
            ready_ct = (
                SimpleNamespace(key="dcp.combine", ranks=subgroup, step="queued/0", rank=rank)
                if (not self.need_dcp_barrier and self.need_dcp_ct)
                else None
            )
            return SimpleNamespace(
                done=False,
                ready_collectives=ready_collectives,
                ready_cache=ready_cache,
                ready_tuning=ready_tuning,
                ready_collective_tuning=ready_ct,
            )

        def result(self):
            return received

        def close(self):
            pass

    class _FakeSession:
        def begin(self, requests, *, autotune):
            return _SimultaneousJob()

    try:
        out = coord.prepare(_FakeSession(), (), progress=None, autotune=True)
        queue.put((global_idx, ("ok", out)))
    except BaseException as exc:
        queue.put((global_idx, ("err", repr(exc))))
        raise


def test_replica_preparation_2x_tp4_dcp2_corresponding_rank_simultaneous_over_gloo(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "replica_2x_tp4_dcp2_corresponding_store"
    procs = [
        ctx.Process(
            target=_gloo_2x_tp4_dcp2_corresponding_simultaneous_worker,
            args=(replica, rank, str(store), queue),
        )
        for replica in range(2)
        for rank in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0] * 8
    results = dict(queue.get(timeout=5) for _ in range(8))
    for replica in range(2):
        for rank in range(4):
            idx = replica * 4 + rank
            status, payload = results[idx]
            assert status == "ok", payload
            if rank == 0:
                assert payload["tuning"] == "cfg-1"
                assert payload["cache"] == ("cache-0", "cache-1")
            if replica == 0:
                assert "dcp.gather" in payload["order"]
                assert "dcp.combine" in payload["order"]


def test_recorded_session_tune_seeds_cached_subgroup_collective_operation_ranks(monkeypatch):
    req = _request("dcp.combine", 32)
    req = SimpleNamespace(
        name=req.name,
        plan=req.plan,
        dependencies=req.dependencies,
        collective=SimpleNamespace(ranks=(0, 1)),
    )
    catalog = _local_tuning_catalog((req,))
    events, shard_calls, holder = [], [], []
    session = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=0,
        rank=0,
        gathered_reports=[(DEVICE_A.identity, catalog)] * 4,
        reconcile_return=({}, False),
        events=events,
        shard_calls=shard_calls,
        replica_holder=holder,
    )
    session._coordinator.operation_ranks = {}

    # Cached subgroup collective emits no runtime operation_ranks in ReplicaPreparation.
    def capture_agree(selections):
        events.append(("agree_ops", dict(session._coordinator.operation_ranks)))

    session._coordinator.agree_selections = capture_agree
    session.tune()

    assert ("agree_ops", {"dcp.combine": (0, 1)}) in events


def _gloo_agree_subgroup_scopes_worker(rank, store_path, queue):
    from datetime import timedelta
    import torch.distributed as dist
    from ignition.preparation.collectives import CollectivePreparation

    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    try:
        coordinator = CollectivePreparation(dist.group.WORLD, timeout=timedelta(seconds=30))
        subgroup = (0, 1) if rank < 2 else (2, 3)

        # Case 1: Both subgroups seed declared operation_ranks (even when (0, 1) hit cache and
        # never polled), so distinct per-subgroup configs pass agree_selections on all 4 ranks.
        coordinator.operation_ranks["dcp.combine"] = subgroup
        selections_ok = [{
            "name": "dcp.combine",
            "component": "comm",
            "config": {"alg": "ring"} if rank < 2 else {"alg": "oneshot"},
        }]
        coordinator.agree_selections(selections_ok)

        # Case 2: Subgroup (0, 1) has an internal mismatch while subgroup (2, 3) agrees.
        # Every rank (including 2 and 3) must raise RuntimeError cooperatively rather than hanging.
        selections_bad = [{
            "name": "dcp.combine",
            "component": "comm",
            "config": {"alg": f"r{rank}"} if rank < 2 else {"alg": "oneshot"},
        }]
        try:
            coordinator.agree_selections(selections_bad)
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("agree_selections must fail cooperatively on every rank")

        # Case 3: Asymmetric missing operation_ranks on (0, 1) while (2, 3) has subgroup scope
        # and configs differ across subgroups -> fails cooperatively on all 4 ranks (no wedge).
        coordinator.operation_ranks.clear()
        if rank >= 2:
            coordinator.operation_ranks["dcp.combine"] = (2, 3)
        try:
            coordinator.agree_selections(selections_ok)
        except RuntimeError as exc:
            assert "kernel selections differ" in str(exc)
        else:
            raise AssertionError("asymmetric operation_ranks mismatch must fail cooperatively on all ranks")

        queue.put((rank, "ok"))
    except BaseException as exc:
        queue.put((rank, repr(exc)))
        raise
    finally:
        dist.destroy_process_group()


def test_agree_selections_subgroup_scopes_and_cooperative_failure_over_gloo(tmp_path):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = tmp_path / "agree_subgroup_scopes_store"
    procs = [
        ctx.Process(target=_gloo_agree_subgroup_scopes_worker, args=(rank, str(store), queue))
        for rank in range(4)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0] * 4
    results = dict(queue.get(timeout=5) for _ in range(4))
    assert results == {0: "ok", 1: "ok", 2: "ok", 3: "ok"}


def test_recorded_session_tune_with_mixed_branding_same_silicon_replicas_shares_across_ranks(monkeypatch):
    from ignition.preparation.tuning import _tuning_hardware_key

    req = _request("prefill4096.layer0.attention", 32)
    catalog = _local_tuning_catalog((req,))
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
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda ordinal: SimpleNamespace(name=workstation.identity.product_name if ordinal == 0 else maxq.identity.product_name, is_integrated=False, major=12, minor=0),
    )
    from ignition.preparation import tuning as tuning_mod

    monkeypatch.setattr(tuning_mod, "_nvml_enforced_power_limit_mw", lambda uuid: 250_000)
    wk_key = _tuning_hardware_key(workstation)
    mq_key = _tuning_hardware_key(maxq)
    assert wk_key == mq_key

    events, shard_calls, holder = [], [], []
    session = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=0,
        rank=0,
        gathered_reports=[(wk_key, catalog), (mq_key, catalog), (mq_key, catalog), (mq_key, catalog)],
        reconcile_return=({}, False),
        events=events,
        shard_calls=shard_calls,
        replica_holder=holder,
    )
    session.device = workstation
    session.tune()
    assert holder[0].share_across_ranks is True
    assert shard_calls == [(0, (0, 1, 2, 3))]

    # Differing SM count on a corresponding replica GPU must still raise.
    diff_key = _tuning_hardware_key(DEVICE_B)
    session_bad = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=0,
        rank=0,
        gathered_reports=[(wk_key, catalog), (mq_key, catalog), (diff_key, catalog), (mq_key, catalog)],
        reconcile_return=({}, False),
        events=[],
        shard_calls=[],
        replica_holder=[],
    )
    session_bad.device = workstation
    with pytest.raises(ValueError, match="identical hardware geometry"):
        session_bad.tune()

    # Differing enforced power limit on identical silicon raises when autotune=True,
    # but is allowed when autotune=False (no timed races).
    wk_600 = _tuning_hardware_key(workstation, power_limit_mw=600_000)
    mq_300 = _tuning_hardware_key(maxq, power_limit_mw=300_000)
    session_tdp = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=0,
        rank=0,
        gathered_reports=[(wk_600, catalog), (mq_300, catalog), (mq_300, catalog), (mq_300, catalog)],
        reconcile_return=({}, False),
        events=[],
        shard_calls=[],
        replica_holder=[],
    )
    session_tdp.device = workstation
    with pytest.raises(ValueError, match="identical enforced power limits"):
        session_tdp.tune()

    session_tdp_off = _make_replica_session(
        monkeypatch,
        req=req,
        replica_index=0,
        rank=0,
        gathered_reports=[(wk_600, catalog), (mq_300, catalog), (mq_300, catalog), (mq_300, catalog)],
        reconcile_return=({}, False),
        events=[],
        shard_calls=[],
        replica_holder=[],
    )
    session_tdp_off.device = workstation
    session_tdp_off.autotune = False
    session_tdp_off.tune()


def _gloo_replica_mismatch_worker(replica, rank, store_path, failure_mode, queue):
    from contextlib import nullcontext
    from ignition.preparation import tuning as tuning_mod

    orig_props = torch.cuda.get_device_properties
    orig_dev = torch.cuda.device
    orig_empty = torch.cuda.empty_cache
    orig_host_empty = torch.accelerator.memory.empty_host_cache
    orig_release = tuning_mod.release_unused
    orig_limits = tuning_mod.tuning_limits
    orig_workers = tuning_mod.cpu_workers
    orig_power = tuning_mod._nvml_enforced_power_limit_mw
    try:
        torch.cuda.get_device_properties = lambda ordinal: SimpleNamespace(
            name="RTX PRO 6000", is_integrated=False, major=12, minor=0
        )
        torch.cuda.device = lambda ordinal: nullcontext()
        torch.cuda.empty_cache = lambda: None
        torch.accelerator.memory.empty_host_cache = lambda: None
        tuning_mod.release_unused = lambda: None
        tuning_mod.tuning_limits = lambda *a, **kw: (1, 1 << 20)
        tuning_mod.cpu_workers = lambda *a, **kw: 1
        tuning_mod._nvml_enforced_power_limit_mw = lambda uuid: 250_000

        req = _request("prefill4096.layer0.attention", 32)
        if failure_mode == "none_key" and replica == 1 and rank == 0:
            device = DetectedDevice(0, None)
        elif failure_mode == "mismatch_pos0" and replica == 1 and rank == 0:
            device = DEVICE_B
        else:
            device = DEVICE_A

        class _MinimalCoord:
            ranks = (0, 1)
            local_ranks = 2
            spans_hosts = False

        import torch.distributed as dist

        orig_get_rank = dist.get_rank
        dist.get_rank = lambda: rank
        try:
            session = object.__new__(RecordedPreparationSession)
            session._require_collecting = lambda: None
            session._recorded_requests = {req.name: req}
            session.is_cancelled = lambda: False
            session.tuning_replica = TuningReplica(store_path, replica, replicas=2, tensor_parallel=2)
            session._replica_coordinator = None
            session._sharded = False
            session.autotune = True
            session._coordinator = _MinimalCoord()
            session.device = device
            session._scratch_limit = None
            session.configure_tuning_shard = lambda r, rs: None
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
            session.close = lambda: None

            try:
                session.tune()
                queue.put((replica * 2 + rank, ("unexpected_ok", "")))
            except ValueError as err:
                queue.put((replica * 2 + rank, ("value_error", str(err))))
        finally:
            dist.get_rank = orig_get_rank
    except BaseException as exc:
        queue.put((replica * 2 + rank, ("err", repr(exc))))
        raise
    finally:
        torch.cuda.get_device_properties = orig_props
        torch.cuda.device = orig_dev
        torch.cuda.empty_cache = orig_empty
        torch.accelerator.memory.empty_host_cache = orig_host_empty
        tuning_mod.release_unused = orig_release
        tuning_mod.tuning_limits = orig_limits
        tuning_mod.cpu_workers = orig_workers
        tuning_mod._nvml_enforced_power_limit_mw = orig_power


@pytest.mark.parametrize("failure_mode,expected_match", [
    ("mismatch_pos0", "identical hardware geometry"),
    ("none_key", "detected GPU hardware geometry"),
])
def test_replica_hardware_mismatch_fails_cooperatively_on_all_processes(tmp_path, failure_mode, expected_match):
    ctx = torch.multiprocessing.get_context("spawn")
    queue = ctx.Queue()
    store = str(tmp_path / f"replica_fail_{failure_mode}")
    procs = [
        ctx.Process(target=_gloo_replica_mismatch_worker, args=(replica, rank, store, failure_mode, queue))
        for replica in range(2)
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
    assert [p.exitcode for p in procs] == [0, 0, 0, 0]
    results = dict(queue.get(timeout=5) for _ in range(4))
    for idx in range(4):
        kind, msg = results[idx]
        assert kind == "value_error", (idx, kind, msg)
        assert expected_match in msg
