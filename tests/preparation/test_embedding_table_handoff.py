# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Every peer must acknowledge resident table setup before native graph handoff."""

from types import SimpleNamespace
import os

import pytest

from ignition.preparation.rank_group import PreparedRankGroup, _receive_embedding_tables


def test_rank_setup_waits_for_all_table_mappings_before_starting_execution(monkeypatch):
    import multiprocessing.reduction

    actions = []
    catalog = {
        "vocabulary": 32,
        "tables": [{"planes": [{}, {}]}, {"planes": [{}]}],
    }
    resident = SimpleNamespace(descriptors=[31, 32, 33], nbytes=3072)

    class Control:
        def __init__(self, rank):
            self.rank = rank

        def send(self, message):
            actions.append((self.rank, message))

        def recv(self):
            actions.append((self.rank, "mapped"))
            return "embedding_tables_ready"

        def close(self):
            pass

    class Model:
        memory_report = {}
        embedding_catalog = catalog

        def prepare_embedding_tables(self):
            actions.append((0, "loaded"))
            return resident

        def start_server(self, **kwargs):
            actions.append((0, "executing"))
            return self

    def send_handle(control, descriptor, pid):
        actions.append((control.rank, (descriptor, pid)))

    def unexpected_abort(message):
        raise AssertionError(message)

    monkeypatch.setattr(multiprocessing.reduction, "send_handle", send_handle)
    controls = [Control(1), Control(2)]
    group = PreparedRankGroup(Model(), [SimpleNamespace(pid=101), SimpleNamespace(pid=102)],
        [], controls, SimpleNamespace(abort=unexpected_abort), None, [{}, {}])
    assert group.start_server() is group.model
    mapped = [actions.index((rank, "mapped")) for rank in (1, 2)]
    for rank in (1, 2):
        assert actions.index((rank, "serve")) > max(mapped)
        assert (rank, ("embedding_tables", catalog, 3)) in actions
        assert [item for r, item in actions if r == rank and isinstance(item, tuple) and len(item) == 2] == [
            (31, 100 + rank),
            (32, 100 + rank),
            (33, 100 + rank),
        ]
    assert actions.index((0, "executing")) > max(mapped)
    assert actions[0] == (0, "loaded")

    received = []
    closed = []
    queued = iter([41, 42, 43])
    peer_sent = []
    peer_control = SimpleNamespace(send=peer_sent.append)
    peer_model = SimpleNamespace(
        embedding_catalog=catalog,
        prepare_embedding_tables=lambda descriptors=None: received.append(list(descriptors)),
    )
    monkeypatch.setattr(multiprocessing.reduction, "recv_handle", lambda _ctrl: next(queued))
    monkeypatch.setattr(os, "close", closed.append)
    _receive_embedding_tables(peer_control, peer_model, catalog, 3)
    assert received == [[41, 42, 43]]
    assert closed == [41, 42, 43]
    assert peer_sent == ["embedding_tables_ready"]
    with pytest.raises(ValueError, match="descriptor count differs"):
        _receive_embedding_tables(peer_control, peer_model, catalog, 4)


def test_fp8_e4m3_global_proto_and_ngram_delivery_contract():
    import torch
    from types import SimpleNamespace
    from ignition.preparation import runtime_core_pb2
    from ignition.components import ngram_delivery

    assert runtime_core_pb2.EngramTable.FP8_E4M3_GLOBAL == 4
    schema = torch.ops.flare.staged_ple_fp8.default._schema
    mutated = {arg.name for arg in schema.arguments if arg.alias_info is not None and arg.alias_info.is_write}
    assert mutated == {"out", "timings", "barrier_output"}
    assert "frame" not in mutated

    dummy_table = SimpleNamespace(
        geometry=None,
        scale=None,
        mailbox=SimpleNamespace(device_view=None),
        sequence=None,
        layout=SimpleNamespace(caps=SimpleNamespace(head_count=16)),
        hashes=None,
        weights=None,
        scales=None,
        ready=SimpleNamespace(cuda_event=0),
        timings=None,
    )
    with pytest.raises(ValueError, match="unsupported PLE lookup quantization mode"):
        ngram_delivery.PreparedPLELookup(
            dummy_table,
            None,
            torch.empty((1, 16), dtype=torch.bfloat16),
            SimpleNamespace(quant_mode="bf16"),
            session=None,
            name="test",
        )
