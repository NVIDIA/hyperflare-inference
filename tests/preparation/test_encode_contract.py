# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for stateless GraphOperation::ENCODE preparation metadata and protobuf round-trips."""

import pytest
from google.protobuf import json_format

from ignition.preparation import contract, execution, runtime_core_pb2 as pb
from ignition.preparation.encode import DEFAULT_ENCODE_MAX_BODY_BYTES, encode_server_config


def test_encode_graph_signature_and_geometry_validation():
    sig = execution.GraphSignature(
        kind="encode",
        batch_capacity=16,
        token_capacity=512,
        packed_token_capacity=2048,
        inputs=("token_ids", "positions", "query_lengths", "live_rows", "shared_prefix_length"),
        output_bindings=(execution.OutputReadback("embedding_out", rank_zero_only=True),),
    )
    assert sig.kind == "encode"
    assert sig.packed_token_capacity == 2048

    # Omitted packed_token_capacity resolves to B * T (valid when B * T <= i32::MAX).
    rect = execution.GraphSignature(
        kind="encode",
        batch_capacity=1,
        token_capacity=64,
        inputs=("token_ids",),
        output_bindings=(execution.OutputReadback("embedding_out"),),
    )
    assert rect.packed_token_capacity == 0

    # Missing output_bindings is rejected.
    with pytest.raises(ValueError, match="output_binding"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=1,
            token_capacity=64,
            inputs=("token_ids",),
        )

    # Speculation enabled is rejected.
    with pytest.raises(ValueError, match="speculation"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=1,
            token_capacity=64,
            speculation_enabled=True,
            output_bindings=(execution.OutputReadback("embedding_out"),),
        )

    # Packed capacity below token_capacity or above B * T is rejected.
    with pytest.raises(ValueError, match="packed_token_capacity"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=4,
            token_capacity=512,
            packed_token_capacity=256,
            output_bindings=(execution.OutputReadback("embedding_out"),),
        )
    with pytest.raises(ValueError, match="packed_token_capacity"):
        execution.GraphSignature(
            kind="encode",
            batch_capacity=2,
            token_capacity=64,
            packed_token_capacity=256,
            output_bindings=(execution.OutputReadback("embedding_out"),),
        )


def test_encode_contract_helpers_and_protobuf_round_trip():
    sigs = {
        "encode_b1_t64_p64": execution.GraphSignature(
            kind="encode",
            batch_capacity=1,
            token_capacity=64,
            packed_token_capacity=64,
            inputs=(
                "row_slot_ids",
                "row_generations",
                "live_rows",
                "query_lengths",
                "token_ids",
                "positions",
                "shared_prefix_length",
            ),
            output_bindings=(execution.OutputReadback("score_out"),),
        )
    }
    inputs = {"encode": contract.encode_inputs()}
    outputs = {
        "encode_b1_t64_p64": [
            contract.output_binding("score_out", pb.SCORE_F32, default_variant=True),
        ]
    }
    graphs = contract.graph_contracts(sigs, inputs, continuation=None, outputs=outputs)
    assert len(graphs) == 1
    assert graphs[0]["kind"] == pb.ENCODE == 19
    assert graphs[0]["state"] == []
    assert graphs[0]["state_rows_per_request"] == 0
    assert graphs[0]["pending_token"] is None
    assert any(b["source"] == pb.SHARED_PREFIX_LENGTH == 53 for b in graphs[0]["inputs"])

    fe = contract.encode_frontend(
        single_prefix_tokens=[0],
        single_suffix_tokens=[2],
        pair_prefix_tokens=[0],
        pair_query_prefix_tokens=[],
        pair_doc_prefix_tokens=[2, 2],
        pair_suffix_tokens=[2],
        default_instruction="",
        allow_pretokenized=True,
    )
    mc = contract.model_contract(
        vocabulary=0,
        input_vocabulary=250_002,
        page_tokens=0,
        graphs=graphs,
        frontend=fe,
    )
    msg = json_format.ParseDict(mc, pb.ModelContract())
    decoded = pb.ModelContract()
    decoded.ParseFromString(msg.SerializeToString())
    assert decoded.vocabulary == 0
    assert decoded.input_vocabulary == 250_002
    assert decoded.graphs[0].kind == pb.ENCODE
    assert decoded.graphs[0].outputs[0].kind == pb.SCORE_F32
    assert list(decoded.frontend.encode.pair_doc_prefix_tokens) == [2, 2]
    assert decoded.frontend.encode.allow_pretokenized is True


def test_encode_server_config_defaults_and_rejections():
    mc = contract.model_contract(
        vocabulary=0,
        input_vocabulary=250_002,
        page_tokens=0,
        graphs=[
            {
                "graph": "encode_b1_t64_p64",
                "kind": pb.ENCODE,
                "inputs": [],
                "outputs": [contract.output_binding("emb_out", pb.EMBEDDING_F32, default_variant=True)],
                "state": [],
                "state_rows_per_request": 0,
                "embedding_tables": [],
                "tuned_bindings": [],
            }
        ],
        frontend=contract.encode_frontend(single_prefix_tokens=[0], single_suffix_tokens=[2]),
    )
    cfg = encode_server_config(
        model_id="BAAI/bge-m3",
        identity="0" * 64,
        model_contract=mc,
        max_sequence_tokens=8192,
        frontend={"tokenizer": {}, "eos_token_ids": [], "prompt_encoder": pb.PROMPT_RAW_TEXT},
        assets={"tokenizer": {"path": "/tmp/tokenizer.json", "sha256": "0" * 64}},
        max_active=64,
        served_names=("bge-m3",),
    )
    assert cfg["pages"] == 0
    assert cfg["state_rows"] == 0
    assert cfg["snapshots"] == 0
    assert cfg["page_tokens"] == 0
    assert cfg["prefill_chunk_size"] == 0
    assert cfg["max_body_bytes"] == DEFAULT_ENCODE_MAX_BODY_BYTES == (32 << 20)
    assert cfg["max_active"] == 64
    assert cfg["served_names"] == ["bge-m3"]

    # Reject non-zero vocabulary, missing encode outputs, or iteration_bounds.
    bad_vocab = {**mc, "vocabulary": 100}
    with pytest.raises(ValueError, match="vocabulary"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=bad_vocab,
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )
    bad_bounds = {**mc, "iteration_bounds": {"default_steps": 4, "min_steps": 1, "max_steps": 8}}
    with pytest.raises(ValueError, match="iteration_bounds"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=bad_bounds,
            max_sequence_tokens=512,
            frontend={},
            assets={},
        )
    with pytest.raises(ValueError, match="max_body_bytes"):
        encode_server_config(
            model_id="m",
            identity="0" * 64,
            model_contract=mc,
            max_sequence_tokens=512,
            frontend={},
            assets={},
            max_body_bytes=0,
        )
