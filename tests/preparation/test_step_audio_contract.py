# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Per-step inbound PCM audio capacity, bindings, and direct packing in Ignition contracts."""

from types import SimpleNamespace
from google.protobuf import json_format
import numpy as np
import pytest

from ignition.direct import packing as direct_packing
from ignition.preparation import contract as c
from ignition.preparation import encode as encode_prep
from ignition.preparation import runtime_core_pb2 as pb


def test_step_audio_capacity_wire_tags_and_round_trip():
    assert pb.STEP_AUDIO_PCM == 55
    assert pb.STEP_AUDIO_LENGTH == 56
    assert pb.ModelContract.DESCRIPTOR.fields_by_name["step_audio_input"].number == 11

    cap = c.step_audio_capacity(sample_rate=24_000, channels=2, samples_per_step=1_920)
    assert cap == {"sample_rate": 24_000, "channels": 2, "samples_per_step": 1_920}
    assert not c.is_disabled_step_audio_input(cap)

    disabled = c.step_audio_capacity(sample_rate=0, channels=0, samples_per_step=0)
    assert disabled == {"sample_rate": 0, "channels": 0, "samples_per_step": 0}
    assert c.is_disabled_step_audio_input(disabled)
    assert c.is_disabled_step_audio_input(None)

    decode_inputs = c.text_inputs("decode", step_audio=True)
    assert decode_inputs["step_audio_pcm"] == c.binding("step_audio_pcm", pb.STEP_AUDIO_PCM)
    assert decode_inputs["step_audio_lengths"] == c.binding(
        "step_audio_lengths", pb.STEP_AUDIO_LENGTH
    )

    resume_inputs = c.text_inputs("resume", step_audio=True)
    assert resume_inputs["step_audio_pcm"] == c.binding("step_audio_pcm", pb.STEP_AUDIO_PCM)
    assert resume_inputs["step_audio_lengths"] == c.binding(
        "step_audio_lengths", pb.STEP_AUDIO_LENGTH
    )

    assert "step_audio_pcm" not in c.text_inputs("decode")
    assert "step_audio_lengths" not in c.text_inputs("resume")

    fe = c.frontend(
        tools=None,
        assistant_marker="",
        message_end_markers=(),
        prefix_boundary=None,
        speech=c.speech_frontend(languages=["en"], default_language="en"),
    )
    decode_graph = dict(
        graph="decode-1",
        kind=pb.DECODE,
        inputs=list(decode_inputs.values()),
        outputs=[
            c.output_binding("completion_records", pb.TEXT_TOKENS),
            c.output_binding("audio_out", pb.AUDIO_PCM_F32, rate_hz=24_000, default_variant=True),
        ],
        state=[],
        state_rows_per_request=1,
        tuned_bindings=[],
        embedding_tables=[],
    )
    mc = c.model_contract(
        vocabulary=32_000,
        page_tokens=64,
        step_audio_input=cap,
        graphs=[decode_graph],
        frontend=fe,
    )
    parsed = json_format.ParseDict(mc, pb.ModelContract())
    restored = pb.ModelContract.FromString(parsed.SerializeToString())
    assert restored.step_audio_input.sample_rate == 24_000
    assert restored.step_audio_input.channels == 2
    assert restored.step_audio_input.samples_per_step == 1_920


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(sample_rate=0, channels=1, samples_per_step=16),
        dict(sample_rate=24_000, channels=0, samples_per_step=16),
        dict(sample_rate=24_000, channels=1, samples_per_step=0),
        dict(sample_rate=24_000, channels=9, samples_per_step=16),
        dict(sample_rate=24_000, channels=1, samples_per_step=15),
        dict(sample_rate=24_000, channels=1, samples_per_step=1 << 31),
        dict(sample_rate=True, channels=1, samples_per_step=16),
        dict(sample_rate=24_000, channels=1, samples_per_step=16.0),
    ],
)
def test_step_audio_capacity_rejects_invalid_geometry(kwargs):
    with pytest.raises(ValueError, match="step_audio_capacity"):
        c.step_audio_capacity(**kwargs)


@pytest.mark.parametrize("kind", ["init", "restore", "snapshot", "prefill", "speculative", "mixed"])
def test_text_inputs_rejects_step_audio_on_non_decode_graphs(kind):
    with pytest.raises(ValueError, match="step_audio"):
        c.text_inputs(kind, step_audio=True)
    with pytest.raises(TypeError, match="step_audio"):
        c.text_inputs("decode", step_audio="yes")


def test_encode_and_diffusion_contracts_reject_enabled_step_audio_input():
    encode_graph = dict(
        graph="encode_b1",
        kind=pb.ENCODE,
        inputs=list(c.encode_inputs().values()),
        outputs=[c.output_binding("emb", pb.EMBEDDING_F32, default_variant=True)],
        state=[],
        state_rows_per_request=0,
        tuned_bindings=[],
    )
    fe_enc = c.encode_frontend()
    step_cap = c.step_audio_capacity(sample_rate=24_000, channels=1, samples_per_step=320)

    # Disabled step_audio_input remains accepted on encode contracts.
    disabled_enc = c.model_contract(
        vocabulary=0,
        input_vocabulary=1_000,
        page_tokens=0,
        step_audio_input=c.step_audio_capacity(sample_rate=0, channels=0, samples_per_step=0),
        graphs=[encode_graph],
        frontend=fe_enc,
    )
    assert disabled_enc["step_audio_input"]["samples_per_step"] == 0

    with pytest.raises(ValueError, match="step_audio_input"):
        c.model_contract(
            vocabulary=0,
            input_vocabulary=1_000,
            page_tokens=0,
            step_audio_input=step_cap,
            graphs=[encode_graph],
            frontend=fe_enc,
        )

    tampered = dict(disabled_enc, step_audio_input=step_cap)
    with pytest.raises(ValueError, match="step_audio_input"):
        encode_prep.encode_server_config(
            model_id="org/enc",
            identity="0" * 64,
            model_contract=tampered,
            max_sequence_tokens=512,
            frontend={"prompt_encoder": "PROMPT_RAW_TEXT", "tokenizer": {}},
            assets={"tokenizer": {"text": "{}"}},
        )

    diff_graph = dict(
        graph="denoise_b1",
        kind=pb.DIFFUSION_DENOISE,
        inputs=list(c.diffusion_inputs("diffusion_denoise").values()),
        outputs=[],
        state=[],
        state_rows_per_request=1,
        tuned_bindings=[],
    )
    with pytest.raises(ValueError, match="step_audio_input"):
        c.model_contract(
            vocabulary=0,
            input_vocabulary=1_000,
            page_tokens=0,
            step_audio_input=step_cap,
            iteration_bounds=c.iteration_bounds(default_steps=4, min_steps=1, max_steps=8),
            graphs=[diff_graph],
            frontend=c.diffusion_frontend(),
        )


def test_direct_packing_handles_step_audio_pcm_and_length():
    bindings = {
        "decode": [
            c.binding("step_audio_pcm", pb.STEP_AUDIO_PCM),
            c.binding("step_audio_lengths", pb.STEP_AUDIO_LENGTH),
        ]
    }
    buffer_specs = {
        "step_audio_pcm": (np.float32, (2, 1, 16)),
        "step_audio_lengths": (np.int32, (2,)),
    }
    layout = SimpleNamespace(
        bindings=bindings,
        buffer_specs=buffer_specs,
        capacity=2,
        execution_rows=1,
        page_views={},
        eos=[],
        state_row=lambda slot: slot,
        snapshot_row=lambda snap: snap,
    )
    req = SimpleNamespace(slot=0, generation=1, prompt=[1, 2], pending_token=2, pages=[0], consumed=2)
    lane_with_audio = SimpleNamespace(
        request=req,
        start=2,
        tokens=1,
        step_audio_pcm=[0.25, -0.5, 0.75],
        step_audio_length=3,
    )
    step = SimpleNamespace(graph="decode", kind="decode", lanes=[lane_with_audio])
    uploads = dict((name, (off, data)) for name, off, data in direct_packing.pack(layout, step))
    pcm_off, pcm_bytes = uploads["step_audio_pcm"]
    len_off, len_bytes = uploads["step_audio_lengths"]
    assert pcm_off == 0
    assert len_off == 0
    pcm = np.frombuffer(pcm_bytes, dtype=np.float32)
    lengths = np.frombuffer(len_bytes, dtype=np.int32)
    assert pcm.shape == (32,)
    assert np.allclose(pcm[:3], [0.25, -0.5, 0.75])
    assert np.all(pcm[3:] == 0.0)
    assert lengths.tolist() == [3, 0]
