# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for staged PLE lookup views across NVFP4, FP8, BF16, and EXL3 n-gram encodings."""

from types import SimpleNamespace

import pytest
import torch
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.components import ngram_delivery


class _FakeWait:
    def __init__(self, timings, interval, *, barrier=None):
        self.timings = timings
        self.interval = interval
        self.handle = 0

    def functional(self, *, session):
        return self

    def operands(self, source):
        b = torch.zeros((1, 8), dtype=torch.bfloat16, device=source.device)
        return b, torch.empty_like(b)


@pytest.mark.parametrize(
    ("mode", "row_bytes", "has_scales", "scale_dtype", "expected_weight_dtype", "expect_scale_2"),
    [
        ("nvfp4_group16", 64, True, torch.float32, torch.uint8, True),
        ("fp8_e4m3_per_tensor", 128, False, torch.bfloat16, torch.float8_e4m3fn, False),
        ("exl3_ngram_4bit", 82, False, torch.float16, torch.int16, False),
        ("bf16", 256, False, None, torch.bfloat16, False),
    ],
)
def test_prepared_ple_lookup_views_and_fx_tracing(
    monkeypatch, mode, row_bytes, has_scales, scale_dtype, expected_weight_dtype, expect_scale_2
):
    tokens, heads = 4, 2
    seen_invocations = []
    seen_lookups = []

    class FakePlan:
        handle = 42

        def request(self, **kwargs):
            return SimpleNamespace(**kwargs)

    class FakeState:
        query = SimpleNamespace(quant_mode=mode)

        def run_lookup(self, weight, weight_scale, weight_scale_2, ids, count, out, *, token_count):
            seen_lookups.append((weight.dtype, tuple(weight.shape), weight_scale, weight_scale_2, token_count))

    monkeypatch.setattr(ngram_delivery, "PreparedReadinessWait", _FakeWait)
    monkeypatch.setattr(ngram_delivery, "wait_for_readiness", lambda *args: None)
    monkeypatch.setattr(ngram_delivery, "declare", lambda session, reqs: None)
    monkeypatch.setattr(ngram_delivery, "plan_from_handle", lambda handle: handle)
    monkeypatch.setattr(ngram_delivery, "require_prepared", lambda plan, name, device: FakeState())

    def fake_invocation(**kwargs):
        seen_invocations.append(kwargs)
        return kwargs

    monkeypatch.setattr(ngram_delivery.ple_embedding, "invocation_from_tensors", fake_invocation)
    monkeypatch.setattr(ngram_delivery.ple_embedding, "plan", lambda caps, **kwargs: FakePlan())

    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros((1,), dtype=torch.int32),
    )
    table = SimpleNamespace(
        geometry=SimpleNamespace(
            geometry="geom",
            prime_sizes=(11, 13),
            table_offsets=(0, 11),
            multipliers=(3, 5),
        ),
        scale=(
            None
            if scale_dtype is None
            else (
                torch.zeros((heads, 160), dtype=scale_dtype)
                if mode == "exl3_ngram_4bit"
                else torch.tensor([0.25], dtype=scale_dtype)
            )
        ),
        mailbox=SimpleNamespace(device_view=torch.zeros(tokens * heads + 1, dtype=torch.int64)),
        sequence=torch.zeros(1, dtype=torch.int64),
        layout=SimpleNamespace(caps=SimpleNamespace(head_count=heads)),
        hashes=torch.zeros((tokens, heads), dtype=torch.int64),
        weights=torch.zeros((tokens * heads, row_bytes), dtype=torch.uint8),
        scales=torch.zeros((tokens * heads, row_bytes // 8), dtype=torch.uint8) if has_scales else None,
        ready=SimpleNamespace(cuda_event=99),
        timings=timings,
    )
    metadata = SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        committed_history=torch.zeros((1, 2), dtype=torch.int64),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
    )
    output = torch.empty((tokens, 128), dtype=torch.bfloat16)
    caps = SimpleNamespace(quant_mode=mode)

    lookup = ngram_delivery.PreparedPLELookup(
        table, metadata, output, caps, session=None, name=f"ple.{mode}"
    ).functional(session=None)

    assert len(seen_invocations) == 1
    inv = seen_invocations[0]
    assert inv["weight"].dtype == expected_weight_dtype
    if mode == "nvfp4_group16":
        assert inv["weight_scale"].dtype == torch.float8_e4m3fn
        assert inv["weight_scale_2"] is table.scale
    elif mode in ("fp8_e4m3_per_tensor", "exl3_ngram_4bit"):
        assert inv["weight_scale"] is table.scale
        assert inv["weight_scale_2"] is None
    else:
        assert inv["weight_scale"] is None
        assert inv["weight_scale_2"] is None

    source = torch.zeros((tokens, 128), dtype=torch.bfloat16)
    result = lookup(source, metadata)
    assert result.shape == (tokens, 128)
    assert len(seen_lookups) == 1
    w_dtype, _, w_scale, w_scale_2, tok_count = seen_lookups[0]
    assert w_dtype == expected_weight_dtype
    assert tok_count == tokens
    if expect_scale_2:
        assert w_scale.dtype == torch.float8_e4m3fn
        assert w_scale_2 is table.scale
    elif mode in ("fp8_e4m3_per_tensor", "exl3_ngram_4bit"):
        assert w_scale is table.scale
        assert w_scale_2 is None
    else:
        assert w_scale is None and w_scale_2 is None

    gm = make_fx(lambda s: lookup(s, metadata), tracing_mode="fake", _allow_non_fake_inputs=True)(source)
    ops = [str(node.target) for node in gm.graph.nodes if node.op == "call_function"]
    assert any("staged_ple" in op for op in ops)


@pytest.mark.parametrize(
    ("mode", "has_scales", "has_scale", "match"),
    [
        ("unknown_mode", False, False, "unsupported PLE quant_mode"),
        ("unknown_mode", True, True, "unsupported PLE quant_mode"),
        ("nvfp4_group16", False, True, "requires a scales plane"),
        ("nvfp4_group16", True, False, "requires a global scale tensor"),
        ("fp8_e4m3_per_tensor", True, True, "does not accept a scales plane"),
        ("fp8_e4m3_per_tensor", False, False, "requires a global scale tensor"),
        ("exl3_ngram_4bit", True, True, "does not accept a scales plane"),
        ("exl3_ngram_4bit", False, False, "requires a head_bias tensor"),
        ("bf16", True, False, "does not accept scales or global scale"),
        ("bf16", False, True, "does not accept scales or global scale"),
    ],
)
def test_ple_lookup_planes_rejects_invalid_mode_or_planes(mode, has_scales, has_scale, match):
    weight = torch.zeros((4, 16), dtype=torch.uint8)
    scales = torch.zeros((4, 2), dtype=torch.uint8) if has_scales else None
    scale = torch.tensor([0.25], dtype=torch.float32) if has_scale else None
    with pytest.raises(ValueError, match=match):
        ngram_delivery._ple_lookup_planes(mode, weight, scales, scale)


@pytest.mark.parametrize("head_bias_dtype", [torch.float16, torch.bfloat16])
def test_ple_lookup_planes_exl3_ngram_4bit_returns_int16_weight_and_head_bias(head_bias_dtype):
    weight = torch.zeros((4, 82), dtype=torch.uint8)
    head_bias = torch.zeros((4, 160), dtype=head_bias_dtype)
    lookup_weight, lookup_scale, lookup_scale_2 = ngram_delivery._ple_lookup_planes(
        "exl3_ngram_4bit", weight, None, head_bias
    )
    assert lookup_weight.dtype == torch.int16
    assert lookup_weight.shape == (4, 41)
    assert lookup_weight.data_ptr() == weight.data_ptr()
    assert lookup_scale is head_bias
    assert lookup_scale_2 is None


def test_ple_lookup_planes_exl3_ngram_4bit_accepts_matching_heads():
    weight = torch.zeros((4, 82), dtype=torch.uint8)
    head_bias = torch.zeros((4, 160), dtype=torch.float16)
    lookup_weight, lookup_scale, lookup_scale_2 = ngram_delivery._ple_lookup_planes(
        "exl3_ngram_4bit", weight, None, head_bias, heads=4
    )
    assert lookup_weight.dtype == torch.int16
    assert lookup_weight.shape == (4, 41)
    assert lookup_scale is head_bias
    assert lookup_scale_2 is None


@pytest.mark.parametrize(
    ("head_bias", "match"),
    [
        (torch.zeros((4, 160), dtype=torch.float32), "requires a float16 or bfloat16 head_bias tensor"),
        (torch.zeros((160,), dtype=torch.float16), "requires a 2-D head_bias tensor"),
    ],
)
def test_ple_lookup_planes_exl3_ngram_4bit_rejects_invalid_head_bias(head_bias, match):
    weight = torch.zeros((4, 82), dtype=torch.uint8)
    with pytest.raises(ValueError, match=match):
        ngram_delivery._ple_lookup_planes("exl3_ngram_4bit", weight, None, head_bias)


@pytest.mark.parametrize(
    ("weight", "match"),
    [
        (torch.zeros((82,), dtype=torch.uint8), "requires a 2-D uint8 weight tensor"),
        (torch.zeros((4, 41), dtype=torch.int16), "requires a 2-D uint8 weight tensor"),
        (torch.zeros((4, 2), dtype=torch.uint8), "even row width >= 4 bytes"),
        (torch.zeros((4, 81), dtype=torch.uint8), "even row width >= 4 bytes"),
        (torch.zeros((4, 83), dtype=torch.uint8), "even row width >= 4 bytes"),
    ],
)
def test_ple_lookup_planes_exl3_ngram_4bit_rejects_invalid_weight_layout(weight, match):
    head_bias = torch.zeros((4, 160), dtype=torch.float16)
    with pytest.raises(ValueError, match=match):
        ngram_delivery._ple_lookup_planes("exl3_ngram_4bit", weight, None, head_bias)


@pytest.mark.parametrize(
    ("head_bias", "match"),
    [
        (
            torch.zeros((2, 128), dtype=torch.float16),
            r"requires head_bias shape \(heads, 160\) with heads > 0, got \(2, 128\)",
        ),
        (
            torch.zeros((0, 160), dtype=torch.float16),
            r"requires head_bias shape \(heads, 160\) with heads > 0, got \(0, 160\)",
        ),
    ],
)
def test_ple_lookup_planes_exl3_ngram_4bit_rejects_head_bias_geometry_mismatch(head_bias, match):
    weight = torch.zeros((4, 82), dtype=torch.uint8)
    with pytest.raises(ValueError, match=match):
        ngram_delivery._ple_lookup_planes("exl3_ngram_4bit", weight, None, head_bias)


def test_ple_lookup_planes_exl3_ngram_4bit_rejects_full_head_bias_for_compact_heads():
    weight = torch.zeros((4, 82), dtype=torch.uint8)
    full_head_bias = torch.zeros((16, 160), dtype=torch.float16)
    with pytest.raises(ValueError, match=r"requires head_bias shape \(8, 160\), got \(16, 160\)"):
        ngram_delivery._ple_lookup_planes(
            "exl3_ngram_4bit", weight, None, full_head_bias, heads=8
        )


@pytest.mark.parametrize(
    ("heads", "head_bias"),
    [
        (0, torch.zeros((0, 160), dtype=torch.float16)),
        (0, torch.zeros((4, 160), dtype=torch.float16)),
        (-1, torch.zeros((4, 160), dtype=torch.float16)),
    ],
)
def test_ple_lookup_planes_exl3_ngram_4bit_rejects_non_positive_heads(heads, head_bias):
    weight = torch.zeros((4, 82), dtype=torch.uint8)
    with pytest.raises(ValueError, match=rf"requires heads > 0, got {heads}"):
        ngram_delivery._ple_lookup_planes(
            "exl3_ngram_4bit", weight, None, head_bias, heads=heads
        )


def _prepared_ple_table(head_count, scale, *, tokens=4, row_bytes=82):
    timings = SimpleNamespace(
        timestamps=torch.zeros((2, 3), dtype=torch.int64),
        frame=torch.zeros((1,), dtype=torch.int32),
    )
    return SimpleNamespace(
        geometry=SimpleNamespace(
            geometry="geom",
            prime_sizes=(11, 13),
            table_offsets=(0, 11),
            multipliers=(3, 5),
        ),
        scale=scale,
        mailbox=SimpleNamespace(
            device_view=torch.zeros(tokens * head_count + 1, dtype=torch.int64)
        ),
        sequence=torch.zeros(1, dtype=torch.int64),
        layout=SimpleNamespace(caps=SimpleNamespace(head_count=head_count)),
        hashes=torch.zeros((tokens, head_count), dtype=torch.int64),
        weights=torch.zeros((tokens * head_count, row_bytes), dtype=torch.uint8),
        scales=None,
        ready=SimpleNamespace(cuda_event=99),
        timings=timings,
    )


def _ple_lookup_metadata(tokens=4):
    return SimpleNamespace(
        token_ids=torch.zeros(tokens, dtype=torch.int64),
        query_start_loc=torch.tensor([0, tokens], dtype=torch.int32),
        committed_history=torch.zeros((1, 2), dtype=torch.int64),
        num_seqs=torch.tensor([1], dtype=torch.int32),
        num_tokens=torch.tensor([tokens], dtype=torch.int32),
    )


@pytest.mark.parametrize(
    ("head_count", "scale", "match"),
    [
        (
            8,
            torch.zeros((16, 160), dtype=torch.float16),
            r"requires head_bias shape \(8, 160\), got \(16, 160\)",
        ),
        (
            8,
            torch.zeros((8, 128), dtype=torch.float16),
            r"requires head_bias shape \(8, 160\), got \(8, 128\)",
        ),
        (
            0,
            torch.zeros((0, 160), dtype=torch.float16),
            r"requires heads > 0, got 0",
        ),
    ],
)
def test_prepared_ple_lookup_rejects_head_bias_geometry_mismatch(
    monkeypatch, head_count, scale, match
):
    monkeypatch.setattr(ngram_delivery, "PreparedReadinessWait", _FakeWait)
    table = _prepared_ple_table(head_count, scale)
    metadata = _ple_lookup_metadata()
    output = torch.empty((4, 128), dtype=torch.bfloat16)
    caps = SimpleNamespace(quant_mode="exl3_ngram_4bit")
    with pytest.raises(ValueError, match=match):
        ngram_delivery.PreparedPLELookup(
            table, metadata, output, caps, session=None, name="ple.exl3"
        )


@pytest.mark.parametrize(
    ("ids_heads", "head_bias", "match"),
    [
        (
            8,
            torch.zeros((16, 160), dtype=torch.float16),
            r"requires head_bias shape \(8, 160\), got \(16, 160\)",
        ),
        (
            0,
            torch.zeros((0, 160), dtype=torch.float16),
            r"requires heads > 0, got 0",
        ),
    ],
)
def test_lookup_rejects_head_bias_geometry_mismatch(monkeypatch, ids_heads, head_bias, match):
    monkeypatch.setattr(ngram_delivery, "wait_for_readiness", lambda *args: None)
    monkeypatch.setattr(ngram_delivery, "plan_from_handle", lambda handle: handle)
    monkeypatch.setattr(
        ngram_delivery,
        "require_prepared",
        lambda plan, name, device: SimpleNamespace(
            query=SimpleNamespace(quant_mode="exl3_ngram_4bit")
        ),
    )
    source = torch.zeros((4, 128), dtype=torch.bfloat16)
    weight = torch.zeros((32, 82), dtype=torch.uint8)
    ids = torch.zeros((4, ids_heads), dtype=torch.int64)
    count = torch.tensor([4], dtype=torch.int32)
    out = torch.empty((4, 128), dtype=torch.bfloat16)
    timings = torch.zeros((2, 3), dtype=torch.int64)
    frame = torch.zeros((1,), dtype=torch.int32)
    barrier_input = torch.zeros((1, 8), dtype=torch.bfloat16)
    barrier_output = torch.empty_like(barrier_input)
    with pytest.raises(ValueError, match=match):
        ngram_delivery._lookup(
            source,
            weight,
            None,
            head_bias,
            ids,
            count,
            out,
            timings,
            frame,
            barrier_input,
            barrier_output,
            0,
            42,
            99,
        )


@pytest.mark.parametrize("ids_shape", [(32,), (4, 8, 1)])
def test_lookup_rejects_non_2d_ids_for_exl3_ngram_4bit(monkeypatch, ids_shape):
    monkeypatch.setattr(ngram_delivery, "wait_for_readiness", lambda *args: None)
    monkeypatch.setattr(ngram_delivery, "plan_from_handle", lambda handle: handle)
    monkeypatch.setattr(
        ngram_delivery,
        "require_prepared",
        lambda plan, name, device: SimpleNamespace(
            query=SimpleNamespace(quant_mode="exl3_ngram_4bit")
        ),
    )
    source = torch.zeros((4, 128), dtype=torch.bfloat16)
    weight = torch.zeros((32, 82), dtype=torch.uint8)
    head_bias = torch.zeros((8, 160), dtype=torch.float16)
    ids = torch.zeros(ids_shape, dtype=torch.int64)
    count = torch.tensor([4], dtype=torch.int32)
    out = torch.empty((4, 128), dtype=torch.bfloat16)
    timings = torch.zeros((2, 3), dtype=torch.int64)
    frame = torch.zeros((1,), dtype=torch.int32)
    barrier_input = torch.zeros((1, 8), dtype=torch.bfloat16)
    barrier_output = torch.empty_like(barrier_input)
    with pytest.raises(
        ValueError,
        match=rf"requires a 2-D ids tensor, got shape {ids_shape}".replace("(", r"\(").replace(")", r"\)"),
    ):
        ngram_delivery._lookup(
            source,
            weight,
            None,
            head_bias,
            ids,
            count,
            out,
            timings,
            frame,
            barrier_input,
            barrier_output,
            0,
            42,
            99,
        )
