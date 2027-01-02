# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Two-polarity CUDA device scoping and tracing-safety tests for component Triton launches."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch._subclasses.functional_tensor import FunctionalTensor, FunctionalTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from ignition.components import grammar_delivery, state, vision_delivery
from ignition.preparation.triton import eager_triton_device_scope


class _MockCudaTensor(torch.Tensor):
    """Concrete non-FakeTensor torch.Tensor subclass reporting an arbitrary CUDA ordinal."""

    @staticmethod
    def __new__(cls, shape, *, dtype=torch.int32, device_index: int = 0):
        base = torch.zeros(shape, dtype=dtype, device="cpu")
        obj = torch.Tensor._make_subclass(cls, base)
        obj._mock_device = torch.device("cuda", device_index)
        return obj

    @property
    def device(self):
        return self._mock_device

    @property
    def is_cuda(self):
        return True

    def view(self, *shape):
        reshaped = super().view(*shape)
        if isinstance(reshaped, _MockCudaTensor):
            reshaped._mock_device = self._mock_device
            return reshaped
        out = torch.Tensor._make_subclass(_MockCudaTensor, reshaped)
        out._mock_device = self._mock_device
        return out


def _install_device_switcher(monkeypatch: pytest.MonkeyPatch, initial_device: int) -> list[int]:
    active = [initial_device]

    @contextmanager
    def _fake_device(dev):
        previous = active[0]
        resolved = dev if type(dev) is int else torch.device(dev).index
        active[0] = previous if resolved is None else int(resolved)
        try:
            yield
        finally:
            active[0] = previous

    monkeypatch.setattr(torch.cuda, "device", _fake_device)
    return active


def _recording_kernel(name: str, active: list[int], launches: list[tuple[str, int]], *, fail: bool = False):
    class _StubKernel:
        def __getitem__(self, _grid):
            def _run(*_args, **_kwargs):
                launches.append((name, active[0]))
                if fail:
                    raise RuntimeError(f"{name} boom")

            return _run

    return _StubKernel()


@pytest.mark.parametrize("ambient,target", [(0, 1), (1, 0)])
def test_grammar_delivery_custom_ops_and_allocate_bind_target_device(
    monkeypatch: pytest.MonkeyPatch, ambient: int, target: int
) -> None:
    active = _install_device_switcher(monkeypatch, ambient)
    launches: list[tuple[str, int]] = []

    monkeypatch.setattr(
        grammar_delivery,
        "_copy_grammar_lanes",
        _recording_kernel("copy_lanes", active, launches),
    )
    monkeypatch.setattr(
        grammar_delivery,
        "_release_grammar_mailbox",
        _recording_kernel("release_mailbox", active, launches),
    )
    monkeypatch.setattr(
        grammar_delivery,
        "_record_grammar_commit",
        _recording_kernel("record_commit", active, launches),
    )
    monkeypatch.setattr(
        grammar_delivery,
        "_apply_row_grammar_masks",
        _recording_kernel("apply_masks", active, launches),
    )

    t_i32 = lambda shape: _MockCudaTensor(shape, dtype=torch.int32, device_index=target)
    t_i64 = lambda shape: _MockCudaTensor(shape, dtype=torch.int64, device_index=target)
    t_f32 = lambda shape: _MockCudaTensor(shape, dtype=torch.float32, device_index=target)

    grammar_delivery.publish_grammar_proposals._init_fn(
        t_i32((2,)),
        t_i64((2,)),
        t_i32((2,)),
        t_i32((2,)),
        t_i32((1,)),
        t_i32((1,)),
        t_i64((2, 4)),
        t_i64((4,)),
        t_i32((4,)),
        t_i64((4,)),
        t_i32((4,)),
        t_i64((4, 8)),
        t_i64((64,)),
        t_i64((1,)),
    )
    assert launches == [("copy_lanes", target), ("release_mailbox", target)]
    assert active[0] == ambient

    launches.clear()
    grammar_delivery.record_grammar_commit._init_fn(
        t_i32((2,)),
        t_i64((2,)),
        t_i32((1,)),
        t_i64((4,)),
        t_i32((2,)),
        t_i64((2, 8)),
        t_i64((1,)),
        t_i64((4,)),
        t_i32((4,)),
        t_i64((4, 8)),
    )
    assert launches == [("record_commit", target)]
    assert active[0] == ambient

    launches.clear()
    grammar_delivery.apply_row_grammar_masks._init_fn(
        t_f32((2, 64)),
        t_i32((2,)),
        t_i32((4, 2)),
        t_i32((1,)),
    )
    assert launches == [("apply_masks", target)]
    assert active[0] == ambient

    # Ambient device is restored even when a kernel launch raises.
    monkeypatch.setattr(
        grammar_delivery,
        "_apply_row_grammar_masks",
        _recording_kernel("apply_masks", active, launches, fail=True),
    )
    with pytest.raises(RuntimeError, match="apply_masks boom"):
        grammar_delivery.apply_row_grammar_masks._init_fn(
            t_f32((2, 64)),
            t_i32((2,)),
            t_i32((4, 2)),
            t_i32((1,)),
        )
    assert active[0] == ambient

    # GrammarDeliveryState.allocate binds target device when creating and recording ready event.
    alloc_events: list[tuple[str, int]] = []

    class _FakeEvent:
        def __init__(self, *, external=False):
            alloc_events.append(("event_init", active[0]))
            self.cuda_event = 0xCAFE

        def record(self, stream):
            alloc_events.append(("event_record", active[0]))

    real_zeros = torch.zeros
    real_ones = torch.ones
    real_full = torch.full
    real_arange = torch.arange
    monkeypatch.setattr(torch.cuda, "Event", _FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: SimpleNamespace(device=dev))
    monkeypatch.setattr(grammar_delivery, "persistent_copy", lambda tensor: tensor)
    monkeypatch.setattr(grammar_delivery, "record_numeric_tensor", lambda tensor: None)
    monkeypatch.setattr(torch, "zeros", lambda shape, dtype=None, device=None: real_zeros(shape, dtype=dtype))
    monkeypatch.setattr(torch, "ones", lambda shape, dtype=None, device=None: real_ones(shape, dtype=dtype))
    monkeypatch.setattr(
        torch, "full", lambda shape, fill_value, dtype=None, device=None: real_full(shape, fill_value, dtype=dtype)
    )
    monkeypatch.setattr(torch, "arange", lambda n, dtype=None, device=None: real_arange(n, dtype=dtype))

    host_region = SimpleNamespace(host_view=real_zeros((64,), dtype=torch.int64), device_view=t_i64((64,)))
    state_obj = grammar_delivery.GrammarDeliveryState.allocate(
        torch.device("cuda", target),
        capacity=2,
        max_packed_rows=4,
        vocab_size=64,
        host_allocator=lambda _name, _shape, _dtype: host_region,
    )
    assert state_obj.ready.cuda_event == 0xCAFE
    assert alloc_events == [("event_init", target), ("event_record", target)]
    assert active[0] == ambient


def test_grammar_delivery_custom_ops_reject_mixed_devices_eager_and_fake(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launches: list[tuple[str, int]] = []
    active = _install_device_switcher(monkeypatch, 0)
    monkeypatch.setattr(
        grammar_delivery, "_copy_grammar_lanes", _recording_kernel("copy_lanes", active, launches)
    )
    monkeypatch.setattr(
        grammar_delivery, "_record_grammar_commit", _recording_kernel("record_commit", active, launches)
    )
    monkeypatch.setattr(
        grammar_delivery, "_apply_row_grammar_masks", _recording_kernel("apply_masks", active, launches)
    )

    g0_i32 = lambda shape: _MockCudaTensor(shape, dtype=torch.int32, device_index=0)
    g0_i64 = lambda shape: _MockCudaTensor(shape, dtype=torch.int64, device_index=0)
    g1_i64 = lambda shape: _MockCudaTensor(shape, dtype=torch.int64, device_index=1)
    g0_f32 = lambda shape: _MockCudaTensor(shape, dtype=torch.float32, device_index=0)
    g1_i32 = lambda shape: _MockCudaTensor(shape, dtype=torch.int32, device_index=1)

    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery.publish_grammar_proposals._init_fn(
            g0_i32((2,)), g0_i64((2,)), g0_i32((2,)), g0_i32((2,)),
            g0_i32((1,)), g0_i32((1,)), g0_i64((2, 4)), g0_i64((4,)),
            g0_i32((4,)), g0_i64((4,)), g0_i32((4,)), g0_i64((4, 8)),
            g0_i64((64,)), g1_i64((1,)),
        )
    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery._publish_grammar_proposals_fake(
            g0_i32((2,)), g0_i64((2,)), g0_i32((2,)), g0_i32((2,)),
            g0_i32((1,)), g0_i32((1,)), g0_i64((2, 4)), g0_i64((4,)),
            g0_i32((4,)), g0_i64((4,)), g0_i32((4,)), g0_i64((4, 8)),
            g0_i64((64,)), g1_i64((1,)),
        )
    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery.record_grammar_commit._init_fn(
            g0_i32((2,)), g0_i64((2,)), g0_i32((1,)), g0_i64((4,)),
            g0_i32((2,)), g0_i64((2, 8)), g0_i64((1,)), g0_i64((4,)),
            g0_i32((4,)), g1_i64((4, 8)),
        )
    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery._record_grammar_commit_fake(
            g0_i32((2,)), g0_i64((2,)), g0_i32((1,)), g0_i64((4,)),
            g0_i32((2,)), g0_i64((2, 8)), g0_i64((1,)), g0_i64((4,)),
            g0_i32((4,)), g1_i64((4, 8)),
        )
    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery._wait_grammar_masks._init_fn(
            g0_i32((2,)), g0_i64((64,)), g0_i32((2,)), g0_i32((4, 2)),
            g0_i64((2, 3)), g0_i32((1,)), g0_f32((1, 8)), g1_i32((1, 8)),
            -1, 0, 0xBEEF,
        )
    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery._wait_grammar_masks_fake(
            g0_i32((2,)), g0_i64((64,)), g0_i32((2,)), g0_i32((4, 2)),
            g0_i64((2, 3)), g0_i32((1,)), g0_f32((1, 8)), g1_i32((1, 8)),
            -1, 0, 0xBEEF,
        )
    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery.apply_row_grammar_masks._init_fn(
            g0_f32((2, 64)), g0_i32((2,)), g0_i32((4, 2)), g1_i32((1,)),
        )
    with pytest.raises(ValueError, match="share one device"):
        grammar_delivery._apply_row_grammar_masks_fake(
            g0_f32((2, 64)), g0_i32((2,)), g0_i32((4, 2)), g1_i32((1,)),
        )
    assert launches == []


@pytest.mark.parametrize("ambient,target", [(0, 1), (1, 0)])
def test_state_row_kernels_and_vision_delivery_bind_target_device(
    monkeypatch: pytest.MonkeyPatch, ambient: int, target: int
) -> None:
    active = _install_device_switcher(monkeypatch, ambient)
    launches: list[tuple[str, int]] = []

    def _fake_wrap_triton(kernel):
        label = getattr(kernel, "__name__", getattr(getattr(kernel, "fn", None), "__name__", "triton"))
        return _recording_kernel(label, active, launches)

    monkeypatch.setattr(torch.library, "wrap_triton", _fake_wrap_triton)

    m_f32 = lambda shape, dev=target: _MockCudaTensor(shape, dtype=torch.float32, device_index=dev)
    m_i32 = lambda shape, dev=target: _MockCudaTensor(shape, dtype=torch.int32, device_index=dev)
    m_i64 = lambda shape, dev=target: _MockCudaTensor(shape, dtype=torch.int64, device_index=dev)

    # 1. state.gather_rows
    state.gather_rows(m_f32((4, 16)), m_i32((2,)), m_f32((2, 16)))
    assert launches == [("_gather_rows", target)]
    assert active[0] == ambient

    # 2. state.gather_rows_three
    launches.clear()
    state.gather_rows_three(
        (m_f32((4, 8)), m_f32((4, 16)), m_f32((4, 4))),
        m_i32((2,)),
        (m_f32((2, 8)), m_f32((2, 16)), m_f32((2, 4))),
    )
    assert launches == [("_gather_rows_three", target)]
    assert active[0] == ambient

    # 3. state.save_hidden
    launches.clear()
    state.save_hidden(m_f32((2, 8)), m_f32((4, 8)), m_i32((2,)), m_i32((2,)))
    assert launches == [("_save_hidden", target)]
    assert active[0] == ambient

    # 4. state.scatter_rows
    launches.clear()
    state.scatter_rows(
        m_f32((2, 16)), m_i32((2,)), m_f32((4, 16)), m_i32((2,)),
        memory_capacity=m_i64((2,)),
    )
    assert launches == [("_scatter_rows", target)]
    assert active[0] == ambient

    # Mixed device rejected before launching state kernels.
    launches.clear()
    other = ambient
    with pytest.raises(ValueError, match="share one device"):
        state.gather_rows(m_f32((4, 16)), m_i32((2,), dev=other), m_f32((2, 16)))
    with pytest.raises(ValueError, match="share one device"):
        state.save_hidden(m_f32((2, 8), dev=other), m_f32((4, 8)), m_i32((2,)), m_i32((2,)))
    assert launches == []

    # 5. vision_delivery.PreparedFeaturePublication.__call__
    pub = vision_delivery.PreparedFeaturePublication.__new__(vision_delivery.PreparedFeaturePublication)
    requests = SimpleNamespace(
        capacity=2,
        generation=m_i64((2,)),
        consumed_tokens=m_i64((2,)),
        generated_tokens=m_i64((2,)),
        status=m_i32((2,)),
        error_code=m_i32((2,)),
    )
    pub.state = SimpleNamespace(
        requests=requests,
        arena=m_f32((2, 4, 8)),
        feature_slot=m_i32((1,)),
        generation=m_i64((2,)),
        count=m_i32((2,)),
    )
    pub.inputs = SimpleNamespace(
        vision_feature_offset=m_i32((1,)),
        vision_slot=m_i32((1,)),
        vision_generation=m_i64((1,)),
    )
    pub.records = m_i64((2, 2, 24))
    pub.frame = m_i32((1,))
    pub.sequence = m_i64((1,))
    pub.record_fields = 24

    launches.clear()
    pub(m_f32((4, 8)), m_i32((1,)), m_i32((1,)))
    assert launches == [("_publish", target), ("_finish", target)]
    assert active[0] == ambient

    # Fail-closed pre-mutation check: mismatch on trailing _finish operand rejects before _publish launches.
    launches.clear()
    pub.sequence = m_i64((1,), dev=other)
    with pytest.raises(ValueError, match="share one device"):
        pub(m_f32((4, 8)), m_i32((1,)), m_i32((1,)))
    assert launches == []
    assert active[0] == ambient


def test_eager_triton_device_scope_never_enters_cuda_device_under_fake_functional_or_make_fx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_cuda_device(dev):
        raise AssertionError(f"must not enter torch.cuda.device({dev!r}) during tracing")

    monkeypatch.setattr(torch.cuda, "device", _forbid_cuda_device)

    # Meta tensors stay on nullcontext without touching torch.cuda.device.
    meta_a = torch.empty((4, 8), dtype=torch.float32, device="meta")
    with eager_triton_device_scope(meta_a):
        pass

    # FakeTensorMode and FunctionalTensor(FakeTensor) stay on nullcontext on cuda:0 (physical-1-GPU-safe).
    with FakeTensorMode():
        fake_a = torch.empty((4, 16), dtype=torch.float32, device="cuda:0")
        fake_rows = torch.zeros((2,), dtype=torch.int32, device="cuda:0")
        fake_out = torch.empty((2, 16), dtype=torch.float32, device="cuda:0")

        with eager_triton_device_scope(fake_a, fake_rows, fake_out):
            pass
        with FunctionalTensorMode():
            func_a = FunctionalTensor.to_functional(fake_a)
            with eager_triton_device_scope(func_a):
                pass

        # Mixed devices are still rejected even under FakeTensorMode.
        fake_cpu = torch.empty((2,), dtype=torch.int32, device="cpu")
        with pytest.raises(ValueError, match="share one device"):
            with eager_triton_device_scope(fake_a, fake_cpu):
                pass

        # make_fx tracing of state.gather_rows never enters torch.cuda.device.
        gm = make_fx(lambda s, r, o: state.gather_rows(s, r, o))(fake_a, fake_rows, fake_out)
        assert gm is not None
