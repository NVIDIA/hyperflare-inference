# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Direct execution's request parsing and reply decoding, without a model."""

import pytest

from ignition.direct.scheduler import AdmissionError
from ignition.direct.server import _Frontend, _sampling

DEFAULTS = {"temperature": 1., "top_p": .95, "top_k": -1, "seed": 0, "min_p": 0., "repetition_penalty": 1.,
            "presence_penalty": 0., "frequency_penalty": 0.}


def test_request_sampling_clamps_to_defaults_without_ranges_and_preserves_seed():
    sampling = _sampling({"seed": 1101, "top_p": 1}, DEFAULTS)
    assert (sampling.seed, sampling.temperature, sampling.top_p, sampling.top_k) == (1101, 1., .95, -1)
    assert _sampling({}, DEFAULTS).values() == (1., .95, 0., 1., 0., 0.)
    assert _sampling({"temperature": 0, "top_k": 500}, DEFAULTS).values() == (1., .95, 0., 1., 0., 0.)
    for body in ({"temperature": float("inf")}, {"seed": -1}, {"top_p": "high"}, {"seed": 1.5}, {"top_k": 1.5}):
        with pytest.raises(AdmissionError):
            _sampling(body, DEFAULTS)


def test_request_sampling_clamps_to_inclusive_model_ranges():
    bounds = dict(temperature=(.5, 1.5), top_p=(.5, 1.), min_p=(0., .5),
                  repetition_penalty=(.5, 2.), presence_penalty=(-2., 2.), frequency_penalty=(-1., 1.),
                  top_k=(-1, 100))
    defaults = {**DEFAULTS, "ranges": {name: dict(min=low, max=high) for name, (low, high) in bounds.items()}}
    for side, value in [(0, -10**100), (1, 10**100)]:
        sampling = _sampling({**dict.fromkeys(bounds, value), "seed": 2**64 - 1}, defaults)
        assert sampling.seed == 2**64 - 1
        for name, endpoints in bounds.items():
            assert getattr(sampling, name) == endpoints[side]
    assert _sampling({"temperature": .75, "top_k": 5}, defaults).temperature == .75
    assert _sampling({"temperature": .75, "top_k": 5}, defaults).top_k == 5


class Tokenizer:
    def decode(self, tokens, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(token) for token in tokens)


def frontend():
    result = object.__new__(_Frontend)
    result.tokenizer, result.eos = Tokenizer(), {0}
    return result


def test_replies_split_reasoning_when_the_prompt_opens_a_think_block():
    text = [ord(c) for c in "plan</think>\nThe code is 2U2GYCZF, 198."] + [0]
    assert frontend().reply(text, "<|user|>q<|assistant|><think>") == ("The code is 2U2GYCZF, 198.", "plan")
    assert frontend().reply([ord(c) for c in "still thinking"], "<|assistant|><think>") == ("", "still thinking")
    assert frontend().reply([ord(c) for c in "plain"], "<|assistant|>") == ("plain", None)


def test_frontend_preserves_the_prepared_tokenizer_pipeline(tmp_path):
    import json

    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    text = "hello world\nhello again"
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.train_from_iterator([text], trainers.BpeTrainer(
        vocab_size=128, special_tokens=["<unk>", "<s>", "</s>"]))
    path = tmp_path / "tokenizer.json"
    tokenizer.save(str(path))
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "LlamaTokenizerFast", "bos_token": "<s>", "eos_token": "</s>",
        "unk_token": "<unk>"}))
    (tmp_path / "chat_template.jinja").write_text("{{ messages[0]['content'] }}")
    frontend = _Frontend({"assets": {"tokenizer": {"path": str(path)}},
                          "frontend": {"eos_token_ids": [tokenizer.token_to_id("</s>")]}})
    ids, rendered = frontend.render({"messages": [{"role": "user", "content": text}]})
    assert rendered == text
    assert ids == tokenizer.encode(text, add_special_tokens=False).ids
    assert frontend.reply(ids, rendered) == (text, None)


def test_graph_replay_saves_graph_times_that_eager_execution_reads(tmp_path):
    import threading

    from ignition.direct.scheduler import Layout, Scheduler
    from ignition.direct.server import DirectServer, load_graph_times

    graphs = {("speculative", 1, 1): "speculative1x1", ("speculative", 1, 2): "speculative1x2",
              ("prefill", 1, 128): "prefill128"}
    layout = Layout(bindings={}, buffer_specs={}, page_views={}, capacity=1, max_active=1, context=1024, page_tokens=64, table_width=16, pages=16, snapshots=0,
                    prefill_chunk=128, vocabulary=16, eos=(1,), graphs=graphs, widths=(1, 2), record_fields=32)
    server = object.__new__(DirectServer)
    server.layout, server.scheduler, server.lock = layout, Scheduler(layout), threading.Lock()
    server.graph_times = tmp_path / "times.json"
    server.scheduler.policy.costs.observe(("speculative", 1, 2), 9_000_000)
    server.scheduler.policy.costs.observe(("prefill", 1, 128), 30_000_000)
    server._save_graph_times()
    assert load_graph_times(server.graph_times, layout) == {"speculative1x2": 9_000_000, "prefill128": 30_000_000}
    # Graphs another preparation named are ignored.
    server.graph_times.write_text('{"graph_ns": {"speculative1x1": 4000000, "decode64": 5}}')
    assert load_graph_times(server.graph_times, layout) == {"speculative1x1": 4_000_000}
    server.graph_times.write_text("{}")
    with pytest.raises(AdmissionError, match="cannot read graph times"):
        load_graph_times(server.graph_times, layout)


def test_direct_server_init_stops_steps_when_http_bind_fails(monkeypatch):
    from types import SimpleNamespace

    from ignition.direct import server as direct_server

    stopped = []

    class FakeSteps:
        def __init__(self, model, peers, *, eager):
            self.peers = peers

        def stop(self):
            stopped.append(self.peers)

    layout = SimpleNamespace(core_parameters=())
    monkeypatch.setattr(direct_server.Layout, "of", staticmethod(lambda model: layout))
    monkeypatch.setattr(direct_server, "Scheduler", lambda layout: SimpleNamespace())
    monkeypatch.setattr(direct_server, "_Frontend", lambda cfg: SimpleNamespace())
    monkeypatch.setattr(direct_server, "RankSteps", FakeSteps)

    model = SimpleNamespace(server_config={})
    with pytest.raises(ValueError):
        direct_server.DirectServer(
            model,
            ("peer1",),
            bind="127.0.0.1:not-a-port",
            eager=False,
            served_names=("test-model",),
            verbose=False,
        )

    assert stopped == [("peer1",)]


def test_direct_server_serve_preserves_outer_exception_and_runs_all_teardown():
    import queue
    import threading
    from types import SimpleNamespace

    from ignition.direct.server import DirectServer

    events = []

    class FakeHttp:
        def serve_forever(self):
            pass

        def shutdown(self):
            events.append("shutdown")
            raise RuntimeError("http shutdown failed")

        def server_close(self):
            events.append("server_close")

    class FakeSteps:
        def stop(self):
            events.append("steps.stop")
            raise BrokenPipeError("peer gone")

    def failing_plan():
        events.append("plan")
        raise KeyboardInterrupt("operator interrupt")

    server = object.__new__(DirectServer)
    server.http = FakeHttp()
    server.steps = FakeSteps()
    server.graph_times = None
    server.eager = False
    server.failure = None
    server.clock_ns = 0
    server.lock = threading.Lock()
    server.inbox = queue.Queue()
    server.scheduler = SimpleNamespace(
        idle=False,
        advance_to=lambda clock: None,
        plan=failing_plan,
        fail_all=lambda reason: [],
    )

    with pytest.raises(KeyboardInterrupt, match="operator interrupt") as exc_info:
        server.serve()

    assert events == ["plan", "shutdown", "server_close", "steps.stop"]
    notes = getattr(exc_info.value, "__notes__", [])
    assert any("HTTP server shutdown failed: RuntimeError: http shutdown failed" in note for note in notes)
    assert any("direct step teardown failed: BrokenPipeError: peer gone" in note for note in notes)


def test_direct_server_serve_isolates_earlier_teardown_error_before_http_and_steps():
    import queue
    import threading
    from types import SimpleNamespace

    from ignition.direct.server import DirectServer

    events = []

    class FakeHttp:
        def serve_forever(self):
            pass

        def shutdown(self):
            events.append("shutdown")
            raise RuntimeError("http shutdown failed")

        def server_close(self):
            events.append("server_close")

    class FakeSteps:
        def stop(self):
            events.append("steps.stop")
            raise BrokenPipeError("peer gone")

    def failing_plan():
        events.append("plan")
        raise RuntimeError("step runtime failure")

    server = object.__new__(DirectServer)
    server.http = FakeHttp()
    server.steps = FakeSteps()
    server.graph_times = None
    server.eager = False
    server.failure = None
    server.clock_ns = 0
    server.lock = threading.Lock()
    server.inbox = queue.Queue()
    server._deliver = lambda req: (
        events.append(f"deliver:{req.ident}"),
        (_ for _ in ()).throw(OSError("stderr closed")),
    )
    server.scheduler = SimpleNamespace(
        idle=False,
        advance_to=lambda clock: None,
        plan=failing_plan,
        fail_all=lambda reason: [SimpleNamespace(ident=7)],
    )

    with pytest.raises(OSError, match="stderr closed") as exc_info:
        server.serve()

    assert events == ["plan", "deliver:7", "shutdown", "server_close", "steps.stop"]
    notes = getattr(exc_info.value, "__notes__", [])
    assert any("HTTP server shutdown failed: RuntimeError: http shutdown failed" in note for note in notes)
    assert any("direct step teardown failed: BrokenPipeError: peer gone" in note for note in notes)
