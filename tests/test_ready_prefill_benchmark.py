# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Checks the returning-agent benchmark and its analysis against a local stand-in server."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import threading
import time

import pytest

import scripts.analyze_ready_prefill as analysis
import scripts.benchmark_ready_prefill as benchmark


class Service:
    """A stand-in for the chat endpoint with a fixed number of request slots."""

    def __init__(self, slots, call_delay=0.0, wrong=(), count_tokens=False):
        self.count_tokens = count_tokens
        self.posts = []
        self.models = []
        self.slots = threading.Semaphore(slots)
        self.lock = threading.Lock()
        self.pending = self.admitted = 0
        self.call_delay = call_delay
        self.wrong = wrong
        service = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *arguments):
                pass

            def do_GET(self):
                with service.lock:
                    text = (f"flare_requests_admitted_total {service.admitted}\n"
                            f"flare_pending_requests {service.pending}\nflare_preemptions_total 0\n")
                self.send_response(200)
                self.end_headers()
                self.wfile.write(text.encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with service.lock:
                    service.pending += 1
                    service.models.append(body.get("model"))
                    service.posts.append((time.monotonic(), "tools" in body, len(body["messages"])))
                service.slots.acquire()
                with service.lock:
                    service.pending -= 1
                    service.admitted += 1
                try:
                    self.send_response(200)
                    self.end_headers()
                    service.respond(body, self.send)
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass
                finally:
                    service.slots.release()

            def send(self, event):
                self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def respond(self, body, send):
        usage = lambda tokens: dict(prompt_tokens=100, completion_tokens=tokens,
                                    prompt_tokens_details=dict(cached_tokens=60))
        if self.count_tokens:
            # Four characters to a token, with every message before the last one cached.
            sizes = [len(message.get("content") or "") // 4 for message in body["messages"]]
            usage = lambda tokens: dict(prompt_tokens=sum(sizes), completion_tokens=tokens,
                                        prompt_tokens_details=dict(cached_tokens=sum(sizes[:-1])))
        if "tools" not in body:
            for _ in range(body["max_tokens"]):
                send(dict(choices=[dict(delta=dict(content="x"), token_ids=[1])]))
                time.sleep(0.01)
            send(dict(choices=[dict(delta={}, finish_reason="length")], usage=usage(body["max_tokens"])))
            return
        last = body["messages"][-1]
        text = last["content"]
        if last["role"] == "user":
            name, arguments = "read", dict(file=re.search(r"Call read with file (\S+\.rs)", text)[1])
        elif match := re.search(r"Next file: (\S+)", text):
            name, arguments = "read", dict(file=match[1])
        else:
            ticket = re.search(r"Candidate (\w+): 337 \* 29 = 9773|Ticket (\w+)", text)
            name, arguments = "record", dict(id=ticket[1] or ticket[2])
        if any(marker in json.dumps(arguments) for marker in self.wrong):
            arguments = {key: "other" for key in arguments}
        time.sleep(self.call_delay)
        call = dict(index=0, id="call-1", function=dict(name=name, arguments=json.dumps(arguments)))
        send(dict(choices=[dict(delta=dict(tool_calls=[call]), token_ids=[1, 2, 3])]))
        send(dict(choices=[dict(delta={}, finish_reason="tool_calls")], usage=usage(3)))


@pytest.fixture
def corpus(tmp_path):
    files = []
    for index in range(2):
        data = (f"fn source_{index}() {{}}\n" * 40).encode()
        (tmp_path / f"source-{index}.rs").write_bytes(data)
        files.append(dict(group="coding", fixture=f"source-{index}.rs", sha256=hashlib.sha256(data).hexdigest()))
    (tmp_path / "manifest.json").write_text(json.dumps(dict(files=files)))
    return tmp_path


def visit(service, corpus, directory, capsys, pattern, decoders, *options):
    """Runs one benchmark cell against `service` and writes its client and counter files."""
    arguments = benchmark.parse_arguments([
        "--corpus", str(corpus), "--port", str(service.port), "--rep", "1", "--pattern", pattern,
        "--decoders", str(decoders), *options])
    directory.mkdir(exist_ok=True)
    stem = directory / f"{pattern}-1-{decoders}"
    finished = threading.Event()
    with stem.with_suffix(".phases").open("x") as samples, ThreadPoolExecutor(max_workers=1) as pool:
        observer = pool.submit(benchmark.sample_phases, service.port, samples, finished, 0.005)
        try:
            benchmark.run(arguments)
        finally:
            finished.set()
            observer.result()
    text = capsys.readouterr().out
    stem.with_suffix(".jsonl").write_text(text)
    return [json.loads(line) for line in text.splitlines()], analysis.summarize_cell(stem.with_suffix(".jsonl"))[1]


def test_corpus_loader_requires_at_least_two_coding_files_and_model_flag_reaches_requests(corpus, tmp_path, capsys):
    single = tmp_path / "single-corpus"
    single.mkdir()
    data = b"fn only() {}\n"
    (single / "only.rs").write_bytes(data)
    (single / "manifest.json").write_text(json.dumps(dict(files=[
        dict(group="coding", fixture="only.rs", sha256=hashlib.sha256(data).hexdigest()),
    ])))
    with pytest.raises(ValueError, match="at least two coding files"):
        benchmark.load_sources(single)
    bad_digest = tmp_path / "bad-digest-corpus"
    bad_digest.mkdir()
    (bad_digest / "a.rs").write_bytes(b"fn a() {}\n")
    (bad_digest / "b.rs").write_bytes(b"fn b() {}\n")
    (bad_digest / "manifest.json").write_text(json.dumps(dict(files=[
        dict(group="coding", fixture="a.rs", sha256="0" * 64),
        dict(group="coding", fixture="b.rs", sha256=hashlib.sha256(b"fn b() {}\n").hexdigest()),
    ])))
    with pytest.raises(ValueError, match="Corpus digest mismatch"):
        benchmark.load_sources(bad_digest)
    with pytest.raises(SystemExit):
        benchmark.parse_arguments(["--corpus", str(corpus), "--rep", "1", "--pattern", "cold",
                                   "--decoders", "0", "--model", "   "])
    service = Service(slots=8)
    visit(service, corpus, tmp_path / "custom-model", capsys, "cold", 0,
          "--agents", "2", "--horizon", "0.5", "--model", "Custom-Model")
    assert service.models and set(service.models) == {"Custom-Model"}


def test_corpus_loader_accepts_plain_source_directories_and_rejects_invalid_inputs(tmp_path):
    plain = tmp_path / "plain-corpus"
    plain.mkdir()
    (plain / "b.rs").write_text("fn b() {}\n", encoding="utf-8")
    (plain / "a.rs").write_text("fn a() {}\n", encoding="utf-8")
    (plain / ".hidden.rs").write_text("fn hidden() {}\n", encoding="utf-8")
    subdir = plain / "nested"
    subdir.mkdir()
    (subdir / "c.rs").write_text("fn c() {}\n", encoding="utf-8")
    assert benchmark.load_sources(plain) == ["fn a() {}\n", "fn b() {}\n"]

    not_a_dir = tmp_path / "file.rs"
    not_a_dir.write_text("fn x() {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a directory"):
        benchmark.load_sources(not_a_dir)
    with pytest.raises(ValueError, match="not a directory"):
        benchmark.load_sources(tmp_path / "missing-corpus")

    one_file = tmp_path / "one-file-corpus"
    one_file.mkdir()
    (one_file / "only.rs").write_text("fn only() {}\n", encoding="utf-8")
    (one_file / ".ignored.rs").write_text("fn ignored() {}\n", encoding="utf-8")
    (one_file / "sub").mkdir()
    with pytest.raises(ValueError, match="at least two"):
        benchmark.load_sources(one_file)

    empty_file = tmp_path / "empty-file-corpus"
    empty_file.mkdir()
    (empty_file / "a.rs").write_text("fn a() {}\n", encoding="utf-8")
    (empty_file / "b.rs").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        benchmark.load_sources(empty_file)

    bad_utf8 = tmp_path / "bad-utf8-corpus"
    bad_utf8.mkdir()
    (bad_utf8 / "a.rs").write_text("fn a() {}\n", encoding="utf-8")
    (bad_utf8 / "b.rs").write_bytes(b"\xff\xfe\xfd")
    with pytest.raises(ValueError, match="UTF-8"):
        benchmark.load_sources(bad_utf8)


def test_summarize_requires_preemption_endpoints_on_every_repeat(tmp_path):
    def write_samples(directory, name, samples):
        (directory / f"{name}.phases").write_text("".join(json.dumps(s) + "\n" for s in samples))

    full_samples_1 = [
        dict(t=99.0, flare_requests_admitted_total=1, flare_pending_requests=0, flare_preemptions_total=2),
        dict(t=105.0, flare_requests_admitted_total=2, flare_pending_requests=0, flare_preemptions_total=4),
    ]
    full_samples_2 = [
        dict(t=99.0, flare_requests_admitted_total=3, flare_pending_requests=0, flare_preemptions_total=5),
        dict(t=105.0, flare_requests_admitted_total=4, flare_pending_requests=0, flare_preemptions_total=8),
    ]
    no_preempt_samples = [
        dict(t=99.0, flare_requests_admitted_total=3, flare_pending_requests=0),
        dict(t=105.0, flare_requests_admitted_total=4, flare_pending_requests=0),
    ]

    # Missing .phases on repeat 2 omits workload-wide preemptions instead of summing repeat 1 only.
    missing_phases = tmp_path / "missing-phases"
    write_cell(missing_phases, "single-1-1", {"1-single-0": (1.0, "valid")}, [steady()])
    write_cell(missing_phases, "single-2-1", {"2-single-0": (1.0, "valid")}, [steady()])
    write_samples(missing_phases, "single-1-1", full_samples_1)
    summary = analysis.summarize(analysis.read_visits([missing_phases])[0][("single", 1)])
    assert summary["admitted"] == 1
    assert "preemptions" not in summary

    # Missing flare_preemptions_total on repeat 2 also omits workload-wide preemptions.
    missing_counter = tmp_path / "missing-counter"
    write_cell(missing_counter, "single-1-1", {"1-single-0": (1.0, "valid")}, [steady()])
    write_cell(missing_counter, "single-2-1", {"2-single-0": (1.0, "valid")}, [steady()])
    write_samples(missing_counter, "single-1-1", full_samples_1)
    write_samples(missing_counter, "single-2-1", no_preempt_samples)
    summary = analysis.summarize(analysis.read_visits([missing_counter])[0][("single", 1)])
    assert summary["admitted"] == 2
    assert "preemptions" not in summary

    # When every repeat samples flare_preemptions_total at both endpoints, summarize emits the sum.
    complete = tmp_path / "complete-preemptions"
    write_cell(complete, "single-1-1", {"1-single-0": (1.0, "valid")}, [steady()])
    write_cell(complete, "single-2-1", {"2-single-0": (1.0, "valid")}, [steady()])
    write_samples(complete, "single-1-1", full_samples_1)
    write_samples(complete, "single-2-1", full_samples_2)
    summary = analysis.summarize(analysis.read_visits([complete])[0][("single", 1)])
    assert summary["admitted"] == 2
    assert summary["preemptions"] == 5


def test_closed_loop_counts_every_step_over_a_fixed_horizon(corpus, tmp_path, capsys):
    service = Service(slots=8, wrong=("closed-1-",))
    started = time.monotonic()
    rows, cell = visit(service, corpus, tmp_path / "visit", capsys, "closed", 2,
                       "--agents", "3", "--chain", "3", "--tool-delay", "0.02", "--horizon", "1.2",
                       "--incumbent-tokens", "1000")
    assert time.monotonic() - started < 2.0 + 1.2 + 1.0
    window, = [row for row in rows if row["kind"] == "window"]
    assert window["end"] - window["start"] == pytest.approx(1.2)
    # Both background streams ran to the end of the horizon and were cut there.
    background = [row for row in rows if row["kind"] == "background"]
    assert {row["key"] for row in background} == {0, 1} and all(row["cut"] for row in background)
    returns = [row for row in rows if row["kind"] == "return" and row["start"] <= window["end"]]
    # Agent 1 receives a wrong argument for every call, so its sessions end at an
    # invalid prime and post no tool result. Each such session is one invalid step.
    assert all("closed-1-" not in row["key"] for row in returns)
    lost = [row for row in rows if row["kind"] == "prime" and not row["valid"] and not row["cut"]
            and row["end"] <= window["end"]]
    assert lost and all("closed-1-" in row["key"] for row in lost)
    assert cell["attempted"] == len(returns) + len(lost) > 6
    assert cell["invalid"] >= len(lost)
    assert cell["valid"] + cell["invalid"] + cell["unfinished"] == cell["attempted"]
    assert cell["valid"] >= 6 and cell["seconds"] == pytest.approx(1.2)
    assert all(0 < wait < 1.2 for wait in cell["complete"])
    # About 100 tokens per second from each background stream over the horizon.
    assert 150 < cell["incumbent_tokens"] <= 245
    assert cell["cadence"] == pytest.approx(0.01, abs=0.01) and max(cell["gaps"]) < 0.2
    assert cell["admitted"] >= cell["valid"]


def test_closed_loop_with_a_context_primes_before_the_streams_and_does_not_restart(corpus, tmp_path, capsys):
    service = Service(slots=8, count_tokens=True)
    rows, cell = visit(service, corpus, tmp_path / "context", capsys, "closed", 2,
                       "--agents", "2", "--chain", "4", "--tool-delay", "0.2", "--horizon", "1.5",
                       "--incumbent-tokens", "1000", "--context-chars", "8000", "--result-chars", "800")
    window, = [row for row in rows if row["kind"] == "window"]
    primes = [row for row in rows if row["kind"] == "prime"]
    background = [row for row in rows if row["kind"] == "background"]
    returns = [row for row in rows if row["kind"] == "return"]
    # One priming call per agent, complete before any background stream is posted.
    assert sorted(row["key"] for row in primes) == ["1-closed-0-0", "1-closed-1-0"]
    assert all(row["valid"] for row in primes)
    assert max(row["end"] for row in primes) <= min(row["start"] for row in background) <= window["armed"]
    first_stream = min(time for time, tools, _ in service.posts if not tools)
    assert [messages for time, tools, messages in service.posts if tools and time < first_stream] == [1, 1]
    # Each agent posts its four results and stops: a finished session is not followed
    # by another priming call inside the horizon.
    assert sorted(row["key"] for row in returns) == [f"1-closed-{agent}-0-{step}" for agent in (0, 1)
                                                     for step in range(4)]
    assert all(row["valid"] and window["start"] <= row["start"] for row in returns)
    assert (cell["attempted"], cell["valid"], cell["invalid"]) == (8, 8, 0)
    # A primed agent posts its first result when the horizon starts, so no part of the
    # horizon passes before the measured work, and the tool delay separates each
    # later result from the call before it.
    posted = {row["key"]: row for row in returns}
    for agent in (0, 1):
        steps = [posted[f"1-closed-{agent}-0-{step}"] for step in range(4)]
        assert steps[0]["start"] - window["start"] < 0.1
        assert all(later["start"] - earlier["end"] >= 0.2 for earlier, later in zip(steps, steps[1:]))
    # The first message holds the 8,000-character context and each result 800
    # characters from a different offset of the corpus.
    contexts = {row["usage"]["prompt_tokens"] for row in primes}
    assert all(2000 < tokens < 2100 for tokens in contexts)
    results = [row["usage"]["prompt_tokens"] - row["usage"]["prompt_tokens_details"]["cached_tokens"]
               for row in returns]
    assert all(200 <= tokens <= 210 for tokens in results)
    summary = analysis.summarize([cell])
    assert 2000 < summary["cached_tokens_p50"] < 2900
    assert (summary["prefill_tokens_p50"], summary["generated_tokens_p50"]) == (results[0], 3)
    assert benchmark.excerpt(["ab", "cd"], 4, 9) == "d\nab\ncd\na"
    # Successive results come from successive corpus offsets, and the default result
    # is the first 600 characters of the second file.
    source = benchmark.load_sources(corpus)
    texts = [benchmark.chain_result(source, "k", step, 4, 800)[0] for step in range(3)]
    body = "\n".join(source) + "\n"
    assert [text[:800] for text in texts] == [benchmark.excerpt(source, 800 * step, 800) for step in range(3)]
    assert texts[0][:800] == body[:800] and texts[1][:800] == (body * 2)[800:1600] and len(set(texts)) == 3
    assert benchmark.chain_result(source, "k", 0, 4)[0].startswith(source[1][:600] + "\nNext file: ")
    with pytest.raises(SystemExit):
        benchmark.parse_arguments(["--corpus", str(corpus), "--rep", "1", "--pattern", "burst", "--decoders", "0",
                                   "--context-chars", "100"])


def test_open_pattern_counts_invalid_primes_and_cuts_unfinished_returns(corpus, tmp_path, capsys, monkeypatch):
    rows, cell = visit(Service(slots=8, wrong=("burst-3",)), corpus, tmp_path / "invalid", capsys,
                       "burst", 1, "--horizon", "0.5", "--incumbent-tokens", "1000")
    skipped, = [row for row in rows if row["kind"] == "return" and not row["primed"]]
    assert skipped["key"] == "1-burst-3"
    assert (cell["attempted"], cell["valid"], cell["invalid"], cell["unfinished"]) == (5, 4, 1, 0)
    assert cell["finish"] is None
    # A call still in flight when the horizon ends is unfinished, and the visit ends there.
    # The stand-in answers the priming calls at once and takes 5 s for each return.
    service = Service(slots=8)
    observe = benchmark.observe

    def slow_returns(*arguments, **kwargs):
        service.call_delay = 5.0
        return observe(*arguments, **kwargs)

    monkeypatch.setattr(benchmark, "observe", slow_returns)
    started = time.monotonic()
    rows, cell = visit(service, corpus, tmp_path / "cut", capsys, "burst", 0, "--horizon", "0.3")
    assert time.monotonic() - started < 2.0
    assert (cell["attempted"], cell["valid"], cell["invalid"], cell["unfinished"]) == (5, 0, 0, 5)


def test_full_slots_split_a_return_into_time_before_and_after_admission(corpus, tmp_path, capsys):
    # Two slots, both held by background requests of 250 tokens that are not resubmitted.
    rows, cell = visit(Service(slots=2), corpus, tmp_path / "full", capsys, "full", 2,
                       "--slots", "2", "--horizon", "2.5", "--incumbent-tokens", "250")
    assert len([row for row in rows if row["kind"] == "background"]) == 2
    assert (cell["attempted"], cell["valid"]) == (1, 1)
    # The return is posted 2 s after the background streams became visible and waits
    # for the first of them to end near 2.5 s of streaming.
    assert 0.2 < cell["before_admission"] < 0.8
    assert 0 <= cell["after_admission"] < 0.2
    assert cell["complete"][0] == pytest.approx(cell["before_admission"] + cell["after_admission"], abs=0.1)
    summary = analysis.summarize([cell])
    assert summary["preemptions"] == 0
    # One request waited that long for a slot, and it is the only admission in the horizon.
    assert summary["mean_admission_wait"] == pytest.approx(cell["before_admission"], abs=0.1)
    with pytest.raises(SystemExit):
        benchmark.parse_arguments(["--corpus", str(corpus), "--rep", "1", "--pattern", "full", "--decoders", "16"])
    with pytest.raises(SystemExit):
        benchmark.parse_arguments(["--corpus", str(corpus), "--rep", "1", "--pattern", "burst", "--decoders", "33"])
    benchmark.parse_arguments(["--corpus", str(corpus), "--rep", "1", "--pattern", "burst", "--decoders", "27"])


def test_admission_ignores_post_horizon_increments_and_partial_counter_samples():
    samples = [
        dict(t=99.9, flare_requests_admitted_total=2, flare_pending_requests=0),
        dict(t=105.0, flare_requests_admitted_total=2, flare_pending_requests=1, flare_preemptions_total=5),
        dict(t=110.0, flare_requests_admitted_total=2, flare_pending_requests=1, flare_preemptions_total=5),
        # Admission after the horizon ended at 110.0 (for example after socket teardown).
        dict(t=110.2, flare_requests_admitted_total=3, flare_pending_requests=0, flare_preemptions_total=5),
    ]
    returns = [dict(primed=True, start=100.0, events=[])]
    result = analysis.admission(samples, 100.0, 110.0, returns)
    assert "before_admission" not in result
    assert "preemptions" not in result


def test_cold_prompts_report_the_time_until_all_finished(corpus, tmp_path, capsys):
    rows, cell = visit(Service(slots=8, call_delay=0.1), corpus, tmp_path / "cold", capsys, "cold", 0,
                       "--agents", "4", "--horizon", "1.0")
    window, = [row for row in rows if row["kind"] == "window"]
    assert window["agents"] == 4
    assert (cell["attempted"], cell["valid"]) == (4, 4)
    assert cell["finish"] == pytest.approx(max(cell["complete"]), abs=0.05)
    assert 0.1 <= cell["finish"] < 0.5


def test_cold_validation_rejects_incomplete_and_mismatched_cohorts(tmp_path):
    # A cold log whose recorded window expects 4 prompts but contains only 1 is rejected.
    write_cell(tmp_path / "truncated", "cold-1-0", {"1-cold-0": (0.4, "valid")}, [])
    trunc_path = tmp_path / "truncated" / "cold-1-0.jsonl"
    rows = [json.loads(line) for line in trunc_path.read_text().splitlines()]
    rows[0].update(key="cold", rep=1, decoders=0, agents=4)
    trunc_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="incomplete cold prompt cohort"):
        analysis.summarize_cell(trunc_path)

    # Even without window.agents (legacy log), compare rejects mismatched cold prompt counts
    # and gate refuses to pass cold_prompts_hold for a partial cohort.
    full_returns = {f"1-cold-{i}": (0.5 + 0.1 * i, "valid") for i in range(5)}
    write_cell(tmp_path / "base1", "cold-1-0", full_returns, [])
    write_cell(tmp_path / "base2", "cold-1-0", full_returns, [])
    write_cell(tmp_path / "partial1", "cold-1-0", {"1-cold-0": (0.2, "valid")}, [])
    write_cell(tmp_path / "partial2", "cold-1-0", {"1-cold-0": (0.2, "valid")}, [])
    base = analysis.read_visits([tmp_path / "base1", tmp_path / "base2"])
    partial = analysis.read_visits([tmp_path / "partial1", tmp_path / "partial2"])
    with pytest.raises(ValueError, match="Different cold prompt counts"):
        analysis.compare(base, partial)
    noise = analysis.spread(base, ("cold", 0))
    checks = analysis.gate(("cold", 0), base[0][("cold", 0)], partial[0][("cold", 0)], noise)
    assert checks["cold_prompts_hold"] is False

    # Dropping the long prompt (1-cold-0) from a legacy cold log leaves non-contiguous keys
    # and is rejected even when window.agents is absent.
    missing_long = {f"1-cold-{i}": (0.5 + 0.1 * i, "valid") for i in range(1, 5)}
    write_cell(tmp_path / "missing-long", "cold-1-0", missing_long, [])
    with pytest.raises(ValueError, match="non-contiguous cold prompt keys"):
        analysis.summarize_cell(tmp_path / "missing-long" / "cold-1-0.jsonl")

    # Closed-loop visits with mismatched declared window.agents are rejected before gating.
    for name, agents in (("closed-b1", 4), ("closed-b2", 4), ("closed-v1", 8), ("closed-v2", 8)):
        write_cell(tmp_path / name, "closed-1-1", {"1-closed-0-0-0": (1.0, "valid")}, [steady()])
        p = tmp_path / name / "closed-1-1.jsonl"
        rows = [json.loads(line) for line in p.read_text().splitlines()]
        rows[0].update(key="closed", rep=1, decoders=1, agents=agents)
        p.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="Different agent counts"):
        analysis.compare(
            analysis.read_visits([tmp_path / "closed-b1", tmp_path / "closed-b2"]),
            analysis.read_visits([tmp_path / "closed-v1", tmp_path / "closed-v2"]),
        )


def write_cell(directory, name, returns, background, *, horizon=10.0):
    """Writes a client file whose horizon starts at 100 s after a two-second armed interval."""
    directory.mkdir(exist_ok=True)
    rows = [dict(kind="window", key="x", armed=98.0, start=100.0, end=100.0 + horizon)]
    usage = dict(prompt_tokens=100, completion_tokens=3, prompt_tokens_details=dict(cached_tokens=60))
    for key, (complete, state) in returns.items():
        row = dict(kind="return", key=key, primed=state != "unprimed", valid=state == "valid")
        if state != "unprimed":
            row.update(start=100.0, end=100.0 + complete, complete=None if state == "cut" else 100.0 + complete,
                       done=state != "cut", cut=state == "cut", usage=usage,
                       events=[] if state == "cut" else [[100.0 + complete, 3, True]])
        rows.append(row)
    for lane, times in enumerate(background):
        # Each delivery arrives as a token event and a visible event 0.1 ms apart, twice.
        events = [[time + offset, tokens, visible] for time in times
                  for offset, tokens, visible in ((0, 4, False), (1e-4, 0, True), (2e-4, 4, False), (3e-4, 0, True))]
        rows.append(dict(kind="background", key=lane, start=90.0, end=100.0 + horizon, done=False, cut=True,
                         events=events))
    (directory / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def steady(pause=None):
    """Visible events every 0.1 s from 98 s to 110 s, optionally silent for an interval."""
    times = [98.0 + 0.1 * step for step in range(121)]
    return [time for time in times if pause is None or not pause[0] < time < pause[1]]


def test_incumbent_measures_do_not_depend_on_when_the_returns_finish(tmp_path):
    for name, complete in (("slow", 6.0), ("fast", 0.5)):
        write_cell(tmp_path / name, "burst-1-2", {"1-burst-0": (complete, "valid")},
                   [steady(pause=(101.0, 101.45)), steady()])
    slow, fast = (analysis.summarize(analysis.read_visits([tmp_path / name])[0][("burst", 2)])
                  for name in ("slow", "fast"))
    for name in ("incumbent_tokens", "gap_p95", "gap_p99", "longest_gap", "long_gaps", "incumbent_tokens_per_s"):
        assert slow[name] == fast[name]
    # The events of one delivery are not gaps: every gap is a round interval.
    assert slow["longest_gap"] == pytest.approx(0.5) and slow["long_gaps"] == 1
    assert slow["gap_p95"] == pytest.approx(0.1)
    assert (slow["complete_p95"], fast["complete_p95"]) == (pytest.approx(6.0), pytest.approx(0.5))


def test_a_call_that_completes_after_the_horizon_is_unfinished(tmp_path):
    # The horizon ends at 110 s. The second call's last bytes arrive 15 ms later.
    write_cell(tmp_path / "late", "closed-1-1",
               {"1-closed-0-0": (9.9, "valid"), "1-closed-0-1": (10.015, "valid")}, [steady()])
    cell, = analysis.read_visits([tmp_path / "late"])[0][("closed", 1)]
    assert (cell["attempted"], cell["valid"], cell["unfinished"], cell["invalid"]) == (2, 1, 1, 0)
    assert cell["complete"] == [pytest.approx(9.9)]
    # A call whose finish event arrives in the horizon and whose stream ends after it
    # is unfinished as well.
    path = tmp_path / "late" / "closed-1-1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    first = next(row for row in rows if row["key"] == "1-closed-0-0")
    first["end"] = 110.02
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cell, = analysis.read_visits([tmp_path / "late"])[0][("closed", 1)]
    assert (cell["valid"], cell["unfinished"]) == (0, 2)
    # A request posted after the horizon ended is not a step of this visit.
    first["start"] = 110.001
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cell, = analysis.read_visits([tmp_path / "late"])[0][("closed", 1)]
    assert (cell["attempted"], cell["unfinished"]) == (1, 1)


def test_spaced_posts_stop_at_the_horizon(corpus, tmp_path, capsys):
    # Thirteen posts 250 ms apart would take three seconds; the horizon is 0.3 s.
    started = time.monotonic()
    rows, cell = visit(Service(slots=16), corpus, tmp_path / "short", capsys, "sustained", 0, "--horizon", "0.3")
    window, = [row for row in rows if row["kind"] == "window"]
    returns = [row for row in rows if row["kind"] == "return"]
    assert 1 <= len(returns) <= 3 and all(row["start"] <= window["end"] for row in returns)
    assert time.monotonic() - started < 1.0 + 13 * 0.3


def test_a_fixed_work_visit_must_finish_as_many_calls_as_its_baseline(tmp_path):
    def single(name, state):
        write_cell(tmp_path / name, "single-1-1", {"1-single-0": (1.0, state)}, [steady()])
        return tmp_path / name

    stock = analysis.read_visits([single("stock1", "valid"), single("stock2", "valid")])
    for state, expected in (("valid", True), ("cut", False)):
        variants = analysis.read_visits([single(f"{state}{i}", state) for i in (1, 2)])
        result, = analysis.compare(stock, variants)
        assert [checks["returns_complete"] for checks in result["gate"]] == [expected, expected]
        # The background limits alone hold in both cases.
        assert all(checks["incumbent_tokens_hold"] and checks["invalid_steps_hold"] for checks in result["gate"])


def test_a_stream_silent_at_the_horizon_counts_as_a_stall(tmp_path):
    silent = [time for time in steady() if time < 104.0]
    write_cell(tmp_path / "stall", "single-1-1", {"1-single-0": (1.0, "valid")}, [silent])
    summary = analysis.summarize(analysis.read_visits([tmp_path / "stall"])[0][("single", 1)])
    assert summary["longest_gap"] == pytest.approx(6.1, abs=0.01)


def test_a_gap_that_crosses_the_end_of_the_horizon_is_counted_once():
    def stream(*times):
        return dict(start=0.5, cut=True, events=[[time, 1, True] for time in times])

    # The stream is cut after the horizon of 1 s to 2 s and delivers at 1 s and 3 s:
    # one gap of the horizon's length, not that gap and a silent tail of the same length.
    assert analysis.incumbent_gaps([stream(1.0, 3.0)], 0.0, 1.0, 2.0) == ([1.0], [])
    # A stream silent from 1.25 s to the end contributes that tail after its last pair.
    assert analysis.incumbent_gaps([stream(1.0, 1.25)], 0.0, 1.0, 2.0) == ([0.25, 0.75], [])
    # A stream with no delivery in the horizon is silent for all of it, once: when
    # its deliveries surround the horizon, when its first delivery follows the
    # horizon, and when it never delivers.
    assert analysis.incumbent_gaps([stream(0.75, 3.0)], 0.0, 1.0, 2.0) == ([1.0], [])
    assert analysis.incumbent_gaps([stream(3.0)], 0.0, 1.0, 2.0) == ([1.0], [])
    assert analysis.incumbent_gaps([stream(3.0, 4.0)], 0.0, 1.0, 2.0) == ([1.0], [])
    assert analysis.incumbent_gaps([stream()], 0.0, 1.0, 2.0) == ([1.0], [])
    # A stream that was not cut with no completion timestamp has no silent tail.
    assert analysis.incumbent_gaps([dict(start=0.5, cut=False, events=[[1.0, 1, True], [1.25, 1, True]])],
                                   0.0, 1.0, 2.0) == ([0.25], [])
    # A stream that finishes normally after a silent tail reports that silence.
    assert analysis.incumbent_gaps([dict(start=0.5, cut=False, complete=1.8,
                                         events=[[1.0, 1, True], [1.25, 1, True]])],
                                   0.0, 1.0, 2.0) == ([0.25, pytest.approx(0.55)], [])
    # A continuing resubmitted lane counts the in-horizon wait from repost to first delivery.
    resubmitted = [
        dict(key=0, start=0.5, cut=False, complete=1.1, events=[[1.0, 1, True], [1.1, 1, True]]),
        dict(key=0, start=1.15, cut=True, events=[[1.6, 1, True], [1.8, 1, True]]),
    ]
    assert analysis.incumbent_gaps(resubmitted, 0.0, 1.0, 2.0) == (
        [pytest.approx(0.1), pytest.approx(0.45), pytest.approx(0.2), pytest.approx(0.2)], []
    )


def test_sustained_gate_matches_long_returns_by_repeat_key(tmp_path):
    def make_cell(repeat, latency):
        return dict(
            repeat=repeat, seconds=10.0, attempted=1, valid=1, unfinished=0, invalid=0,
            sessions={}, complete=[latency], ttft=[latency], step_tokens=[(10, 10, 3)],
            keys={f"{repeat}-sustained-0": latency}, incumbent_tokens=100, lost_seconds=0.0,
            gaps=[0.1], cadence=0.1, long_gaps=0, finish=latency,
        )

    baseline = [make_cell("1", 1.0), make_cell("2", 5.0)]
    variant = [make_cell("2", 9.0), make_cell("1", 1.8)]
    noise = {name: None for name in analysis.SPREAD_METRICS}
    checks = analysis.gate(("sustained", 1), baseline, variant, noise)
    assert checks["long_return_completes"] is True
    worse = [make_cell("2", 9.0), make_cell("1", 2.5)]
    assert analysis.gate(("sustained", 1), baseline, worse, noise)["long_return_completes"] is False


def test_spread_and_gate_use_repeated_baseline_visits_and_each_visit_order(tmp_path):
    def closed(name, valid, wait, every=0.1, failed=0):
        """A background stream that delivers every 0.1 s before the horizon and every `every` in it."""
        returns = {f"1-closed-{i}": (wait, "valid") for i in range(valid)}
        returns.update({f"1-closed-x{i}": (0, "unprimed") for i in range(failed)})
        times = [98.05 + 0.1 * step for step in range(20)]
        times += [100.05 + every * step for step in range(round(10 / every))]
        write_cell(tmp_path / name, "closed-1-1", returns, [times])
        return tmp_path / name

    stock = [closed("stock1", 10, 2.0), closed("stock2", 11, 1.9)]
    result, = analysis.compare(analysis.read_visits(stock), [])
    assert result["baseline_spread"]["valid_per_min"] == pytest.approx(6.0)
    assert result["baseline_spread"]["complete_p95"] == pytest.approx(0.1)
    assert "gate" not in result
    # Twenty valid steps of 1 s clear both spreads; twelve steps of 1.95 s do not.
    for name, valid, wait, expected in (("better", 20, 1.0, True), ("same", 12, 1.95, False)):
        variants = [closed(f"{name}{i}", valid, wait) for i in (1, 2)]
        result, = analysis.compare(analysis.read_visits(stock), analysis.read_visits(variants))
        assert [checks["closed_loop_improves"] for checks in result["gate"]] == [expected, expected]
        assert all(checks["invalid_steps_hold"] and checks["step_cost_holds"] for checks in result["gate"])
        # The token and gap limits are for workloads with a fixed amount of measured work.
        assert all("incumbent_tokens_hold" not in checks for checks in result["gate"])
    # Twenty steps that halve the background tokens cost 0.25 s of its output each,
    # against none for the baseline, and three invalid steps exceed the baseline's none.
    variants = [closed(f"worse{i}", 20, 1.0, every=0.2, failed=3) for i in (1, 2)]
    result, = analysis.compare(analysis.read_visits(stock), analysis.read_visits(variants))
    assert result["variant"]["step_cost"] == pytest.approx(0.25, abs=0.01)
    for checks in result["gate"]:
        assert not (checks["step_cost_holds"] or checks["invalid_steps_hold"])
    assert result["variant"]["attempted"] == 46 and result["variant"]["invalid"] == 6


def test_a_closed_loop_that_completes_no_call_does_not_improve(tmp_path):
    def closed(name, valid, wait=2.0):
        """`valid` completed calls, or eight calls cut at the horizon when there are none."""
        returns = {f"1-closed-{i}": (wait, "valid") for i in range(valid)}
        if not valid:
            returns = {f"1-closed-{i}": (10.0, "cut") for i in range(8)}
        write_cell(tmp_path / name, "closed-1-1", returns, [steady()])
        return tmp_path / name

    stalled = analysis.read_visits([closed("stalled1", 0), closed("stalled2", 0)])
    # Two completing baseline visits give every spread. A stalled variant has no
    # completion p95, and it fails the criterion instead of leaving it out.
    stock = analysis.read_visits([closed("stock1", 10), closed("stock2", 11, 1.9)])
    result, = analysis.compare(stock, stalled)
    assert result["baseline_spread"]["complete_p95"] == pytest.approx(0.1)
    assert (result["variant"]["valid"], result["variant"]["unfinished"]) == (0, 16)
    assert result["variant"]["complete_p95"] is None
    assert [checks["closed_loop_improves"] for checks in result["gate"]] == [False, False]
    # One of two baseline visits stalls, so the completion p95 has no spread. The
    # variant visit paired with the completing baseline visit still fails. The
    # pair in which neither visit completes a call has nothing to compare.
    stock = analysis.read_visits([closed("stock1", 10), closed("stalled0", 0)])
    result, = analysis.compare(stock, stalled)
    assert result["baseline_spread"]["complete_p95"] is None
    assert result["gate"][0]["closed_loop_improves"] is False
    assert "closed_loop_improves" not in result["gate"][1]


def test_fixed_work_workloads_limit_incumbent_tokens_gaps_and_stalls(tmp_path):
    def burst(name, every=0.1, pause=None):
        times = [98.0 + every * step for step in range(int(12 / every) + 1)]
        paused = [time for time in times if pause is None or not pause[0] < time < pause[1]]
        write_cell(tmp_path / name, "burst-1-2", {"1-burst-0": (1.0, "valid")}, [paused, times])
        return tmp_path / name

    stock = analysis.read_visits([burst("stock1"), burst("stock2")])
    names = ("incumbent_tokens_hold", "incumbent_gaps_hold", "longest_stall_holds")
    for name, options, expected in (("equal", {}, (True, True, True)),
                                    ("slow", dict(every=0.2), (False, False, True)),
                                    ("stall", dict(pause=(103.0, 103.55)), (True, True, False))):
        variants = analysis.read_visits([burst(f"{name}{i}", **options) for i in (1, 2)])
        result, = analysis.compare(stock, variants)
        assert [tuple(checks[key] for key in names) for checks in result["gate"]] == [expected, expected]
        assert all("step_cost_holds" not in checks for checks in result["gate"])
    with pytest.raises(ValueError, match="fixed observation horizon"):
        (tmp_path / "old").mkdir()
        (tmp_path / "old" / "burst-1-0.jsonl").write_text(json.dumps(dict(kind="prime", key="k", valid=True)) + "\n")
        analysis.read_visits([tmp_path / "old"])


def test_compare_rejects_unequal_horizons_and_token_gate_runs_without_gaps(tmp_path):
    write_cell(tmp_path / "base", "burst-1-1", {"1-burst-0": (1.0, "valid")}, [steady()], horizon=10.0)
    write_cell(tmp_path / "longer", "burst-1-1", {"1-burst-0": (1.0, "valid")}, [steady()], horizon=20.0)
    with pytest.raises(ValueError, match="Different observation horizons"):
        analysis.compare(analysis.read_visits([tmp_path / "base"]), analysis.read_visits([tmp_path / "longer"]))
    # A variant with zero background tokens and no gaps still fails incumbent_tokens_hold.
    write_cell(tmp_path / "empty", "burst-1-1", {"1-burst-0": (1.0, "valid")}, [[]], horizon=10.0)
    path = tmp_path / "empty" / "burst-1-1.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        if row["kind"] == "background":
            row["cut"] = False
            row["end"] = 99.0
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    result, = analysis.compare(analysis.read_visits([tmp_path / "base"]), analysis.read_visits([tmp_path / "empty"]))
    assert result["gate"][0]["incumbent_tokens_hold"] is False


def test_admission_clips_wait_integral_requires_gauges_and_guards_repost(tmp_path):
    # Pre-horizon sample at 98.0 with pending=1 must only integrate from start=100.0.
    samples = [
        dict(t=98.0, flare_requests_admitted_total=2, flare_pending_requests=1),
        dict(t=105.0, flare_requests_admitted_total=2, flare_pending_requests=2),
        dict(t=109.0, flare_requests_admitted_total=3, flare_pending_requests=0),
    ]
    returns = [dict(primed=True, start=100.0, events=[[110.5, 1, True]])]
    res = analysis.admission(samples, 100.0, 110.0, returns)
    # 1*(105-100) + 2*(109-105) = 13.0, not 15.0; post-horizon first token is ignored.
    assert res["waiting_seconds"] == pytest.approx(13.0)
    assert res["before_admission"] == pytest.approx(9.0)
    assert "after_admission" not in res
    # Missing pending gauge at any sample (including interior or final) omits waiting_seconds.
    no_pending = [
        dict(t=99.0, flare_requests_admitted_total=2, flare_pending_requests=1),
        dict(t=102.0, flare_requests_admitted_total=2),
        dict(t=105.0, flare_requests_admitted_total=3, flare_pending_requests=0),
    ]
    assert "waiting_seconds" not in analysis.admission(no_pending, 100.0, 110.0, returns)
    missing_final_pending = [
        dict(t=99.0, flare_requests_admitted_total=2, flare_pending_requests=1),
        dict(t=105.0, flare_requests_admitted_total=3),
    ]
    assert "waiting_seconds" not in analysis.admission(missing_final_pending, 100.0, 110.0, returns)
    # Missing pre-start sample returns empty dict.
    late_start = [
        dict(t=101.0, flare_requests_admitted_total=2, flare_pending_requests=1),
        dict(t=105.0, flare_requests_admitted_total=3, flare_pending_requests=0),
    ]
    assert analysis.admission(late_start, 100.0, 110.0, returns) == {}
    # A background repost after the return post suppresses unambiguous per-return attribution.
    write_cell(tmp_path / "repost", "single-1-1", {"1-single-0": (2.0, "valid")}, [steady()])
    cell_path = tmp_path / "repost" / "single-1-1.jsonl"
    rows = [json.loads(line) for line in cell_path.read_text().splitlines()]
    rows.append(dict(kind="background", key=0, start=100.5, end=110.0, done=False, cut=True,
                     events=[[101.0, 1, True]]))
    cell_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    cell_path.with_suffix(".phases").write_text("".join(json.dumps(s) + "\n" for s in samples))
    _, cell = analysis.summarize_cell(cell_path)
    assert "before_admission" not in cell
    # Another agent's priming request after the return post also suppresses per-return attribution.
    write_cell(tmp_path / "closed-prime", "closed-1-1", {"1-closed-0-0-0": (2.0, "valid")}, [steady()])
    prime_path = tmp_path / "closed-prime" / "closed-1-1.jsonl"
    rows = [json.loads(line) for line in prime_path.read_text().splitlines()]
    rows.append(dict(kind="prime", key="1-closed-1-0", start=100.5, end=102.0, complete=102.0,
                     done=True, cut=False, valid=True, events=[[102.0, 3, True]]))
    prime_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    prime_path.with_suffix(".phases").write_text("".join(json.dumps(s) + "\n" for s in samples))
    _, cell = analysis.summarize_cell(prime_path)
    assert "before_admission" not in cell
    # A background repost posted before the return that had not yet delivered a token by
    # post_time could still be waiting for admission and suppresses per-return attribution.
    write_cell(tmp_path / "pending-before", "single-1-1", {"1-single-0": (2.0, "valid")}, [steady()])
    pending_path = tmp_path / "pending-before" / "single-1-1.jsonl"
    rows = [json.loads(line) for line in pending_path.read_text().splitlines()]
    rows.append(dict(kind="background", key=0, start=99.9, end=110.0, done=False, cut=True,
                     events=[[100.5, 1, True]]))
    pending_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    pending_path.with_suffix(".phases").write_text("".join(json.dumps(s) + "\n" for s in samples))
    _, cell = analysis.summarize_cell(pending_path)
    assert "before_admission" not in cell
    # Duplicate workload/repeat keys (e.g. single-1-1 and single-1-01) are rejected.
    dup_dir = tmp_path / "dup-repeat"
    write_cell(dup_dir, "single-1-1", {"1-single-0": (2.0, "valid")}, [steady()])
    write_cell(dup_dir, "single-1-01", {"1-single-0": (2.0, "valid")}, [steady()])
    with pytest.raises(ValueError, match="Duplicate repeat"):
        analysis.read_visits([dup_dir])
    # Mislabeled filename vs recorded window metadata is rejected.
    write_cell(tmp_path / "mislabeled", "single-1-1", {"1-single-0": (2.0, "valid")}, [steady()])
    bad_path = tmp_path / "mislabeled" / "single-1-1.jsonl"
    rows = [json.loads(line) for line in bad_path.read_text().splitlines()]
    rows[0].update(key="single", rep=2, decoders=1)
    bad_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="disagrees with recorded rep"):
        analysis.summarize_cell(bad_path)


def test_benchmark_rejects_nonfinite_durations_early_full_exit_and_surfaces_http_errors(corpus, tmp_path, capsys):
    for flag, bad in (("--horizon", "nan"), ("--horizon", "inf"),
                      ("--sample-interval", "nan"), ("--tool-delay", "inf")):
        with pytest.raises(SystemExit):
            benchmark.parse_arguments([
                "--corpus", str(corpus), "--rep", "1", "--pattern", "cold", "--decoders", "0", flag, bad
            ])
    with pytest.raises(SystemExit):
        benchmark.parse_arguments([
            "--corpus", str(corpus), "--rep", "1", "--pattern", "full", "--slots", "0", "--decoders", "0"
        ])
    # Full pattern rejects incumbents that finish during warmup before the horizon starts.
    with pytest.raises(RuntimeError, match="Background cohort ended before the full-slot observation horizon started"):
        visit(Service(slots=2), corpus, tmp_path / "early-full", capsys, "full", 2,
              "--slots", "2", "--horizon", "1.0", "--incumbent-tokens", "10")

    # HTTP error on lane 1 during multi-worker warmup surfaces immediately even while lane 0 stays silent.
    release_lane0 = threading.Event()

    class MixedWarmupHandler(BaseHTTPRequestHandler):
        def log_message(self, *arguments):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "Task 0/" in body["messages"][0]["content"]:
                release_lane0.wait(10.0)
                self.send_response(200)
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"unknown model")

    server = ThreadingHTTPServer(("127.0.0.1", 0), MixedWarmupHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    started = time.monotonic()
    try:
        with pytest.raises(RuntimeError, match="404"):
            args = benchmark.parse_arguments([
                "--corpus", str(corpus), "--port", str(port), "--rep", "1",
                "--pattern", "closed", "--decoders", "2", "--horizon", "1.0",
            ])
            benchmark.run(args)
    finally:
        release_lane0.set()
        server.shutdown()
    assert time.monotonic() - started < 2.0
