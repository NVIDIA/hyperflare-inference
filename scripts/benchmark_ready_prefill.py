# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay tool-calling sessions on a local Flare benchmark port.

Every pattern observes a fixed horizon that starts when the first measured request
is posted. Background streams run to the end of that horizon in every visit, and a
measured request still in flight there is cut and recorded as unfinished.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.client
import json
from itertools import count
import math
from pathlib import Path
import socket
import threading
import time
from urllib.request import urlopen

clock = time.monotonic
OPEN_SESSIONS = {"single": 1, "burst": 5, "paired": 5, "sustained": 13, "full": 1}
PATTERNS = (*OPEN_SESSIONS, "closed", "cold")


def load_sources(directory):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError(f"Corpus path is not a directory: {directory}")
    manifest_path = directory / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        sources = []
        for entry in manifest["files"]:
            if entry["group"] != "coding":
                continue
            data = (directory / entry["fixture"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                raise ValueError(f"Corpus digest mismatch for {entry['fixture']}")
            sources.append(data.decode("utf-8"))
        if len(sources) < 2:
            raise ValueError("Corpus manifest must list at least two coding files")
        return sources
    paths = sorted(path for path in directory.iterdir() if path.is_file() and not path.name.startswith("."))
    if len(paths) < 2:
        raise ValueError(f"Corpus directory must contain at least two non-hidden source files: {directory}")
    sources = []
    for path in paths:
        try:
            text = path.read_bytes().decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"Corpus file is not valid UTF-8: {path}") from exc
        if not text:
            raise ValueError(f"Corpus file is empty: {path}")
        sources.append(text)
    return sources


def tool(name, key, description):
    parameters = dict(type="object", properties={key: dict(type="string")},
                      required=[key], additionalProperties=False)
    return dict(type="function", function=dict(name=name, description=description, parameters=parameters))


TOOLS = [tool("read", "file", "Read the requested file"),
         tool("record", "id", "Record the selected identifier")]


class Cutoff:
    """Ends every registered stream at the horizon by shutting its socket down."""

    def __init__(self):
        self.fired = threading.Event()
        self._lock = threading.Lock()
        self._sockets = set()

    def register(self, connection):
        """Registers the socket itself: the connection drops its reference once a
        response that closes the connection has been received."""
        with self._lock:
            self._sockets.add(connection)
        if self.fired.is_set():
            self._shutdown(connection)

    def unregister(self, connection):
        with self._lock:
            self._sockets.discard(connection)

    @staticmethod
    def _shutdown(connection):
        try:
            connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def fire(self):
        self.fired.set()
        with self._lock:
            sockets = list(self._sockets)
        for connection in sockets:
            self._shutdown(connection)

    def wait_until(self, deadline):
        """Sleeps to `deadline` unless the cutoff fires first; true if it fired."""
        return self.fired.wait(max(0.0, deadline - clock()))


def stream(port, body, signal=None, cutoff=None):
    """Posts one streamed chat completion and records each event's arrival time.

    A stream that the cutoff ends is returned with `cut` set and whatever arrived.
    """
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    started = clock()
    events, calls, reasoning, content = [], {}, [], []
    finish = usage = completed = None
    done = cut = False
    connection = None
    try:
        client.connect()
        connection = client.sock
        if cutoff:
            cutoff.register(connection)
        client.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        response = client.getresponse()
        if response.status != 200:
            raise RuntimeError((response.status, response.read()[:1000]))
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                now = clock()
                delta = choice.get("delta") or {}
                reasoning.append(delta.get("reasoning_content") or "")
                content.append(delta.get("content") or "")
                fragments = delta.get("tool_calls") or []
                for fragment in fragments:
                    call = calls.setdefault(fragment.get("index", 0), dict(id="", type="function", function=dict(name="", arguments="")))
                    call["id"] += fragment.get("id") or ""
                    for field in ("name", "arguments"):
                        call["function"][field] += (fragment.get("function") or {}).get(field) or ""
                visible = bool(reasoning[-1] or content[-1] or fragments)
                events.append((now, len(choice.get("token_ids") or []), visible))
                if signal and visible:
                    signal.set()
                if choice.get("finish_reason"):
                    finish = choice["finish_reason"]
                    completed = now
        cut = bool(cutoff and cutoff.fired.is_set() and not done)
    except (OSError, http.client.HTTPException, ValueError):
        # A socket shut down at the horizon ends the read with an error or a torn line.
        if not (cutoff and cutoff.fired.is_set()):
            raise
        cut = True
    finally:
        if cutoff and connection is not None:
            cutoff.unregister(connection)
        client.close()
    return dict(start=started, end=clock(), complete=completed, done=done, cut=cut, events=events,
                usage=usage, finish=finish, message=dict(role="assistant", tool_calls=list(calls.values()),
                content="".join(content), reasoning_content="".join(reasoning)))


def request_body(messages, seed, thinking, budget, model="DeepSeek-V4.1-Flash"):
    return dict(model=model, messages=messages, stream=True, seed=seed,
                stream_options=dict(include_usage=True), return_token_ids=True, max_tokens=budget,
                chat_template_kwargs=dict(enable_thinking=thinking))


def valid_call(row, name, args):
    calls = row["message"]["tool_calls"]
    try:
        valid = (row["done"] and row["finish"] == "tool_calls" and len(calls) == 1
                 and calls[0]["id"] and calls[0]["function"]["name"] == name
                 and json.loads(calls[0]["function"]["arguments"]) == args)
    except ValueError:
        valid = False
    return bool(valid and row["usage"] and sum(n for _, n, _ in row["events"]) == row["usage"]["completion_tokens"])


def fixture(source, key, long_append, thinking):
    file = f"task-{key}.rs"
    ticket = hashlib.sha256(file.encode()).hexdigest()[:10]
    messages = [dict(role="user", content=f"Assignment {key}. Call read with file {file}. "
                     "Then use the ticket on the last line of its response to call record. "
                     "Only submit the ticket whose arithmetic is correct.\nReference code:\n"+source[0])]
    text = ("\n".join(source)*4 if long_append else source[1][:600]) + "\n"
    if thinking:
        text += f"Candidate wrong-{ticket}: 337 * 29 = 9743. Candidate {ticket}: 337 * 29 = 9773.\n"
    else:
        text += f"Ticket {ticket}\n"
    return file, ticket, messages, text


def chain_file(key, step):
    return f"task-{key}-{step}.rs"


def excerpt(source, start, chars):
    """`chars` characters of the corpus from offset `start`, wrapping at its end."""
    body = "\n".join(source) + "\n"
    start %= len(body)
    return (body[start:] + body * (chars // len(body) + 1))[:chars]


def chain_prompt(source, key, context_chars=0):
    """The first message of a chained session, with `context_chars` of reference code
    in place of the first corpus file when a context is requested."""
    reference = excerpt(source, 0, context_chars) if context_chars else source[0]
    return (f"Assignment {key}. Call read with file {chain_file(key, 0)}. The last line of each "
            "response either names the next file or gives a ticket. When it names a file, call "
            "read with that file. When it gives a ticket, call record with that ticket.\n"
            "Reference code:\n" + reference)


def chain_result(source, key, step, steps, result_chars=None):
    """The tool result for read call `step` and the call that must follow it.

    Without `result_chars` the result is the first 600 characters of the second
    corpus file. With it, each step returns that many characters from a different
    offset of the corpus.
    """
    text = (source[1][:600] if result_chars is None else excerpt(source, step * result_chars, result_chars)) + "\n"
    if step + 1 < steps:
        following = chain_file(key, step + 1)
        return text + f"Next file: {following}\n", ("read", {"file": following})
    ticket = hashlib.sha256(chain_file(key, step).encode()).hexdigest()[:10]
    return text + f"Ticket {ticket}\n", ("record", {"id": ticket})


class Recorder:
    def __init__(self):
        self._lock = threading.Lock()

    def save(self, kind, key, row):
        with self._lock:
            print(json.dumps(dict(kind=kind, key=key, **row)), flush=True)


def incumbents(pool, args, source, recorder, cutoff):
    """Starts the background streams and returns once each has visible output."""
    changed = threading.Condition()
    visible = [False] * args.decoders
    done = [False] * args.decoders
    errors = []

    def incumbent(lane):
        class VisibleSignal:
            def set(self):
                with changed:
                    if not visible[lane]:
                        visible[lane] = True
                        changed.notify_all()

        signal = VisibleSignal()
        try:
            for turn in count():
                if cutoff.fired.is_set():
                    return
                prompt = (f"Task {lane}/{turn}. Explain this Rust code line by line, "
                          "then write a comprehensive test suite.\n" + source[1])
                payload = request_body([dict(role="user", content=prompt)], lane + turn, True, args.incumbent_tokens,
                                       model=args.model)
                recorder.save("background", lane, stream(args.port, payload, signal, cutoff))
                if not args.resubmit:
                    return
        except BaseException as exc:
            with changed:
                errors.append(exc)
            raise
        finally:
            with changed:
                done[lane] = True
                changed.notify_all()

    jobs = [pool.submit(incumbent, lane) for lane in range(args.decoders)]
    deadline = clock() + 120.0
    with changed:
        while True:
            if errors:
                raise errors[0]
            for lane in range(args.decoders):
                if done[lane] and not visible[lane]:
                    raise RuntimeError("Background stream ended before reaching visible delivery")
            if all(visible):
                break
            remaining = deadline - clock()
            if remaining <= 0.0:
                raise RuntimeError("Background cohort did not reach visible delivery")
            changed.wait(remaining)
    return jobs


def observe(args, recorder, cutoff, armed, measured, background=()):
    """Records the window, runs `measured` at its start, and ends every stream at its end."""
    time.sleep(2 if args.decoders else 0)
    if args.pattern == "full" and any(job.done() for job in background):
        for job in background:
            if job.done():
                job.result()
        raise RuntimeError("Background cohort ended before the full-slot observation horizon started")
    start = clock()
    window = dict(armed=armed, start=start, end=start + args.horizon,
                  decoders=args.decoders, rep=args.rep)
    if args.pattern in ("cold", "closed"):
        window["agents"] = args.agents
    recorder.save("window", args.pattern, window)
    # The horizon ends on its own clock. A workload that spaces its posts stops
    # posting when it ends, and does not delay it.
    deadline = threading.Thread(target=lambda: (cutoff.wait_until(start + args.horizon), cutoff.fire()))
    deadline.start()
    jobs = measured(start)
    deadline.join()
    for job in jobs:
        job.result()


def run_open(args, source, recorder):
    """Primes two-call sessions, then posts their tool results beside the background streams."""
    cases = []
    for i in range(OPEN_SESSIONS[args.pattern]):
        key = f"{args.rep}-{args.pattern}-{i}"
        paired = args.pattern == "paired"
        thinking = not paired and (args.rep + i) % 2 == 1
        file, ticket, messages, text = fixture(source, "12-single-0" if paired else key, args.pattern == "sustained" and i == 0, thinking)
        salt = f"{args.decoders:02d}-{args.rep:02d}"
        if paired:
            salt += f"-{i:02d}"
        messages[0]["content"] = f"Session {salt}. " + messages[0]["content"]
        payload = request_body(messages, 112 if paired else 100 + args.rep + i, thinking, 2048, model=args.model)
        payload["tools"] = TOOLS
        first = stream(args.port, payload)
        valid = valid_call(first, "read", {"file": file})
        recorder.save("prime", key, dict(**first, valid=valid))
        if valid:
            msg = first["message"]
            messages.extend([msg, dict(role="tool", tool_call_id=msg["tool_calls"][0]["id"], content=text)])
        cases.append((key, payload, ticket, valid))

    cutoff = Cutoff()
    with ThreadPoolExecutor(max_workers=args.decoders + len(cases)) as pool:
        def returned(case):
            key, payload, ticket, primed = case
            if not primed:
                # The session cannot return a tool result, and still counts as an attempt.
                recorder.save("return", key, dict(valid=False, primed=False))
                return
            reply = stream(args.port, payload, cutoff=cutoff)
            recorder.save("return", key, dict(**reply, primed=True,
                                              valid=valid_call(reply, "record", {"id": ticket})))

        def measured(_start):
            jobs = []
            for index, case in enumerate(cases):
                if index and args.pattern == "sustained" and cutoff.wait_until(clock() + 0.25):
                    break
                jobs.append(pool.submit(returned, case))
            return jobs

        try:
            background = incumbents(pool, args, source, recorder, cutoff)
            observe(args, recorder, cutoff, clock(), measured, background=background)
        finally:
            cutoff.fire()
        for job in background:
            job.result()


def run_closed(args, source, recorder):
    """Runs agents that each post a tool result, wait for the call, wait, and repeat.

    With `--context-chars` every agent's session is primed before the background
    streams start, so the horizon holds returning steps only, and an agent whose
    session ends inside the horizon stops instead of priming another context. A
    primed agent posts its first result when the horizon starts; the tool delay
    separates each later result from the call before it.
    """
    cutoff = Cutoff()

    def prime(index, session, cutoff):
        key = f"{args.rep}-closed-{index}-{session}"
        thinking = (args.rep + index) % 2 == 1
        content = f"Session {args.decoders:02d}-{args.rep:02d}. " + chain_prompt(source, key, args.context_chars)
        payload = request_body([dict(role="user", content=content)], 100 + args.rep + index, thinking, 2048,
                               model=args.model)
        payload["tools"] = TOOLS
        row = stream(args.port, payload, cutoff=cutoff)
        valid = valid_call(row, "read", {"file": chain_file(key, 0)})
        recorder.save("prime", key, dict(**row, valid=valid))
        return key, payload, row, valid

    def agent(index, primed=None):
        for session in count():
            key, payload, row, valid = primed or prime(index, session, cutoff)
            for step in range(args.chain if valid else 0):
                # A primed agent's first result is not delayed, and is still not posted
                # once the horizon has ended.
                if cutoff.wait_until(clock() + (args.tool_delay if step or not primed else 0.0)):
                    return
                text, (name, arguments) = chain_result(source, key, step, args.chain, args.result_chars)
                msg = row["message"]
                payload["messages"].extend([msg, dict(role="tool", tool_call_id=msg["tool_calls"][0]["id"], content=text)])
                row = stream(args.port, payload, cutoff=cutoff)
                valid = valid_call(row, name, arguments)
                recorder.save("return", f"{key}-{step}", dict(**row, primed=True, valid=valid))
                if not valid or name == "record":
                    break
            if primed or cutoff.fired.is_set():
                return

    with ThreadPoolExecutor(max_workers=args.decoders + args.agents) as pool:
        try:
            primed = [None] * args.agents
            if args.context_chars:
                primed = list(pool.map(lambda index: prime(index, 0, None), range(args.agents)))
            background = incumbents(pool, args, source, recorder, cutoff)
            observe(args, recorder, cutoff, clock(),
                    lambda start: [pool.submit(agent, index, primed[index]) for index in range(args.agents)])
        finally:
            cutoff.fire()
        for job in background:
            job.result()


def run_cold(args, source, recorder):
    """Posts uncached prompts together with no other request: one long, the rest short."""
    cutoff = Cutoff()

    def cold(index):
        key = f"{args.rep}-cold-{index}"
        file = f"task-{key}.rs"
        reference = "\n".join(source) * 4 if index == 0 else source[index % len(source)]
        content = (f"Session cold-{args.rep:02d}-{index:02d}. Assignment {key}. "
                   f"Call read with file {file}.\nReference code:\n" + reference)
        payload = request_body([dict(role="user", content=content)], 100 + args.rep + index, False, 2048,
                               model=args.model)
        payload["tools"] = TOOLS
        row = stream(args.port, payload, cutoff=cutoff)
        recorder.save("return", key, dict(**row, primed=True, valid=valid_call(row, "read", {"file": file})))

    with ThreadPoolExecutor(max_workers=args.agents) as pool:
        try:
            observe(args, recorder, cutoff, clock(),
                    lambda start: [pool.submit(cold, index) for index in range(args.agents)])
        finally:
            cutoff.fire()


def run(args):
    source = load_sources(args.corpus)
    recorder = Recorder()
    if args.pattern == "closed":
        run_closed(args, source, recorder)
    elif args.pattern == "cold":
        run_cold(args, source, recorder)
    else:
        run_open(args, source, recorder)


def sample_phases(port, output, finished, interval):
    keys = ("flare_graph_launches_total{", "flare_scheduler_executions_total{",
            "flare_requests_admitted_total", "flare_prefill_tokens_total", "flare_cache_reused_tokens_total",
            "flare_host_cache_hits_total", "flare_requests_completed_total", "flare_requests_cancelled_total",
            "flare_active_requests", "flare_free_request_slots", "flare_retiring_request_slots",
            "flare_pending_requests", "flare_preemptions_total")
    while not finished.is_set():
        with urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as response:
            counters = {}
            for line in response.read().decode().splitlines():
                if line.startswith(keys):
                    key, value = line.split()
                    number = float(value)
                    counters[key] = int(number) if number.is_integer() else number
        print(json.dumps(dict(t=clock(), **counters)), file=output)
        finished.wait(interval)


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True,
                        help="directory with either a manifest.json listing at least two coding files with "
                             "fixture paths and SHA-256 digests, or at least two non-hidden UTF-8 source files")
    parser.add_argument("--model", default="DeepSeek-V4.1-Flash",
                        help="served model name sent in each chat completion request")
    parser.add_argument("--port", type=int, default=18612)
    parser.add_argument("--rep", type=int, required=True)
    parser.add_argument("--slots", type=int, default=32, help="request slots of the served core")
    parser.add_argument("--decoders", type=int, required=True,
                        help="background streams, from 0 to the request slots")
    parser.add_argument("--pattern", choices=PATTERNS, required=True)
    parser.add_argument("--horizon", type=float, default=30.0,
                        help="seconds observed from the first measured request")
    parser.add_argument("--agents", type=int, default=8,
                        help="closed-loop agents, or uncached prompts of the cold pattern")
    parser.add_argument("--chain", type=int, default=8, help="tool results per closed-loop session")
    parser.add_argument("--context-chars", type=int, default=0,
                        help="characters of reference code in each closed-loop session's first message, primed "
                             "before the background streams start; 0 keeps the first corpus file and primes "
                             "inside the horizon")
    parser.add_argument("--result-chars", type=int,
                        help="characters of each closed-loop tool result; the first 600 characters of the "
                             "second corpus file when omitted")
    parser.add_argument("--tool-delay", type=float, default=0.5,
                        help="seconds a closed-loop agent waits before posting a tool result")
    parser.add_argument("--incumbent-tokens", type=int, default=8192,
                        help="output limit of each background request")
    parser.add_argument("--phase-samples", type=Path, help="write sampled admission and graph counters")
    parser.add_argument("--sample-interval", type=float, default=0.01,
                        help="seconds between counter samples")
    args = parser.parse_args(argv)
    if not args.model.strip():
        parser.error("--model must not be blank")
    if args.slots < 1:
        parser.error("--slots must be positive")
    if not 0 <= args.decoders <= args.slots:
        parser.error("--decoders must lie between 0 and --slots")
    if args.pattern == "cold" and args.decoders:
        parser.error("the cold pattern measures prompts with no background stream")
    if args.pattern == "full" and args.decoders != args.slots:
        parser.error("the full pattern needs every request slot occupied: --decoders equal to --slots")
    if not all(math.isfinite(value) for value in (args.horizon, args.sample_interval, args.tool_delay)):
        parser.error("durations must be finite")
    if min(args.horizon, args.sample_interval) <= 0 or args.tool_delay < 0 or min(args.agents, args.chain) < 1:
        parser.error("durations and counts must be positive")
    if args.context_chars < 0 or (args.result_chars is not None and args.result_chars < 1):
        parser.error("--context-chars must not be negative and --result-chars must be positive")
    if args.pattern != "closed" and (args.context_chars or args.result_chars is not None):
        parser.error("--context-chars and --result-chars apply to the closed pattern")
    # A full-slot visit lets the slots turn over by themselves: incumbents end at their
    # output limit and are not resubmitted, so the waiting return is admitted next.
    args.resubmit = args.pattern != "full"
    return args


if __name__ == "__main__":
    args = parse_arguments()
    if args.phase_samples:
        finished = threading.Event()
        with args.phase_samples.open("x") as samples, ThreadPoolExecutor(max_workers=1) as pool:
            observer = pool.submit(sample_phases, args.port, samples, finished, args.sample_interval)
            try:
                run(args)
            finally:
                finished.set()
                observer.result()
    else:
        run(args)
