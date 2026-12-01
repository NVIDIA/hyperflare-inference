# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare visits from benchmark_ready_prefill.py.

Every measure is taken over the fixed horizon each client file records, so it does
not depend on when the measured requests finish. Every attempted step is counted:
latency uses valid steps only, and invalid and unfinished steps are reported beside it.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

# Metrics whose range across repeated baseline visits is the margin of the gate's criteria.
SPREAD_METRICS = ("valid_per_min", "complete_p95", "ttft_p95", "invalid", "incumbent_tokens",
                  "gap_p95", "gap_p99", "longest_gap", "finish", "step_cost")


def percentile(values, fraction):
    if values:
        return sorted(values)[math.ceil(len(values) * fraction) - 1]
    return None


# One delivery reaches the client as several events within a fraction of a
# millisecond; generation rounds are at least several milliseconds apart.
BURST_SECONDS = 0.002


def deliveries(events):
    """Start times of a stream's visible deliveries.

    Visible events less than 2 ms after the preceding visible event belong to the
    same delivery, so the gaps between deliveries are round intervals.
    """
    times, last = [], None
    for time, _, published in events:
        if published:
            if last is None or time - last >= BURST_SECONDS:
                times.append(time)
            last = time
    return times


def incumbent_gaps(rows, armed, start, end):
    """Visible gaps of the background streams inside the horizon, and before it.

    A gap is the time between two deliveries of one request, clipped to the
    horizon. For a continuing resubmitted lane, the in-horizon wait from repost
    to the first visible delivery is also counted. A request silent until
    horizon cutoff or normal completion contributes its final silence once: as
    the clipped gap of the pair of deliveries that crosses the end, or else as
    the time since its last delivery before that stop, or since the later of
    its post and the horizon's start when it delivered nothing by then.
    """
    inside, before = [], []
    lanes = defaultdict(list)
    for idx, row in enumerate(rows):
        lane_key = ("key", row["key"]) if "key" in row else ("row", idx)
        lanes[lane_key].append(row)
    for lane_rows in lanes.values():
        lane_rows.sort(key=lambda r: r["start"])
        for turn, row in enumerate(lane_rows):
            visible = deliveries(row["events"])
            crossed = False
            if turn > 0 and visible:
                repost = row["start"]
                first = visible[0]
                if first > start and repost < end:
                    gap = min(first, end) - max(repost, start)
                    if gap > 0:
                        inside.append(gap)
                if repost < end < first:
                    crossed = True
            for a, b in zip(visible, visible[1:]):
                if b > start and a < end:
                    inside.append(min(b, end) - max(a, start))
                elif armed <= a and b <= start:
                    before.append(b - a)
            crossed = crossed or any(a < end < b for a, b in zip(visible, visible[1:]))
            terminal = end if row.get("cut") else (
                row["complete"] if row.get("complete") is not None else row.get("end")
            )
            if terminal is not None and row["start"] < end and not crossed:
                stop = min(terminal, end)
                last = max([time for time in visible if time <= stop], default=row["start"])
                if stop > start and stop - max(last, start) > 0:
                    inside.append(stop - max(last, start))
    return inside, before


def read_samples(path):
    if not path.exists():
        return []
    with path.open() as samples:
        return [json.loads(line) for line in samples]


def admission(samples, start, end, returns, *, unambiguous_arrival=True):
    """Process-wide admission measures from the sampled counters of one horizon."""
    pre_all = [s for s in samples if s["t"] <= start]
    in_all = [s for s in samples if start < s["t"] <= end]
    if not pre_all or not in_all:
        return {}
    raw_window = [pre_all[-1], *in_all]
    if ("flare_requests_admitted_total" not in raw_window[0]
            or "flare_requests_admitted_total" not in raw_window[-1]):
        return {}
    seconds = raw_window[-1]["t"] - start
    admitted = (raw_window[-1]["flare_requests_admitted_total"]
                - raw_window[0]["flare_requests_admitted_total"])
    result = dict(admitted=admitted, sampled_seconds=seconds)
    if all("flare_pending_requests" in s for s in raw_window):
        # Requests waiting for a slot, integrated over the horizon: each sample holds to the next.
        result["waiting_seconds"] = sum(
            a["flare_pending_requests"] * max(0.0, min(b["t"], end) - max(a["t"], start))
            for a, b in zip(raw_window, raw_window[1:])
        )
    if "flare_preemptions_total" in raw_window[0] and "flare_preemptions_total" in raw_window[-1]:
        result["preemptions"] = raw_window[-1]["flare_preemptions_total"] - raw_window[0]["flare_preemptions_total"]
    posted = [row for row in returns if row.get("primed")]
    if unambiguous_arrival and len(posted) == 1:
        # With one measured request and no other arrival, its admission is the first
        # increment of the admission counter after it is posted within the horizon.
        row = posted[0]
        earlier = [s for s in samples if s["t"] <= row["start"] and "flare_requests_admitted_total" in s]
        later = [s for s in samples if row["start"] < s["t"] <= end and earlier
                 and s.get("flare_requests_admitted_total", 0) > earlier[-1]["flare_requests_admitted_total"]]
        first = next((time for time, n, _ in row["events"] if n and time <= end), None)
        if later:
            # The counter is sampled, so the first sample that shows the admission can
            # follow the request's first token; admission cannot.
            admitted_at = later[0]["t"] if first is None else min(later[0]["t"], first)
            result["before_admission"] = admitted_at - row["start"]
            if first is not None:
                result["after_admission"] = first - admitted_at
    return result


def summarize_cell(path):
    pattern, repeat, decoders = path.stem.split("-")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    windows = [row for row in rows if row["kind"] == "window"]
    if len(windows) != 1:
        raise ValueError(f"{path} does not record one fixed observation horizon")
    window = windows[0]
    if "rep" in window and str(window["rep"]) != repeat:
        raise ValueError(f"{path} filename repeat {repeat} disagrees with recorded rep {window['rep']}")
    if "decoders" in window and int(window["decoders"]) != int(decoders):
        raise ValueError(f"{path} filename decoders {decoders} disagrees with recorded decoders {window['decoders']}")
    if "rep" in window and window.get("key") != pattern:
        raise ValueError(f"{path} filename pattern {pattern} disagrees with recorded pattern {window.get('key')}")
    armed, start, end = (window[name] for name in ("armed", "start", "end"))
    # A request posted after the horizon ended was never in flight in it.
    returns = [row for row in rows if row["kind"] == "return" and row.get("start", start) <= end]
    background = [row for row in rows if row["kind"] == "background"]
    if len({row["key"] for row in background}) != int(decoders):
        raise ValueError(f"{path} has an incomplete background cohort")
    expected_agents = window.get("agents")
    if expected_agents is not None:
        expected_agents = int(expected_agents)
        if expected_agents < 1:
            raise ValueError(f"{path} has invalid recorded agents count: {expected_agents}")
    if pattern == "cold":
        return_keys = {row["key"] for row in returns}
        if expected_agents is not None:
            expected_keys = {f"{repeat}-cold-{i}" for i in range(expected_agents)}
            if len(returns) != expected_agents or return_keys != expected_keys:
                raise ValueError(
                    f"{path} has an incomplete cold prompt cohort: {len(returns)} of {expected_agents}"
                )
        elif returns:
            expected_keys = {f"{repeat}-cold-{i}" for i in range(len(returns))}
            if len(returns) != len(return_keys) or return_keys != expected_keys:
                raise ValueError(
                    f"{path} has non-contiguous cold prompt keys: expected {repeat}-cold-0..{len(returns) - 1}"
                )
    # One rule for every visit: a step still in flight when the recorded horizon
    # ends is unfinished, whether the benchmark cut its stream or its last bytes
    # arrived just after. `end` is taken when the stream has been read to its end.
    # Every other step that is not a valid call is invalid, including a session
    # whose priming call was invalid.
    late = lambda row: row.get("cut") or (row.get("end") is not None and row["end"] > end)
    posted = [row for row in returns if row.get("primed")]
    valid = [row for row in posted if row["valid"] and not late(row)]
    unfinished = [row for row in posted if late(row)]
    # A closed-loop session posts no tool result after an invalid priming call, so
    # that call is its one attempted step. An open session records the same case as
    # an unprimed return row.
    posted_keys = {row["key"] for row in returns}
    lost_sessions = sum(not row["valid"] and not late(row) and row["key"] not in posted_keys
                        for row in rows if row["kind"] == "prime")
    sessions, complete, ttft, step_tokens = {}, [], [], []
    for row in valid:
        usage = row["usage"]
        cached = usage["prompt_tokens_details"]["cached_tokens"]
        match = (repeat, row["key"], cached, usage["prompt_tokens"] - cached, usage["completion_tokens"])
        step_tokens.append(match[2:])
        first = next(time for time, n, _ in row["events"] if n) - row["start"]
        sessions[match] = row["complete"] - row["start"]
        complete.append(row["complete"] - row["start"])
        ttft.append(first)
    gaps, before = incumbent_gaps(background, armed, start, end)
    cadence = median(before) if before else None
    tokens = sum(n for row in background for time, n, _ in row["events"] if start <= time <= end)
    # Seconds of background output the horizon lost against the rate just before it.
    earlier = sum(n for row in background for time, n, _ in row["events"] if armed <= time < start)
    lost = (end - start) - tokens * (start - armed) / earlier if earlier else None
    cell = dict(repeat=repeat, seconds=end - start, agents=expected_agents,
                attempted=len(returns) + lost_sessions, valid=len(valid),
                unfinished=len(unfinished),
                invalid=len(returns) + lost_sessions - len(valid) - len(unfinished),
                sessions=sessions, complete=complete, ttft=ttft, step_tokens=step_tokens,
                keys={row["key"]: row["complete"] - row["start"] for row in valid},
                incumbent_tokens=tokens, lost_seconds=lost, gaps=gaps, cadence=cadence,
                long_gaps=sum(gap > 2 * cadence for gap in gaps) if cadence else None,
                # Time from the first post until every measured request had finished.
                finish=max(row["complete"] for row in valid) - start if valid and len(valid) == len(returns) else None)
    def already_admitted_before(row, post_time):
        if row.get("start") is None or row["start"] > post_time:
            return False
        if row.get("end") is not None and row["end"] <= post_time:
            return True
        return any(time <= post_time for time, n, _ in row.get("events", ()) if n)

    unambiguous_arrival = (
        len(posted) == 1
        and all(already_admitted_before(row, posted[0]["start"]) for row in background)
        and all(
            already_admitted_before(row, posted[0]["start"])
            for row in rows
            if row["kind"] == "prime" and (row.get("start") is None or row["start"] <= end)
        )
    )
    cell.update(
        admission(
            read_samples(path.with_suffix(".phases")),
            start,
            end,
            returns,
            unambiguous_arrival=unambiguous_arrival,
        )
    )
    return (pattern, int(decoders)), cell


def read_visits(paths):
    visits = []
    for path in paths:
        visit = defaultdict(list)
        seen_repeats = defaultdict(set)
        for cell in sorted(path.glob("*.jsonl")):
            key, row = summarize_cell(cell)
            if row["repeat"] in seen_repeats[key]:
                raise ValueError(f"Duplicate repeat {row['repeat']} for workload {key} in {path}")
            seen_repeats[key].add(row["repeat"])
            visit[key].append(row)
        if not visit:
            raise ValueError(f"No cells in {path}")
        visits.append(visit)
    return visits


def summarize(cells):
    """Measures of one workload over the cells of one or more visits."""
    complete = [value for cell in cells for value in cell["complete"]]
    ttft = [value for cell in cells for value in cell["ttft"]]
    gaps = [gap for cell in cells for gap in cell["gaps"]]
    seconds = sum(cell["seconds"] for cell in cells)
    total = lambda name: sum(cell[name] for cell in cells)
    # Tokens of the valid steps as the service reported them: restored from cache,
    # prefilled, and generated.
    counts = list(zip(*(step for cell in cells for step in cell["step_tokens"]))) or [[], [], []]
    summary = dict(attempted=total("attempted"), valid=total("valid"), invalid=total("invalid"),
                   unfinished=total("unfinished"), failed=total("invalid") + total("unfinished"),
                   valid_per_min=60 * total("valid") / seconds,
                   cached_tokens_p50=percentile(counts[0], .5), prefill_tokens_p50=percentile(counts[1], .5),
                   generated_tokens_p50=percentile(counts[2], .5),
                   complete_p50=percentile(complete, .5), complete_p95=percentile(complete, .95),
                   ttft_p50=percentile(ttft, .5), ttft_p95=percentile(ttft, .95),
                   incumbent_tokens=total("incumbent_tokens"), incumbent_tokens_per_s=total("incumbent_tokens") / seconds,
                   gap_p95=percentile(gaps, .95), gap_p99=percentile(gaps, .99), longest_gap=max(gaps, default=None),
                   long_gaps=sum(cell["long_gaps"] or 0 for cell in cells),
                   # Background output lost per valid step: the cost of a step to the
                   # streams beside it, which does not grow when more steps complete.
                   step_cost=sum(cell["lost_seconds"] for cell in cells) / total("valid")
                   if total("valid") and all(cell["lost_seconds"] is not None for cell in cells) else None,
                   finish=max((cell["finish"] for cell in cells if cell["finish"] is not None), default=None)
                   if all(cell["finish"] is not None for cell in cells) else None)
    sampled = [cell for cell in cells if "admitted" in cell]
    if sampled:
        admitted = sum(cell["admitted"] for cell in sampled)
        # Mean wait for a slot by Little's law: time-averaged waiting requests over
        # the admission rate, both process-wide.
        summary["admitted"] = admitted
        if all("waiting_seconds" in cell for cell in sampled):
            summary["mean_admission_wait"] = (
                sum(cell["waiting_seconds"] for cell in sampled) / admitted if admitted else None
            )
        if len(sampled) == len(cells) and all("preemptions" in cell for cell in cells):
            summary["preemptions"] = sum(cell["preemptions"] for cell in cells)
        for name in ("before_admission", "after_admission"):
            values = [cell[name] for cell in sampled if name in cell]
            if values:
                summary[name] = values
    return summary


def spread(visits, key):
    """Largest difference of each metric between repeated visits of one policy."""
    summaries = [summarize(visit[key]) for visit in visits]
    result = {}
    for name in SPREAD_METRICS:
        values = [summary[name] for summary in summaries if summary[name] is not None]
        result[name] = max(values) - min(values) if len(values) > 1 else None
    return result


def gate(key, baseline, variant, noise):
    """Pass criteria of one variant visit against its paired baseline visit.

    `noise` is the range of each measure across the baseline visits; a criterion
    that needs it is undecided without repeated baseline visits. Absent workloads give no entry.

    The token and gap limits apply to workloads whose measured requests are a fixed
    amount of work. In a closed loop a faster policy completes more steps, and each
    step takes the same output from the background streams under every policy, so
    the loop is judged by its steps and by the background cost of one step.
    """
    pattern, decoders = key
    stock, other = summarize(baseline), summarize(variant)
    checks = {}
    known = lambda *values: all(value is not None for value in values)
    if pattern == "closed" and stock["valid"] and not other["valid"]:
        # A visit that completes no call has no completion time to compare, and it
        # has not improved on a baseline that completed one, whatever the spread.
        checks["closed_loop_improves"] = False
    elif pattern == "closed" and known(noise["valid_per_min"], noise["complete_p95"],
                                      stock["complete_p95"], other["complete_p95"]):
        checks["closed_loop_improves"] = (
            other["valid_per_min"] - stock["valid_per_min"] > noise["valid_per_min"]
            and stock["complete_p95"] - other["complete_p95"] > noise["complete_p95"])
    if pattern == "closed" and known(noise["step_cost"], stock["step_cost"], other["step_cost"]):
        checks["step_cost_holds"] = other["step_cost"] <= stock["step_cost"] + noise["step_cost"]
    if decoders and pattern != "closed":
        checks["incumbent_tokens_hold"] = other["incumbent_tokens"] >= 0.95 * stock["incumbent_tokens"]
        if known(stock["gap_p95"], other["gap_p95"], stock["gap_p99"], other["gap_p99"]):
            checks["incumbent_gaps_hold"] = (other["gap_p95"] <= 1.10 * stock["gap_p95"]
                                             and other["gap_p99"] <= 1.10 * stock["gap_p99"])
        if known(stock["longest_gap"], other["longest_gap"]):
            checks["longest_stall_holds"] = other["longest_gap"] <= max(stock["longest_gap"] + 0.1,
                                                                       1.25 * stock["longest_gap"])
    if pattern not in ("closed", "cold"):
        # A fixed set of measured requests must finish as many valid calls as the
        # baseline; the limits above say nothing about a request that never finished.
        checks["returns_complete"] = other["valid"] >= stock["valid"]
    if pattern == "sustained":
        by_repeat = lambda cells: {cell["repeat"]: cell["keys"].get(f"{cell['repeat']}-sustained-0") for cell in cells}
        base_long, var_long = by_repeat(baseline), by_repeat(variant)
        repeats = sorted(base_long.keys() | var_long.keys())
        checks["long_return_completes"] = (
            bool(repeats)
            and base_long.keys() == var_long.keys()
            and known(*(base_long[r] for r in repeats), *(var_long[r] for r in repeats))
            and all(var_long[r] <= 2 * base_long[r] for r in repeats)
        )
    if pattern == "cold" and known(stock["finish"]):
        checks["cold_prompts_hold"] = (
            known(other["finish"])
            and other["attempted"] == stock["attempted"]
            and other["valid"] == stock["valid"]
            and other["finish"] <= 1.02 * stock["finish"]
        )
    if known(noise["invalid"]):
        # Unfinished steps are those in flight when the horizon ends, at most one for
        # each concurrent session, so they are reported and not limited.
        checks["invalid_steps_hold"] = other["invalid"] <= stock["invalid"] + noise["invalid"]
    return checks


def compare(baselines, variants):
    if variants and len(baselines) != len(variants):
        raise ValueError("Pair each baseline visit with one experimental visit")
    keys = set(baselines[0])
    if any(set(v) != keys for v in baselines + variants):
        raise ValueError("The visits cover different workloads")
    results = []
    for key in sorted(keys):
        expected_horizons = {cell["repeat"]: cell["seconds"] for cell in baselines[0][key]}
        expected_agents = (
            {cell["repeat"]: cell.get("agents") for cell in baselines[0][key]}
            if key[0] in ("cold", "closed")
            else None
        )
        expected_cold_counts = (
            {cell["repeat"]: cell["attempted"] for cell in baselines[0][key]}
            if key[0] == "cold"
            else None
        )
        for visit in baselines[1:] + variants:
            visit_horizons = {cell["repeat"]: cell["seconds"] for cell in visit[key]}
            if visit_horizons.keys() != expected_horizons.keys():
                raise ValueError(f"Different repeat numbers for workload {key}")
            for repeat, seconds in expected_horizons.items():
                if abs(visit_horizons[repeat] - seconds) > 1e-3:
                    raise ValueError(
                        f"Different observation horizons for workload {key} repeat {repeat}: "
                        f"{seconds:.3f}s vs {visit_horizons[repeat]:.3f}s"
                    )
            if expected_agents is not None:
                visit_agents = {cell["repeat"]: cell.get("agents") for cell in visit[key]}
                for repeat, count in expected_agents.items():
                    if visit_agents[repeat] != count:
                        raise ValueError(
                            f"Different agent counts for workload {key} repeat {repeat}: "
                            f"{count} vs {visit_agents[repeat]}"
                        )
            if expected_cold_counts is not None:
                visit_counts = {cell["repeat"]: cell["attempted"] for cell in visit[key]}
                for repeat, count in expected_cold_counts.items():
                    if visit_counts[repeat] != count:
                        raise ValueError(
                            f"Different cold prompt counts for workload {key} repeat {repeat}: "
                            f"{count} vs {visit_counts[repeat]}"
                        )
        pool = lambda visits: [cell for visit in visits for cell in visit[key]]
        noise = spread(baselines, key)
        row = dict(pattern=key[0], decoders=key[1], baseline=summarize(pool(baselines)), baseline_spread=noise)
        if variants:
            row["variant"] = summarize(pool(variants))
            paired = [[], []]
            for baseline, variant in zip(baselines, variants):
                observations = [{k: v for c in visit[key] for k, v in c["sessions"].items()}
                                for visit in (baseline, variant)]
                for match in observations[0].keys() & observations[1].keys():
                    for i in (0, 1):
                        paired[i].append(observations[i][match])
            row.update(matched=len(paired[0]), matched_p95=[percentile(x, .95) for x in paired],
                       # One entry per visit order; a criterion holds only if it holds in each.
                       gate=[gate(key, baseline[key], variant[key], noise)
                             for baseline, variant in zip(baselines, variants)])
        results.append(row)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", nargs="+", type=Path, required=True,
                        help="baseline visits; two or more also give their range, the margin of the gate")
    parser.add_argument("--variant", nargs="+", type=Path, help="one experimental visit per baseline visit")
    args = parser.parse_args()
    print(json.dumps(compare(read_visits(args.baseline), read_visits(args.variant or [])), indent=2))
