# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare scheduling objectives over deterministic workload definitions."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

from .model import Graph, Value
from .simulator import run
from .utility import UtilityConfig, UtilityScheduler
from .workloads import catalog, deepseek_flash_tp4_return_catalog, return_workloads, workloads


MEASURED_CATALOGS = {"deepseek-v41-flash-gb202-tp4-return": deepseek_flash_tp4_return_catalog}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cases = workloads()
    returns = return_workloads()
    parser.add_argument("--workload", choices=["all", *cases, *returns], default="all",
                        help="all runs every workload that finishes; a return_beside_N workload is one "
                             "204-token return beside N generations that outlast the horizon")
    parser.add_argument("--decode-values", required=True, help="comma-separated values per emitted token")
    parser.add_argument("--policy", choices=("value", "utility"), default="value")
    parser.add_argument("--token-fairness", type=float)
    parser.add_argument("--delivery-fairness", type=float)
    parser.add_argument("--adaptation-ms", type=float)
    parser.add_argument("--age-price", type=float)
    parser.add_argument("--first-output-age-price", type=float,
                        help="price of waiting for first output beside a decoding request; 0 when omitted")
    parser.add_argument("--rate-history", choices=("exponential", "cumulative", "service"))
    parser.add_argument("--mixed", action="store_true")
    parser.add_argument("--catalog", type=Path, help="JSON array of Graph fields, durations in ms")
    parser.add_argument("--measured-catalog", choices=tuple(MEASURED_CATALOGS),
                        help="graph durations measured on a served core, instead of the synthetic table")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon-ms", type=float, default=10_000)
    parser.add_argument("--output", type=Path, help="summary.csv, requests.csv, and trace.jsonl")
    args = parser.parse_args()
    preferences = (args.token_fairness, args.delivery_fairness, args.adaptation_ms, args.age_price)
    if args.policy == "utility" and any(v is None for v in preferences):
        parser.error("utility requires --token-fairness, --delivery-fairness, --adaptation-ms, and --age-price")
    if args.policy == "value" and (
        any(v is not None for v in preferences)
        or args.rate_history is not None
        or args.first_output_age_price is not None
    ):
        parser.error("fairness and age preferences require --policy utility")
    if sum(bool(flag) for flag in (args.mixed, args.catalog, args.measured_catalog)) > 1:
        parser.error("choose at most one of --mixed, --catalog, and --measured-catalog")
    config = (
        UtilityConfig(
            *preferences,
            rate_history=args.rate_history or "exponential",
            first_output_age_price=args.first_output_age_price or 0.0,
        )
        if args.policy == "utility"
        else None
    )
    if args.catalog:
        graphs = tuple(Graph(**row) for row in json.loads(args.catalog.read_text()))
    elif args.measured_catalog:
        graphs = MEASURED_CATALOGS[args.measured_catalog]()
    else:
        graphs = catalog(mixed=args.mixed)
    values = [Value(float(v)) for v in args.decode_values.split(",")]
    all_cases = cases | returns
    selected = cases if args.workload == "all" else {args.workload: all_cases[args.workload]}
    summaries, rows, traces = [], [], []
    if args.catalog or args.measured_catalog:
        print(f"{args.policy} policy; supplied graph durations.")
    else:
        print(f"{args.policy} policy; synthetic timings unless --catalog or --measured-catalog supplies measurements.")
    print("Preferences are experimental inputs; there is no hard output-gap guarantee.")
    for name, requests in selected.items():
        for value in values:
            scheduler = UtilityScheduler(value, config) if config is not None else None
            result = run(requests, graphs, value, seed=args.seed, horizon_ms=args.horizon_ms,
                         scheduler=scheduler)
            case = {"workload": name, "decode_value": value.decode_value, "seed": args.seed,
                    "policy": args.policy} | (asdict(config) if config is not None else {})
            summaries.append(case | result.summary)
            rows.extend(case | row for row in result.requests)
            traces.extend(case | event for event in result.trace)
            summary = result.summary
            print(f"{name:28} v={value.decode_value:6g} value/ms={summary['useful_work_per_ms']:8.2f} "
                  f"prefill={summary['prefill_tok_s']:8.0f}tok/s output={summary['output_tok_s']:8.1f}tok/s "
                  f"gap={summary['max_output_gap_ms']:8.1f}ms unfinished={summary['unfinished']}")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=True)
        for filename, data in (("summary.csv", summaries), ("requests.csv", rows)):
            with (args.output / filename).open("w") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        with (args.output / "trace.jsonl").open("w") as handle:
            for event in traces:
                handle.write(json.dumps(event) + "\n")
        (args.output / "catalog.json").write_text(json.dumps([asdict(g) for g in graphs], indent=2) + "\n")


if __name__ == "__main__":
    main()
