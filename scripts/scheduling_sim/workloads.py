# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small serving workloads and a synthetic prepared graph timing table."""

from .model import Graph, Request


def catalog(*, mixed: bool = False) -> tuple[Graph, ...]:
    graphs = [Graph(f"prefill-{p}", 2 + p / 64, prefill_capacity=p)
              for p in (64, 128, 256, 512, 1024, 2048, 4096)]
    for batch in (1, 2, 4, 8, 16):
        for width, singleton_ms in ((1, 15.0), (3, 17.3), (8, 30.0)):
            decode_ms = singleton_ms + 2 * (batch - 1)
            graphs.append(Graph(f"decode-b{batch}-w{width}", decode_ms,
                                decode_capacity=batch, width=width))
            if mixed:
                for p in (64, 256, 512, 1024, 4096):
                    graphs.append(Graph(f"mixed-p{p}-b{batch}-w{width}",
                                        max(2 + p / 64, decode_ms) + 1 + 0.15 * (p / 64 + batch * width),
                                        prefill_capacity=p, decode_capacity=batch, width=width))
    return tuple(graphs)


def deepseek_flash_tp4_return_catalog() -> tuple[Graph, ...]:
    """Graph durations of a returning agent step on the DeepSeek V4.1 Flash GB202 TP4 core.

    The durations are medians of the scheduler's estimates in the choice traces of
    the returning-agent benchmark on four RTX PRO 6000 Blackwell GPUs with seven
    draft tokens. The simulator has no checkpoint cut and resets the wait clock
    after every consumed chunk (it does not model Helios's checkpoint-cut tail
    wait preservation), so the two prefill graphs stand for the two chunks of a
    return of 204 appended tokens: the 256-token terminal prefill graph, which
    consumes the 202 tokens to the last message boundary, and the 128-token
    prefill graph, which consumes the two-token tail. The 0.1 ms snapshot between
    them is not modeled. A generation round of `batch` rows and `width` tokens
    per row takes the duration of the packed graph of that batch capacity with
    `batch * width` positions. Three such capacities do not occur in the traces
    and are interpolated between their two neighbors: 12 positions at batch 4, 48
    at batch 16, and 96 at batch 32. Width-one rounds below batch 8 and packed
    capacities above 128 positions do not occur and are absent, so batch 32 has a
    width of four as its widest round.
    """
    rounds = {1: {3: 6.71, 8: 8.58}, 2: {3: 8.0, 8: 11.81}, 4: {3: 10.8, 8: 17.22},
              8: {1: 8.41, 3: 15.79, 8: 20.87}, 16: {1: 11.9, 3: 23.05, 8: 28.95},
              32: {1: 14.3, 3: 31.4, 4: 34.74}}
    return (Graph("return-chunk-202", 39.19, prefill_capacity=202),
            Graph("return-tail-2", 16.52, prefill_capacity=2),
            *(Graph(f"round-b{batch}-w{width}", ms, decode_capacity=batch, width=width)
              for batch, widths in rounds.items() for width, ms in widths.items()))


def return_beside_streams(streams: int) -> list[Request]:
    """One 204-token return arriving at 500 ms beside `streams` long generations.

    Every draft is accepted with an assumed probability of 0.72.
    """
    acceptance = (0.72,) * 7
    return [*(Request(f"d{i:02}", 0, 10**6, acceptance=acceptance, max_new_tokens=10**6) for i in range(streams)),
            Request("return", 204, 48, arrival_ms=500.0, acceptance=acceptance)]


def return_workloads() -> dict[str, list[Request]]:
    """Returns beside generations that outlast the horizon, which never finish."""
    return {f"return_beside_{streams}": return_beside_streams(streams) for streams in (8, 16, 31)}


def workloads() -> dict[str, list[Request]]:
    def prefill(name, tokens=32_768, **kwargs):
        return Request(name, tokens, 128, **kwargs)

    def decode(name, accepted=7, output=128, **kwargs):
        probabilities = tuple(float(i < accepted) for i in range(7))
        return Request(name, 0, output, acceptance=probabilities, **kwargs)

    return {
        "solo_prefill": [prefill("p")],
        "two_prefills": [prefill("p0"), prefill("p1")],
        "sixteen_prefills": [prefill(f"p{i}") for i in range(16)],
        "tail_64": [prefill("p", 64)],
        "tail_576": [prefill("p", 576)],
        "two_decodes_low": [decode("d0", 0), decode("d1", 0)],
        "two_decodes_high": [decode("d0"), decode("d1")],
        "two_decodes_heterogeneous": [decode("high"), decode("low", 0)],
        "sixteen_decodes": [decode(f"d{i}", i % 8) for i in range(16)],
        "prefill_decode_low": [prefill("p"), decode("d", 0)],
        "prefill_decode_high": [prefill("p"), decode("d")],
        "prefill_four_decodes": [prefill("p"), *(decode(f"d{i}") for i in range(4))],
        "prefill_five_decodes": [prefill("p"), *(decode(f"d{i}") for i in range(5))],
        "short_arrival": [prefill("long"), prefill("short", 64, arrival_ms=1)],
        "short_decode": [decode("long", output=2048), decode("short", output=3)],
        "continuous_decode": [prefill("p"), decode("d", output=4096)],
        "burst_four": [Request(f"b{i}", 4096, 256) for i in range(4)],
        "burst_eight": [Request(f"b{i}", 4096, 256) for i in range(8)],
        "burst_eight_8k": [Request(f"b{i}", 8192, 256) for i in range(8)],
        "burst_four_low": [Request(f"b{i}", 4096, 256, acceptance=(0.0,) * 7) for i in range(4)],
        "burst_eight_low": [Request(f"b{i}", 4096, 256, acceptance=(0.0,) * 7) for i in range(8)],
    }
