# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for scripts/setup_cx7_hairpin_ring.sh ownership, cleanup, and verification."""

from __future__ import annotations

import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "setup_cx7_hairpin_ring.sh"


def _write_ring4_config(path: Path) -> None:
    # Rank 1 forwards rail 0 between rank 0 (CW0 IP 10.1.0.1) and rank 2 (CCW0 IP 10.2.0.2).
    # Note rank 0's IP 10.1.0.1 is a string prefix of 10.1.0.10 to test address-prefix collisions.
    path.write_text(
        """
R0_CW0_DEV=enp1s0f0np0   R0_CW0_IP=10.1.0.1   R0_CW0_MAC=aa:bb:cc:dd:00:01
R0_CW1_DEV=enP2p1s0f0np0 R0_CW1_IP=10.1.1.1   R0_CW1_MAC=aa:bb:cc:dd:00:02
R0_CCW0_DEV=enp1s0f1np1  R0_CCW0_IP=10.4.0.2  R0_CCW0_MAC=aa:bb:cc:dd:00:03
R0_CCW1_DEV=enP2p1s0f1np1 R0_CCW1_IP=10.4.1.2 R0_CCW1_MAC=aa:bb:cc:dd:00:04

R1_CW0_DEV=enp1s0f0np0   R1_CW0_IP=10.2.0.1   R1_CW0_MAC=aa:bb:cc:dd:01:01
R1_CW1_DEV=enP2p1s0f0np0 R1_CW1_IP=10.2.1.1   R1_CW1_MAC=aa:bb:cc:dd:01:02
R1_CCW0_DEV=enp1s0f1np1  R1_CCW0_IP=10.1.0.2  R1_CCW0_MAC=aa:bb:cc:dd:01:03
R1_CCW1_DEV=enP2p1s0f1np1 R1_CCW1_IP=10.1.1.2 R1_CCW1_MAC=aa:bb:cc:dd:01:04

R2_CW0_DEV=enp1s0f0np0   R2_CW0_IP=10.3.0.1   R2_CW0_MAC=aa:bb:cc:dd:02:01
R2_CW1_DEV=enP2p1s0f0np0 R2_CW1_IP=10.3.1.1   R2_CW1_MAC=aa:bb:cc:dd:02:02
R2_CCW0_DEV=enp1s0f1np1  R2_CCW0_IP=10.2.0.2  R2_CCW0_MAC=aa:bb:cc:dd:02:03
R2_CCW1_DEV=enP2p1s0f1np1 R2_CCW1_IP=10.2.1.2 R2_CCW1_MAC=aa:bb:cc:dd:02:04

R3_CW0_DEV=enp1s0f0np0   R3_CW0_IP=10.4.0.1   R3_CW0_MAC=aa:bb:cc:dd:03:01
R3_CW1_DEV=enP2p1s0f0np0 R3_CW1_IP=10.4.1.1   R3_CW1_MAC=aa:bb:cc:dd:03:02
R3_CCW0_DEV=enp1s0f1np1  R3_CCW0_IP=10.3.0.2  R3_CCW0_MAC=aa:bb:cc:dd:03:03
R3_CCW1_DEV=enP2p1s0f1np1 R3_CCW1_IP=10.3.1.2 R3_CCW1_MAC=aa:bb:cc:dd:03:04
""".lstrip(),
        encoding="utf-8",
    )


MOCK_TC = r'''#!/usr/bin/env python3
"""Stateful tc stub modeling Linux cls_api.c priority-wide vs handle-scoped filter deletion."""
import json
import os
import sys
from pathlib import Path

STATE_PATH = Path(os.environ["MOCK_NET_STATE"])


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"qdiscs": {}, "filters": {}, "routes": {}, "neighs": {}, "mutations": []}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def norm_proto(proto):
    low = proto.lower()
    if low in ("ip", "0x0800", "0x800", "[2048]"):
        return "ip"
    if low.startswith("0x"):
        return f"0x{int(low, 16):04x}"
    if low.startswith("[") and low.endswith("]"):
        return f"0x{int(low[1:-1], 10):04x}"
    return low


def render_proto(proto):
    if proto == "ip":
        return "ip"
    if proto.startswith("0x"):
        # iproute2 prints custom ethertypes in decimal brackets by default.
        return f"[{int(proto, 16)}]"
    return proto


def norm_handle(h):
    return hex(int(h, 0))


def mac_pedit_lines(dst_mac, src_mac, eth_type_restore):
    dst_hex = dst_mac.replace(":", "").lower()
    src_hex = src_mac.replace(":", "").lower()
    lines = []
    idx = 0
    if eth_type_restore:
        lines.append(f"         key #{idx}  at eth+12: val 08000000 mask 0000ffff")
        idx += 1
    lines.append(f"         key #{idx}  at eth+0: val {dst_hex[0:8]} mask 00000000")
    idx += 1
    lines.append(f"         key #{idx}  at eth+4: val {dst_hex[8:12]}0000 mask 0000ffff")
    idx += 1
    lines.append(f"         key #{idx}  at eth+4: val 0000{src_hex[0:4]} mask ffff0000")
    idx += 1
    lines.append(f"         key #{idx}  at eth+8: val {src_hex[4:12]} mask 00000000")
    return lines


def render_entry(pref, entry):
    proto_str = render_proto(entry["proto"])
    kind = entry["kind"]
    handle = entry["handle"]
    lines = [f"filter protocol {proto_str} pref {pref} {kind} chain 0 handle {handle}"]
    if "raw_body" in entry:
        lines.extend(entry["raw_body"])
        return "\n".join(lines)
    if entry["proto"] == "ip":
        lines.append("  eth_type ipv4")
        if entry.get("ip_proto"):
            lines.append(f"  ip_proto {entry['ip_proto']}")
        if entry.get("dst_ip"):
            dst_ip = entry["dst_ip"]
            if dst_ip.endswith("/32"):
                dst_ip = dst_ip[:-3]
            lines.append(f"  dst_ip {dst_ip}")
        if entry.get("dst_port"):
            lines.append(f"  dst_port {entry['dst_port']}")
    else:
        lines.append(f"  eth_type {entry['proto'][2:]}")
        if entry.get("dst_mac"):
            lines.append(f"  dst_mac {entry['dst_mac']}")
    if entry.get("skip_sw"):
        lines.append("  skip_sw")
    offload = entry.get("offload", "in_hw")
    if offload == "in_hw":
        lines.append("  in_hw in_hw_count 1")
    elif offload == "not_in_hw":
        lines.append("  not_in_hw")
    if entry.get("dst_mac_set") and entry.get("src_mac_set"):
        lines.append("        action order 1: pedit action pipe keys 4")
        lines.extend(
            mac_pedit_lines(
                entry["dst_mac_set"],
                entry["src_mac_set"],
                entry.get("eth_type_restore", False),
            )
        )
    if entry.get("redirect_dev"):
        lines.append(
            f"        action order 2: mirred (Egress Redirect to device {entry['redirect_dev']}) stolen"
        )
    return "\n".join(lines)


def main(argv):
    args = list(argv)
    if args and args[0] == "-s":
        args.pop(0)
    if len(args) < 2:
        sys.exit(2)
    obj, action = args[0], args[1]
    rest = args[2:]
    state = load_state()

    if obj == "qdisc" and action == "replace":
        dev = rest[rest.index("dev") + 1]
        kind = rest[-1]
        state["qdiscs"][dev] = kind
        state["mutations"].append(["tc", *argv])
        save_state(state)
        return

    if obj == "filter" and action == "show":
        dev = rest[rest.index("dev") + 1]
        pref = rest[rest.index("pref") + 1]
        entries = state["filters"].get(dev, {}).get(pref, [])
        if not entries:
            return
        first = entries[0]
        print(
            f"filter protocol {render_proto(first['proto'])} pref {pref} {first['kind']} chain 0"
        )
        for entry in entries:
            print(render_entry(pref, entry))
        return

    if obj == "filter" and action == "del":
        dev = rest[rest.index("dev") + 1]
        pref = rest[rest.index("pref") + 1]
        state["mutations"].append(["tc", *argv])
        dev_filters = state["filters"].get(dev, {})
        entries = dev_filters.get(pref, [])
        if "handle" not in rest:
            # Linux cls_api.c removes the entire classifier (all handles) when handle is omitted.
            dev_filters.pop(pref, None)
            save_state(state)
            return
        proto = norm_proto(rest[rest.index("protocol") + 1]) if "protocol" in rest else None
        handle = norm_handle(rest[rest.index("handle") + 1])
        kind = rest[-1] if rest[-1] in ("flower", "u32", "bpf") else None
        remaining = [
            e
            for e in entries
            if not (
                e["handle"] == handle
                and (proto is None or e["proto"] == proto)
                and (kind is None or e["kind"] == kind)
            )
        ]
        if len(remaining) == len(entries):
            print("RTNETLINK answers: No such file or directory", file=sys.stderr)
            sys.exit(2)
        if remaining:
            dev_filters[pref] = remaining
        else:
            dev_filters.pop(pref, None)
        save_state(state)
        return

    if obj == "filter" and action == "replace":
        dev = rest[rest.index("dev") + 1]
        proto = norm_proto(rest[rest.index("protocol") + 1])
        pref = rest[rest.index("pref") + 1]
        handle = norm_handle(rest[rest.index("handle") + 1])
        kind_idx = rest.index("flower")
        tail = rest[kind_idx + 1 :]
        entry = {
            "proto": proto,
            "kind": "flower",
            "handle": handle,
            "skip_sw": "skip_sw" in tail,
            "offload": "in_hw",
            "eth_type_restore": False,
        }
        i = 0
        while i < len(tail):
            tok = tail[i]
            if tok == "ip_proto":
                entry["ip_proto"] = tail[i + 1]
                i += 2
            elif tok == "dst_port":
                entry["dst_port"] = tail[i + 1]
                i += 2
            elif tok == "dst_ip":
                entry["dst_ip"] = tail[i + 1]
                i += 2
            elif tok == "dst_mac":
                entry["dst_mac"] = tail[i + 1]
                i += 2
            elif tok == "munge" and tail[i + 1 : i + 4] == ["eth", "type", "set"]:
                entry["eth_type_restore"] = tail[i + 4].lower() == "0x0800"
                i += 5
            elif tok == "munge" and tail[i + 1 : i + 4] == ["eth", "dst", "set"]:
                entry["dst_mac_set"] = tail[i + 4]
                i += 5
            elif tok == "munge" and tail[i + 1 : i + 4] == ["eth", "src", "set"]:
                entry["src_mac_set"] = tail[i + 4]
                i += 5
            elif tok == "redirect" and tail[i + 1] == "dev":
                entry["redirect_dev"] = tail[i + 2]
                i += 3
            else:
                i += 1
        dev_filters = state["filters"].setdefault(dev, {})
        entries = dev_filters.setdefault(pref, [])
        if entries and (entries[0]["proto"] != proto or entries[0]["kind"] != "flower"):
            print("RTNETLINK answers: File exists", file=sys.stderr)
            sys.exit(2)
        entries[:] = [e for e in entries if e["handle"] != handle]
        entries.append(entry)
        entries.sort(key=lambda e: int(e["handle"], 16))
        state["mutations"].append(["tc", *argv])
        save_state(state)
        return

    print(f"unsupported mock tc invocation: {argv}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
'''


MOCK_IP = r'''#!/usr/bin/env python3
"""Stateful ip stub for setup_cx7_hairpin_ring.sh route and neighbor operations."""
import json
import os
import sys
from pathlib import Path

STATE_PATH = Path(os.environ["MOCK_NET_STATE"])


def load_state():
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"qdiscs": {}, "filters": {}, "routes": {}, "neighs": {}, "mutations": []}


def save_state(state):
    STATE_PATH.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")


def main(argv):
    obj, action = argv[0], argv[1]
    rest = argv[2:]
    state = load_state()

    if obj == "route" and action == "replace":
        dst = rest[0].removesuffix("/32")
        dev = rest[rest.index("dev") + 1]
        state["routes"][dst] = dev
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "route" and action == "del":
        dst = rest[0].removesuffix("/32")
        state["routes"].pop(dst, None)
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "route" and action == "get":
        dst = rest[0]
        dev = state["routes"].get(dst)
        if not dev:
            print(f"RTNETLINK answers: Network is unreachable ({dst})", file=sys.stderr)
            sys.exit(2)
        print(f"{dst} dev {dev} src 10.0.0.1 uid 0")
        return

    if obj == "neigh" and action == "replace":
        dst = rest[0]
        lladdr = rest[rest.index("lladdr") + 1]
        dev = rest[rest.index("dev") + 1]
        state["neighs"][f"{dev}:{dst}"] = lladdr
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "neigh" and action == "del":
        dst = rest[0]
        dev = rest[rest.index("dev") + 1]
        state["neighs"].pop(f"{dev}:{dst}", None)
        state["mutations"].append(["ip", *argv])
        save_state(state)
        return

    if obj == "neigh" and action == "show":
        dst = rest[rest.index("to") + 1]
        dev = rest[rest.index("dev") + 1]
        lladdr = state["neighs"].get(f"{dev}:{dst}")
        if lladdr:
            print(f"{dst} lladdr {lladdr} PERMANENT")
        return

    print(f"unsupported mock ip invocation: {argv}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
'''


def _make_harness(tmp_path: Path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name, body in [("tc", MOCK_TC), ("ip", MOCK_IP)]:
        tool = bin_dir / name
        tool.write_text(body, encoding="utf-8")
        tool.chmod(tool.stat().st_mode | stat.S_IXUSR)
    config = tmp_path / "ring4.env"
    _write_ring4_config(config)
    state_path = tmp_path / "state.json"

    def run_helper(*extra_args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["PATH"] = f"{bin_dir}:{env['PATH']}"
        env["MOCK_NET_STATE"] = str(state_path)
        return subprocess.run(
            ["bash", str(SCRIPT), "--config", str(config), "--rank", "1", *extra_args],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    def read_state() -> dict:
        if not state_path.exists():
            return {"qdiscs": {}, "filters": {}, "routes": {}, "neighs": {}, "mutations": []}
        return json.loads(state_path.read_text(encoding="utf-8"))

    def write_state(data: dict) -> None:
        state_path.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")

    return run_helper, read_state, write_state


@pytest.mark.parametrize("extra", [[], ["--transit-ethertype", "0x88b5"]])
def test_sibling_handle_survives_apply_reapply_and_teardown(tmp_path: Path, extra: list[str]) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    proto = "0x88b5" if extra else "ip"
    sibling_ccw = {
        "proto": proto,
        "kind": "flower",
        "handle": "0x2",
        "raw_body": ["  dst_ip 10.99.0.99", "  skip_sw", "  in_hw in_hw_count 1"],
    }
    sibling_cw = {
        "proto": proto,
        "kind": "flower",
        "handle": "0x2",
        "raw_body": ["  dst_ip 10.99.0.98", "  skip_sw", "  in_hw in_hw_count 1"],
    }
    write_state(
        {
            "qdiscs": {"enp1s0f1np1": "clsact", "enp1s0f0np0": "clsact"},
            "filters": {
                "enp1s0f1np1": {"100": [sibling_ccw]},
                "enp1s0f0np0": {"100": [sibling_cw]},
            },
            "routes": {},
            "neighs": {},
            "mutations": [],
        }
    )

    # Initial apply installs handle 0x1 while preserving sibling handle 0x2.
    res = run_helper(*extra, "--apply")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert [e["handle"] for e in state["filters"]["enp1s0f1np1"]["100"]] == ["0x1", "0x2"]
    assert [e["handle"] for e in state["filters"]["enp1s0f0np0"]["100"]] == ["0x1", "0x2"]

    # Verify succeeds with sibling handle 0x2 present.
    res = run_helper(*extra, "--verify")
    assert res.returncode == 0, res.stderr

    # Simulate a port bounce dropping handle 0x1 to not_in_hw; reapplication deletes only
    # owned handle 0x1 and reinstalls it, leaving handle 0x2 untouched.
    state["filters"]["enp1s0f1np1"]["100"][0]["offload"] = "not_in_hw"
    write_state(state)
    res = run_helper(*extra, "--apply")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert [e["handle"] for e in state["filters"]["enp1s0f1np1"]["100"]] == ["0x1", "0x2"]
    assert state["filters"]["enp1s0f1np1"]["100"][0]["offload"] == "in_hw"
    assert state["filters"]["enp1s0f1np1"]["100"][1] == sibling_ccw
    assert state["filters"]["enp1s0f0np0"]["100"][1] == sibling_cw

    # Teardown removes only handle 0x1; sibling handle 0x2 survives on both devices.
    res = run_helper(*extra, "--teardown")
    assert res.returncode == 0, res.stderr
    state = read_state()
    assert state["filters"]["enp1s0f1np1"]["100"] == [sibling_ccw]
    assert state["filters"]["enp1s0f0np0"]["100"] == [sibling_cw]


def test_conflicting_occupant_is_rejected_before_any_host_mutation(tmp_path: Path) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    # Foreign handle 0x1 on the second device (CW dev enp1s0f0np0).
    foreign_handle1 = {
        "proto": "ip",
        "kind": "flower",
        "handle": "0x1",
        "raw_body": [
            "  eth_type ipv4",
            "  ip_proto udp",
            "  dst_ip 10.50.0.1",
            "  dst_port 4791",
            "  skip_sw",
            "  in_hw in_hw_count 1",
        ],
    }
    initial = {
        "qdiscs": {"enp1s0f0np0": "clsact"},
        "filters": {"enp1s0f0np0": {"100": [foreign_handle1]}},
        "routes": {},
        "neighs": {},
        "mutations": [],
    }
    write_state(initial)

    for mode in ("--apply", "--teardown"):
        res = run_helper(mode)
        assert res.returncode != 0
        assert "conflicting tc ingress filter" in res.stderr
        assert read_state() == initial

    # Foreign classifier kind (u32) at pref 100 must also be rejected without mutation.
    foreign_u32 = {
        "proto": "ip",
        "kind": "u32",
        "handle": "0x800::800",
        "raw_body": ["  match 0a000001/ffffffff at 16"],
    }
    initial_u32 = {
        "qdiscs": {"enp1s0f1np1": "clsact"},
        "filters": {"enp1s0f1np1": {"100": [foreign_u32]}},
        "routes": {},
        "neighs": {},
        "mutations": [],
    }
    write_state(initial_u32)
    for mode in ("--apply", "--teardown"):
        res = run_helper(mode)
        assert res.returncode != 0
        assert "conflicting tc ingress classifier" in res.stderr
        assert read_state() == initial_u32


def test_verify_rejects_address_prefix_collision_broad_prefix_and_split_handles(
    tmp_path: Path,
) -> None:
    run_helper, read_state, write_state = _make_harness(tmp_path)
    assert run_helper("--apply").returncode == 0
    assert run_helper("--verify").returncode == 0
    good_state = read_state()

    # 1. Address-prefix collision: expected 10.1.0.1 on enp1s0f0np0, actual rule matches 10.1.0.10.
    bad_ip = json.loads(json.dumps(good_state))
    bad_ip["filters"]["enp1s0f0np0"]["100"][0]["dst_ip"] = "10.1.0.10/32"
    write_state(bad_ip)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "10.1.0.1/32" in res.stderr

    # 2. Broader prefix (/24 instead of /32) must fail verification.
    bad_prefix = json.loads(json.dumps(good_state))
    bad_prefix["filters"]["enp1s0f0np0"]["100"][0]["dst_ip"] = "10.1.0.1/24"
    write_state(bad_prefix)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "10.1.0.1/32" in res.stderr

    # 3. Multi-handle split attributes: handle 0x1 has wrong dst_ip and not_in_hw, while handle 0x2
    # carries the expected dst_ip and in_hw. Verification must inspect handle 0x1 alone and fail.
    split_handles = json.loads(json.dumps(good_state))
    valid_cw_rule = json.loads(json.dumps(good_state["filters"]["enp1s0f0np0"]["100"][0]))
    valid_cw_rule["handle"] = "0x2"
    split_handles["filters"]["enp1s0f0np0"]["100"][0]["dst_ip"] = "10.1.0.10/32"
    split_handles["filters"]["enp1s0f0np0"]["100"][0]["offload"] = "not_in_hw"
    split_handles["filters"]["enp1s0f0np0"]["100"].append(valid_cw_rule)
    write_state(split_handles)
    res = run_helper("--verify")
    assert res.returncode != 0
    assert "handle 0x1" in res.stderr
