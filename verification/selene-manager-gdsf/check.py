#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0
"""Run TLC models and in-process Rust invariant scenario for selene-manager GDSF."""

from __future__ import annotations

import argparse
import hashlib
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parents[2]
SPEC_DIR = pathlib.Path(__file__).resolve().parent
STORE_RS = ROOT / "selene-manager/src/store.rs"

MUTATIONS = [
    (
        "M1_rollback_dirty_removed",
        "self.eviction.dirty = true;\n                        self.delta(namespace, CatalogKind::Changed, key);",
        "self.delta(namespace, CatalogKind::Changed, key);",
        "store::tests::gdsf_compaction_rollback_after_fork_preserves_exact_eviction_winner",
    ),
    (
        "M2_dead_replace_guard_removed",
        "if !node.location.is_dead() {\n                    if node.location.reused {",
        "if true {\n                    if node.location.reused {",
        "store::tests::gdsf_replace_dead_record_does_not_carry_reuse",
    ),
    (
        "M3_eviction_plan_orphan_zero_disabled",
        "// zero cost before any usable endpoint and without advancing inflation clocks.\n        if !leaf.row {",
        "// zero cost before any usable endpoint and without advancing inflation clocks.\n        if false {",
        "store::tests::gdsf_disk_orphan_leaf_under_compactable_fork_evicts_before_usable_sibling",
    ),
    (
        "M4_maybe_finish_get_ram_ancestor_skipped",
        "for anc_key in ram_ancestors {\n                self.record_arena_ancestor_hit(namespace, anc_key);\n            }",
        "let _ = ram_ancestors;",
        "store::tests::gdsf_rooted_shared_l1_ancestor_survives_cold_oneshot_admissions_after_clock_advance",
    ),
    (
        "M5_evict_accounted_ns_scope_dropped",
        "let ns_excluded = |k: &Key| excluded_ns == Some(id) && excluded.contains(k);",
        "let ns_excluded = |k: &Key| excluded.contains(k);",
        "store::tests::gdsf_cross_namespace_exclusion_scopes_cascade_to_target_namespace",
    ),
    (
        "M6_arena_priority_reversed",
        "(v.ephemeral, v.priority, *accessed, v.key.consumed_tokens, v.namespace, v.key.digest)",
        "(v.ephemeral, std::cmp::Reverse(v.priority), *accessed, v.key.consumed_tokens, v.namespace, v.key.digest)",
        "store::tests::gdsf_only_arena_pressure_demotes_cold_interior_with_buddy_slack",
    ),
    (
        "M7_rootless_publish_put_node_count_removed",
        "if !replace {\n                self.eviction.node_count += 1;\n            }",
        "let _ = replace;",
        "store::tests::gdsf_rootless_publish_put_maintains_eviction_node_count_without_rebuild",
    ),
]


def run_tlc(tlc_jar: pathlib.Path, spec: str, cfg: str, expected_rc: int, must_contain: str | None) -> None:
    with tempfile.TemporaryDirectory(prefix="tlc-selene-gdsf-") as tmpdir:
        cmd = [
            "java",
            "-XX:+UseParallelGC",
            "-cp",
            str(tlc_jar),
            "tlc2.TLC",
            "-workers",
            "auto",
            "-deadlock",
            "-metadir",
            tmpdir,
            "-config",
            str(SPEC_DIR / cfg),
            str(SPEC_DIR / spec),
        ]
        print(f"[tlc] running {cfg} on {spec} (expected rc={expected_rc})")
        res = subprocess.run(cmd, cwd=SPEC_DIR, text=True, capture_output=True)
        out = res.stdout + res.stderr
        if res.returncode != expected_rc:
            print(out, file=sys.stderr)
            raise SystemExit(f"TLC {cfg} exited {res.returncode}, expected {expected_rc}")
        if must_contain and must_contain not in out:
            print(out, file=sys.stderr)
            raise SystemExit(f"TLC {cfg} output missing expected text: {must_contain!r}")
        for line in out.splitlines():
            if any(k in line for k in ("states generated", "Model checking completed", "Invariant ")):
                print("  ", line)


def run_rust_test(test_name: str) -> subprocess.CompletedProcess[str]:
    cmd = [
        "cargo",
        "test",
        "--manifest-path",
        str(ROOT / "selene-manager/Cargo.toml"),
        "--locked",
        "--lib",
        test_name,
        "--",
        "--exact",
    ]
    env = os.environ.copy()
    env.setdefault("CUDA_VISIBLE_DEVICES", "")
    return subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True)


def run_rust_invariant_scenario() -> None:
    test_name = "store::tests::gdsf_tla_invariant_scenario"
    print(f"[rust] running in-process invariant scenario {test_name}")
    res = run_rust_test(test_name)
    out = res.stdout + res.stderr
    if res.returncode != 0:
        print(out, file=sys.stderr)
        raise SystemExit(res.returncode)
    if "running 1 test" not in out or "1 passed; 0 failed" not in out:
        print(out, file=sys.stderr)
        raise SystemExit(f"Expected 1 executed and passed test for {test_name}")
    for line in out.splitlines():
        if "running 1 test" in line or "test result:" in line or test_name in line:
            print("  ", line)


def run_mutations() -> None:
    orig = STORE_RS.read_text()
    orig_sha = hashlib.sha256(orig.encode()).hexdigest()
    killed = 0
    try:
        for name, target, repl, test_name in MUTATIONS:
            if orig.count(target) != 1:
                raise SystemExit(f"Mutation {name} target count {orig.count(target)} != 1")
            STORE_RS.write_text(orig.replace(target, repl, 1))
            res = run_rust_test(test_name)
            out = res.stdout + res.stderr
            if res.returncode != 0 and "test result: FAILED" in out:
                killed += 1
                print(f"[mutation {killed}/{len(MUTATIONS)} KILLED] {name} -> {test_name}")
            elif res.returncode != 0:
                print(out, file=sys.stderr)
                raise SystemExit(
                    f"Mutation {name} failed to compile or run (unviable mutant) for {test_name}"
                )
            else:
                print(out, file=sys.stderr)
                raise SystemExit(f"Mutation {name} survived against {test_name}")
    finally:
        STORE_RS.write_text(orig)
        if hashlib.sha256(STORE_RS.read_text().encode()).hexdigest() != orig_sha:
            raise SystemExit("Failed to restore store.rs byte-identically after mutations")
    print(f"[ok] {killed}/{len(MUTATIONS)} scoped mutations killed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tlc-jar", required=True, type=pathlib.Path)
    parser.add_argument("--skip-rust", action="store_true")
    parser.add_argument("--mutations", action="store_true")
    args = parser.parse_args()

    if not args.tlc_jar.is_file():
        raise SystemExit(f"tla2tools.jar not found: {args.tlc_jar}")

    run_tlc(
        args.tlc_jar,
        "SeleneManagerGdsf.tla",
        "SeleneManagerGdsf.cfg",
        expected_rc=0,
        must_contain="No error has been found",
    )
    run_tlc(
        args.tlc_jar,
        "SeleneManagerGdsf.tla",
        "SeleneManagerGdsfReachability.cfg",
        expected_rc=12,
        must_contain="Invariant NoDiskCascade is violated",
    )
    run_tlc(
        args.tlc_jar,
        "SeleneManagerGdsfSharedClockBug.tla",
        "SeleneManagerGdsfSharedClockBug.cfg",
        expected_rc=12,
        must_contain="Invariant HotSurvivesArenaOnlyPressure is violated",
    )
    if not args.skip_rust:
        run_rust_invariant_scenario()
    if args.mutations:
        run_mutations()
    if args.skip_rust:
        print("[ok] selene-manager GDSF TLA+ models passed (Rust invariant scenario skipped)")
    else:
        print("[ok] selene-manager GDSF TLA+ models and Rust invariant scenario passed")


if __name__ == "__main__":
    main()
