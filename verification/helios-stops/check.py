#!/usr/bin/env python3
"""Run TLC verification and optional Rust guard mutation checks for Helios streaming stops."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent
ROOT = MODEL_DIR.parents[1]


def run_tlc(java: str, jar: Path, workdir: Path, module: str, cfg: str) -> subprocess.CompletedProcess:
    cmd = [
        java,
        "-Xmx1g",
        "-XX:+UseParallelGC",
        "-cp",
        str(jar),
        "tlc2.TLC",
        "-workers",
        "1",
        "-metadir",
        str(workdir / "states"),
        "-deadlock",
        "-config",
        str(workdir / cfg),
        str(workdir / f"{module}.tla"),
    ]
    return subprocess.run(
        cmd,
        cwd=workdir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
    )


def check_mutations(cargo: list[str], target_file: Path, test_name: str, mutations: list[tuple[str, str, str]]) -> None:
    original = target_file.read_text()
    baseline = subprocess.run(
        cargo + [test_name],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
    )
    if baseline.returncode != 0 or "test result: ok." not in baseline.stdout:
        raise RuntimeError(f"Baseline test {test_name} failed before mutations:\n{baseline.stdout[-2000:]}")
    try:
        for label, needle, replacement in mutations:
            if needle not in original:
                raise RuntimeError(f"Mutation anchor not found in {target_file}: {label}")
            target_file.write_text(original.replace(needle, replacement, 1))
            proc = subprocess.run(
                cargo + [test_name],
                cwd=ROOT,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=300,
            )
            if proc.returncode == 0 or "test result: FAILED." not in proc.stdout:
                raise RuntimeError(
                    f"MUTANT NOT KILLED BY TEST ({label}, rc={proc.returncode}):\n{proc.stdout[-2000:]}"
                )
            print(f"KILLED mutant: {label}", flush=True)
    finally:
        target_file.write_text(original)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tlc-jar", type=Path, help="Path to tla2tools.jar")
    parser.add_argument("--java", default="java", help="Java executable")
    parser.add_argument("--mutations", action="store_true", help="Run Rust guard mutation checks")
    parser.add_argument(
        "--cargo-target-dir",
        type=Path,
        default=None,
        help="Optional cargo target directory for --mutations",
    )
    args = parser.parse_args()

    if args.tlc_jar is not None:
        jar = args.tlc_jar.resolve(strict=True)
        with tempfile.TemporaryDirectory(prefix="helios-stops-") as tmp:
            workdir = Path(tmp)
            for name in [
                "StreamingStops.tla",
                "StreamingStops.cfg",
                "StreamingStopsLeftmostBug.tla",
                "StreamingStopsLeftmostBug.cfg",
            ]:
                shutil.copyfile(MODEL_DIR / name, workdir / name)

            pos = run_tlc(args.java, jar, workdir, "StreamingStops", "StreamingStops.cfg")
            print(pos.stdout)
            if pos.returncode != 0 or "Model checking completed. No error has been found." not in pos.stdout:
                raise RuntimeError(f"StreamingStops TLC check failed (rc={pos.returncode})")

            neg = run_tlc(
                args.java,
                jar,
                workdir,
                "StreamingStopsLeftmostBug",
                "StreamingStopsLeftmostBug.cfg",
            )
            print(neg.stdout)
            if neg.returncode != 12 or "Invariant LeftmostMatchesEarliestEnd is violated." not in neg.stdout:
                raise RuntimeError(
                    f"StreamingStopsLeftmostBug must fail with LeftmostMatchesEarliestEnd violation (rc={neg.returncode})"
                )

        print("PASS: StreamingStops verified and StreamingStopsLeftmostBug counterexample confirmed.")
    elif not args.mutations:
        parser.error("provide --tlc-jar and/or --mutations")

    if args.mutations:
        cargo = [
            "cargo",
            "test",
            "--locked",
            "--release",
            "--manifest-path",
            str(ROOT / "helios/Cargo.toml"),
            "--features",
            "runtime-core,server",
            "--lib",
        ]
        if args.cargo_target_dir is not None:
            cargo.extend(["--target-dir", str(args.cargo_target_dir)])
        check_mutations(
            cargo,
            ROOT / "helios/src/server/stops.rs",
            "server::stops::",
            [
                (
                    "prefer_byte_match earliest-start tie-break bypass",
                    "    } else if cur_len == 0 || cand_len > cur_len || (cand_len == cur_len && cand_idx < cur_idx) {",
                    "    } else if cur_len == 0 || cand_len < cur_len || (cand_len == cur_len && cand_idx < cur_idx) {",
                ),
                (
                    "token stop match_len slice bypass",
                    "            let emit_end = self.held.len() - match_len;",
                    "            let emit_end = self.held.len();",
                ),
                (
                    "string stop suffix retention bypass",
                    "        let retain = usize::from(automaton.states[usize::from(state)].depth);",
                    "        let retain = 0usize;",
                ),
            ],
        )
        print("PASS: All streaming-stop guard mutations killed.")


if __name__ == "__main__":
    main()
