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


def stage_disposable_workspace(tmp_root: Path) -> Path:
    """Copy helios into a disposable directory with read-only links to repository siblings."""
    for entry in ROOT.iterdir():
        if entry.name in {".git", "helios", "target"}:
            continue
        (tmp_root / entry.name).symlink_to(entry, target_is_directory=entry.is_dir())
    dst_helios = tmp_root / "helios"
    shutil.copytree(
        ROOT / "helios",
        dst_helios,
        ignore=shutil.ignore_patterns("target"),
    )
    return dst_helios


def extract_failure_summary(output: str) -> str:
    for line in output.splitlines():
        stripped = line.strip()
        if "panicked at" in stripped or "assertion" in stripped:
            return stripped
    return ""


def check_mutations(
    cargo_base: list[str],
    workdir: Path,
    target_file: Path,
    mutations: list[tuple[str, str, str, str, str]],
) -> None:
    original = target_file.read_text()
    verified_baselines: set[str] = set()
    for _category, _label, test_filter, _needle, _replacement in mutations:
        if test_filter in verified_baselines:
            continue
        baseline = subprocess.run(
            cargo_base + [test_filter],
            cwd=workdir,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=900,
        )
        if baseline.returncode != 0 or "test result: ok." not in baseline.stdout:
            raise RuntimeError(
                f"Baseline test {test_filter} failed before mutations:\n{baseline.stdout[-2000:]}"
            )
        verified_baselines.add(test_filter)

    for category, label, test_filter, needle, replacement in mutations:
        if needle not in original:
            raise RuntimeError(f"Mutation anchor not found in {target_file}: {label}")
        target_file.write_text(original.replace(needle, replacement, 1))
        try:
            proc = subprocess.run(
                cargo_base + [test_filter],
                cwd=workdir,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=900,
            )
            if proc.returncode == 0 or "test result: FAILED." not in proc.stdout:
                raise RuntimeError(
                    f"MUTANT NOT KILLED BY TEST ({category}: {label}, rc={proc.returncode}):\n"
                    f"{proc.stdout[-2000:]}"
                )
            detail = extract_failure_summary(proc.stdout)
            suffix = f" ({detail})" if detail else ""
            print(f"KILLED [{category}] mutant: {label}{suffix}", flush=True)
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
        with tempfile.TemporaryDirectory(prefix="helios-stops-mut-") as tmp:
            tmp_root = Path(tmp)
            staged_helios = stage_disposable_workspace(tmp_root)
            target_dir = (
                args.cargo_target_dir.resolve()
                if args.cargo_target_dir is not None
                else tmp_root / "target"
            )
            cargo = [
                "cargo",
                "test",
                "--locked",
                "--release",
                "--manifest-path",
                str(staged_helios / "Cargo.toml"),
                "--target-dir",
                str(target_dir),
                "--features",
                "runtime-core,server",
                "--lib",
            ]
            check_mutations(
                cargo,
                tmp_root,
                staged_helios / "src/server/stops.rs",
                [
                    (
                        "matching-algorithm",
                        "prefer_byte_match earliest-start tie-break bypass",
                        "server::stops::",
                        "    } else if cur_len == 0 || cand_len > cur_len || (cand_len == cur_len && cand_idx < cur_idx) {",
                        "    } else if cur_len == 0 || cand_len < cur_len || (cand_len == cur_len && cand_idx < cur_idx) {",
                    ),
                    (
                        "matching-algorithm",
                        "token stop match_len slice bypass",
                        "server::stops::",
                        "            let emit_end = self.held.len() - match_len;",
                        "            let emit_end = self.held.len();",
                    ),
                    (
                        "matching-algorithm",
                        "string stop suffix retention bypass",
                        "server::stops::",
                        "        let retain = usize::from(automaton.states[usize::from(state)].depth);",
                        "        let retain = 0usize;",
                    ),
                    (
                        "admission-guard",
                        "validate_token_sequences vocabulary upper-bound off-by-one",
                        "server::runtime::phase_tests::worker_admit_isolates_admission_and_stop_matcher_failures_without_killing_worker",
                        "|| sequence.iter().any(|token| *token as usize >= vocabulary)",
                        "|| sequence.iter().any(|token| *token as usize > vocabulary)",
                    ),
                ],
            )
        print(
            "PASS: All 4 streaming-stop mutations killed (3 matching-algorithm, 1 admission-guard) in disposable copy."
        )


if __name__ == "__main__":
    main()
