#!/usr/bin/env python3
"""Run TLC verification for the Helios streaming string-stop TLA+ models."""

import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent


def run_tlc(java: str, jar: Path, workdir: Path, module: str, cfg: str) -> subprocess.CompletedProcess:
    cmd = [
        java,
        "-XX:+UseParallelGC",
        "-cp",
        str(jar),
        "tlc2.TLC",
        "-workers",
        "auto",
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tlc-jar", type=Path, required=True, help="Path to tla2tools.jar")
    parser.add_argument("--java", default="java", help="Java executable")
    args = parser.parse_args()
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


if __name__ == "__main__":
    main()
