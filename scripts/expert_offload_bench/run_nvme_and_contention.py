#!/usr/bin/env python3
"""NVMe O_DIRECT + io_uring sweep and concurrent GPU H2D DMA contention harness.

Tests single Gen5 NVMe (/) and striped 8-drive Gen5 RAID0 (/data) using fio
with io_uring, O_DIRECT, fixed buffers, and registered files, then measures
bidirectional interference against continuous cuMemcpyHtoDAsync on GPU 0.

Probe files are capped at 4 GiB each and unconditionally deleted in a finally block.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


SLABS = [
    ("2.34MiB", "2400k", 2457600),
    ("12.0MiB", "12m", 12582912),
    ("16.875MiB", "17280k", 17694720),
]

IODEPTHS = [1, 4, 8, 16, 32]


def run_cmd(
    cmd: list[str], env: dict[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        env=env,
        text=True,
        capture_output=True,
        check=check,
    )


def parse_fio_json(raw_stdout: str) -> dict[str, Any]:
    # fio occasionally prefixes warnings before the JSON object; slice from first '{'.
    idx = raw_stdout.find("{")
    if idx < 0:
        raise ValueError(f"No JSON found in fio output:\n{raw_stdout[:500]}")
    data = json.loads(raw_stdout[idx:])
    job = data["jobs"][0]
    rd = job["read"]
    bw_bytes = float(rd["bw_bytes"])
    pcts = rd.get("clat_ns", {}).get("percentile", {})

    def get_pct_us(key: str) -> float:
        for k, v in pcts.items():
            if k.startswith(key):
                return float(v) / 1000.0
        return 0.0

    return {
        "bw_bytes_s": bw_bytes,
        "mb_s": bw_bytes / 1e6,
        "mib_s": bw_bytes / (1024.0 * 1024.0),
        "gb_s": bw_bytes / 1e9,
        "iops": float(rd["iops"]),
        "io_bytes": int(rd["io_bytes"]),
        "runtime_ms": int(rd["runtime"]),
        "clat_mean_us": float(rd["clat_ns"]["mean"]) / 1000.0,
        "clat_min_us": float(rd["clat_ns"]["min"]) / 1000.0,
        "clat_max_us": float(rd["clat_ns"]["max"]) / 1000.0,
        "clat_p50_us": get_pct_us("50."),
        "clat_p95_us": get_pct_us("95."),
        "clat_p99_us": get_pct_us("99."),
        "usr_cpu_pct": float(job.get("usr_cpu", 0.0)),
        "sys_cpu_pct": float(job.get("sys_cpu", 0.0)),
    }


def init_probe_file(path: Path, size_gib: int = 4) -> dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    usage = shutil.disk_usage(path.parent)
    min_required = (size_gib + 6) * (1024**3)
    if usage.free < min_required:
        raise RuntimeError(
            f"Insufficient free space on {path.parent}: "
            f"{usage.free / (1024**3):.2f} GiB free, need >= {min_required / (1024**3):.2f} GiB"
        )
    if path.exists():
        path.unlink()

    print(
        f"[init] Writing {size_gib} GiB non-zero O_DIRECT probe file at {path}...",
        file=sys.stderr,
        flush=True,
    )
    cmd = [
        "fio",
        "--name=init_fill",
        f"--filename={path}",
        "--ioengine=io_uring",
        "--direct=1",
        "--rw=write",
        "--bs=4m",
        "--iodepth=32",
        f"--size={size_gib}G",
        "--refill_buffers=1",
        "--output-format=json",
    ]
    t0 = time.monotonic()
    cp = run_cmd(cmd)
    dt = time.monotonic() - t0
    actual_size = path.stat().st_size
    assert actual_size == size_gib * (1024**3), f"Unexpected size: {actual_size}"
    print(
        f"[init] Wrote {actual_size} bytes in {dt:.2f}s "
        f"({actual_size / dt / 1e9:.2f} GB/s)",
        file=sys.stderr,
        flush=True,
    )
    return {
        "path": str(path),
        "size_bytes": actual_size,
        "init_sec": round(dt, 3),
        "init_write_gb_s": round(actual_size / dt / 1e9, 3),
    }


def run_fio_read(
    path: Path,
    bs: str,
    iodepth: int,
    numjobs: int,
    ramp_sec: int,
    runtime_sec: int,
    raw_out_path: Path,
    fixedbufs: bool = True,
) -> tuple[dict[str, Any], bool]:
    cmd = [
        "fio",
        "--name=randread_probe",
        f"--filename={path}",
        "--ioengine=io_uring",
        "--direct=1",
        f"--fixedbufs={1 if fixedbufs else 0}",
        "--registerfiles=1",
        "--rw=randread",
        f"--bs={bs}",
        f"--iodepth={iodepth}",
        f"--numjobs={numjobs}",
        "--group_reporting=1",
        "--time_based=1",
        f"--ramp_time={ramp_sec}",
        f"--runtime={runtime_sec}",
        "--randrepeat=0",
        "--percentile_list=50:95:99",
        "--output-format=json",
    ]
    cp = run_cmd(cmd, check=False)
    used_fixedbufs = fixedbufs
    if cp.returncode != 0 and fixedbufs:
        print(
            f"[warn] fio fixedbufs=1 failed for bs={bs} qd={iodepth} jobs={numjobs}: "
            f"{cp.stderr.strip()[:200]}; retrying with fixedbufs=0",
            file=sys.stderr,
            flush=True,
        )
        used_fixedbufs = False
        cmd = [c if not c.startswith("--fixedbufs=") else "--fixedbufs=0" for c in cmd]
        cp = run_cmd(cmd, check=True)
    elif cp.returncode != 0:
        raise RuntimeError(
            f"fio failed (rc={cp.returncode}): {cp.stderr}\n{cp.stdout[:500]}"
        )

    raw_out_path.write_text(cp.stdout)
    return parse_fio_json(cp.stdout), used_fixedbufs


def run_gpu_continuous_h2d(
    gpu_bin: Path,
    slab_bytes: int,
    start_epoch: float,
    ramp_sec: float,
    measure_sec: float,
    tail_sec: float,
    out_json: Path,
) -> dict[str, Any]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    cmd = [
        str(gpu_bin),
        "--mode",
        "continuous-h2d",
        "--slab-bytes",
        str(slab_bytes),
        "--start-epoch",
        f"{start_epoch:.6f}",
        "--ramp-sec",
        f"{ramp_sec:.3f}",
        "--measure-sec",
        f"{measure_sec:.3f}",
        "--tail-sec",
        f"{tail_sec:.3f}",
        "--output",
        str(out_json),
    ]
    cp = run_cmd(cmd, env=env)
    return json.loads(cp.stdout)


def run_concurrent_nvme_and_gpu(
    gpu_bin: Path,
    target_name: str,
    probe_path: Path,
    slab_label: str,
    bs: str,
    slab_bytes: int,
    iodepth: int,
    numjobs: int,
    raw_dir: Path,
    ramp_sec: int = 2,
    measure_sec: int = 8,
) -> dict[str, Any]:
    start_epoch = time.time() + 1.2
    tag = f"conc_{target_name}_{bs}_qd{iodepth}_j{numjobs}"
    gpu_json_path = raw_dir / f"{tag}_gpu.json"
    fio_json_path = raw_dir / f"{tag}_fio.json"

    env_gpu = os.environ.copy()
    env_gpu["CUDA_VISIBLE_DEVICES"] = "0"
    gpu_cmd = [
        str(gpu_bin),
        "--mode",
        "continuous-h2d",
        "--slab-bytes",
        str(slab_bytes),
        "--start-epoch",
        f"{start_epoch:.6f}",
        "--ramp-sec",
        str(ramp_sec),
        "--measure-sec",
        str(measure_sec),
        "--tail-sec",
        "1.0",
        "--output",
        str(gpu_json_path),
    ]
    gpu_proc = subprocess.Popen(
        gpu_cmd, env=env_gpu, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )

    # Sleep until shared start_epoch so fio and GPU DMA ramp and measure together.
    delay = start_epoch - time.time()
    if delay > 0:
        time.sleep(delay)

    fio_res, used_fixedbufs = run_fio_read(
        path=probe_path,
        bs=bs,
        iodepth=iodepth,
        numjobs=numjobs,
        ramp_sec=ramp_sec,
        runtime_sec=measure_sec,
        raw_out_path=fio_json_path,
        fixedbufs=True,
    )

    gpu_stdout, gpu_stderr = gpu_proc.communicate(timeout=60)
    if gpu_proc.returncode != 0:
        raise RuntimeError(
            f"GPU continuous-h2d failed (rc={gpu_proc.returncode}): {gpu_stderr}"
        )
    gpu_res = json.loads(gpu_stdout)

    return {
        "target": target_name,
        "slab_label": slab_label,
        "bs": bs,
        "slab_bytes": slab_bytes,
        "iodepth": iodepth,
        "numjobs": numjobs,
        "fixedbufs": used_fixedbufs,
        "fio": fio_res,
        "gpu_h2d": gpu_res,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        required=True,
        help="Directory for JSON/CSV artifacts and temporary single-NVMe probe file.",
    )
    parser.add_argument(
        "--gpu-bin",
        type=Path,
        required=True,
        help="Path to compiled pcie_dma_vs_sm_zerocopy binary.",
    )
    parser.add_argument(
        "--raid-probe-dir",
        type=Path,
        default=Path("/data/flare-tmp-offload-probe"),
        help="Temporary directory on /data RAID0 for 4 GiB probe file (removed after test).",
    )
    parser.add_argument("--ramp-sec", type=int, default=1)
    parser.add_argument("--runtime-sec", type=int, default=5)
    parser.add_argument("--conc-ramp-sec", type=int, default=2)
    parser.add_argument("--conc-runtime-sec", type=int, default=8)
    args = parser.parse_args()

    art_dir: Path = args.artifact_dir
    raw_dir = art_dir / "fio_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    single_probe = art_dir / "nvme_single.bin"
    raid_probe = args.raid_probe_dir / "nvme_raid.bin"

    results: dict[str, Any] = {
        "probe_size_gib": 4,
        "isolated_ramp_sec": args.ramp_sec,
        "isolated_runtime_sec": args.runtime_sec,
        "contention_ramp_sec": args.conc_ramp_sec,
        "contention_runtime_sec": args.conc_runtime_sec,
        "init_info": {},
        "nvme_isolated": [],
        "gpu_h2d_isolated_continuous": {},
        "concurrent_nvme_plus_gpu_h2d": [],
    }

    try:
        # 1. Initialize 4 GiB non-zero files on both targets.
        results["init_info"]["nvme_single"] = init_probe_file(single_probe, 4)
        results["init_info"]["nvme_raid"] = init_probe_file(raid_probe, 4)

        # 2. Isolated NVMe io_uring sweeps.
        targets = [
            ("nvme_single", single_probe, "/ (Samsung SSD 9100 PRO 2TB, ext4)"),
            ("nvme_raid", raid_probe, "/data (8-drive Gen5 RAID0 /dev/md0, xfs)"),
        ]

        iso_lookup: dict[tuple[str, str, int, int], dict[str, Any]] = {}

        for t_name, t_path, t_desc in targets:
            for slab_label, bs, slab_bytes in SLABS:
                for qd in IODEPTHS:
                    print(
                        f"[iso-nvme] {t_name} bs={bs} iodepth={qd} numjobs=1...",
                        file=sys.stderr,
                        flush=True,
                    )
                    raw_out = raw_dir / f"iso_{t_name}_{bs}_qd{qd}_j1.json"
                    fio_res, used_fb = run_fio_read(
                        path=t_path,
                        bs=bs,
                        iodepth=qd,
                        numjobs=1,
                        ramp_sec=args.ramp_sec,
                        runtime_sec=args.runtime_sec,
                        raw_out_path=raw_out,
                        fixedbufs=True,
                    )
                    entry = {
                        "target": t_name,
                        "target_desc": t_desc,
                        "slab_label": slab_label,
                        "bs": bs,
                        "slab_bytes": slab_bytes,
                        "iodepth": qd,
                        "numjobs": 1,
                        "fixedbufs": used_fb,
                        **fio_res,
                    }
                    results["nvme_isolated"].append(entry)
                    iso_lookup[(t_name, bs, qd, 1)] = entry

        # Multi-ring saturation check on 8-drive RAID0 (4 jobs x iodepth=8 = 32 in-flight).
        for slab_label, bs, slab_bytes in SLABS:
            print(
                f"[iso-nvme] nvme_raid bs={bs} iodepth=8 numjobs=4 (multi-ring peak)...",
                file=sys.stderr,
                flush=True,
            )
            raw_out = raw_dir / f"iso_nvme_raid_{bs}_qd8_j4.json"
            fio_res, used_fb = run_fio_read(
                path=raid_probe,
                bs=bs,
                iodepth=8,
                numjobs=4,
                ramp_sec=args.ramp_sec,
                runtime_sec=args.runtime_sec,
                raw_out_path=raw_out,
                fixedbufs=True,
            )
            entry = {
                "target": "nvme_raid",
                "target_desc": "/data (8-drive Gen5 RAID0 /dev/md0, xfs)",
                "slab_label": slab_label,
                "bs": bs,
                "slab_bytes": slab_bytes,
                "iodepth": 8,
                "numjobs": 4,
                "fixedbufs": used_fb,
                **fio_res,
            }
            results["nvme_isolated"].append(entry)
            iso_lookup[("nvme_raid", bs, 8, 4)] = entry

        # 3. Matched isolated GPU 0 continuous H2D baselines (same 2s ramp + 8s window).
        for slab_label, bs, slab_bytes in SLABS:
            print(
                f"[iso-gpu] continuous-h2d slab={slab_label} ({slab_bytes} B)...",
                file=sys.stderr,
                flush=True,
            )
            gpu_iso = run_gpu_continuous_h2d(
                gpu_bin=args.gpu_bin,
                slab_bytes=slab_bytes,
                start_epoch=time.time() + 0.5,
                ramp_sec=float(args.conc_ramp_sec),
                measure_sec=float(args.conc_runtime_sec),
                tail_sec=1.0,
                out_json=raw_dir / f"iso_gpu_h2d_{bs}.json",
            )
            results["gpu_h2d_isolated_continuous"][bs] = gpu_iso

        # 4. Concurrent NVMe io_uring + GPU 0 cuMemcpyHtoDAsync contention tests.
        contention_cases = [
            ("nvme_single", single_probe, 16, 1),
            ("nvme_raid", raid_probe, 32, 1),
            ("nvme_raid", raid_probe, 8, 4),
        ]

        for t_name, t_path, qd, nj in contention_cases:
            for slab_label, bs, slab_bytes in SLABS:
                print(
                    f"[contention] {t_name} bs={bs} qd={qd} j={nj} + GPU 0 H2D...",
                    file=sys.stderr,
                    flush=True,
                )
                c = run_concurrent_nvme_and_gpu(
                    gpu_bin=args.gpu_bin,
                    target_name=t_name,
                    probe_path=t_path,
                    slab_label=slab_label,
                    bs=bs,
                    slab_bytes=slab_bytes,
                    iodepth=qd,
                    numjobs=nj,
                    raw_dir=raw_dir,
                    ramp_sec=args.conc_ramp_sec,
                    measure_sec=args.conc_runtime_sec,
                )

                nvme_iso = iso_lookup[(t_name, bs, qd, nj)]
                gpu_iso = results["gpu_h2d_isolated_continuous"][bs]

                c["nvme_bw_change_pct"] = round(
                    ((c["fio"]["mb_s"] - nvme_iso["mb_s"]) / nvme_iso["mb_s"]) * 100.0,
                    3,
                )
                c["nvme_p50_lat_change_pct"] = round(
                    (
                        (c["fio"]["clat_p50_us"] - nvme_iso["clat_p50_us"])
                        / nvme_iso["clat_p50_us"]
                    )
                    * 100.0,
                    3,
                )
                c["nvme_p99_lat_change_pct"] = round(
                    (
                        (c["fio"]["clat_p99_us"] - nvme_iso["clat_p99_us"])
                        / nvme_iso["clat_p99_us"]
                    )
                    * 100.0,
                    3,
                )
                c["gpu_h2d_bw_change_pct"] = round(
                    (
                        (c["gpu_h2d"]["sustained_gb_s"] - gpu_iso["sustained_gb_s"])
                        / gpu_iso["sustained_gb_s"]
                    )
                    * 100.0,
                    3,
                )
                c["gpu_h2d_p50_lat_change_pct"] = round(
                    (
                        (
                            c["gpu_h2d"]["latency_us"]["p50_us"]
                            - gpu_iso["latency_us"]["p50_us"]
                        )
                        / gpu_iso["latency_us"]["p50_us"]
                    )
                    * 100.0,
                    3,
                )
                c["gpu_h2d_p99_lat_change_pct"] = round(
                    (
                        (
                            c["gpu_h2d"]["latency_us"]["p99_us"]
                            - gpu_iso["latency_us"]["p99_us"]
                        )
                        / gpu_iso["latency_us"]["p99_us"]
                    )
                    * 100.0,
                    3,
                )
                results["concurrent_nvme_plus_gpu_h2d"].append(c)

        # Save consolidated JSON and CSV summaries.
        out_json = art_dir / "nvme_and_contention.json"
        out_json.write_text(json.dumps(results, indent=2))

        iso_csv = art_dir / "nvme_isolated.csv"
        with iso_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "target",
                    "slab_label",
                    "bs",
                    "slab_bytes",
                    "iodepth",
                    "numjobs",
                    "fixedbufs",
                    "mb_s",
                    "gb_s",
                    "iops",
                    "clat_p50_us",
                    "clat_p95_us",
                    "clat_p99_us",
                    "clat_mean_us",
                ]
            )
            for row in results["nvme_isolated"]:
                writer.writerow(
                    [
                        row["target"],
                        row["slab_label"],
                        row["bs"],
                        row["slab_bytes"],
                        row["iodepth"],
                        row["numjobs"],
                        row["fixedbufs"],
                        f"{row['mb_s']:.2f}",
                        f"{row['gb_s']:.3f}",
                        f"{row['iops']:.2f}",
                        f"{row['clat_p50_us']:.2f}",
                        f"{row['clat_p95_us']:.2f}",
                        f"{row['clat_p99_us']:.2f}",
                        f"{row['clat_mean_us']:.2f}",
                    ]
                )

        conc_csv = art_dir / "nvme_gpu_contention.csv"
        with conc_csv.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "target",
                    "slab_label",
                    "bs",
                    "iodepth",
                    "numjobs",
                    "nvme_conc_mb_s",
                    "nvme_bw_change_pct",
                    "nvme_p50_us",
                    "nvme_p95_us",
                    "nvme_p99_us",
                    "nvme_p50_change_pct",
                    "gpu_h2d_conc_gb_s",
                    "gpu_h2d_bw_change_pct",
                    "gpu_h2d_p50_us",
                    "gpu_h2d_p95_us",
                    "gpu_h2d_p99_us",
                    "gpu_h2d_p50_change_pct",
                ]
            )
            for c in results["concurrent_nvme_plus_gpu_h2d"]:
                writer.writerow(
                    [
                        c["target"],
                        c["slab_label"],
                        c["bs"],
                        c["iodepth"],
                        c["numjobs"],
                        f"{c['fio']['mb_s']:.2f}",
                        f"{c['nvme_bw_change_pct']:+.2f}",
                        f"{c['fio']['clat_p50_us']:.2f}",
                        f"{c['fio']['clat_p95_us']:.2f}",
                        f"{c['fio']['clat_p99_us']:.2f}",
                        f"{c['nvme_p50_lat_change_pct']:+.2f}",
                        f"{c['gpu_h2d']['sustained_gb_s']:.3f}",
                        f"{c['gpu_h2d_bw_change_pct']:+.2f}",
                        f"{c['gpu_h2d']['latency_us']['p50_us']:.2f}",
                        f"{c['gpu_h2d']['latency_us']['p95_us']:.2f}",
                        f"{c['gpu_h2d']['latency_us']['p99_us']:.2f}",
                        f"{c['gpu_h2d_p50_lat_change_pct']:+.2f}",
                    ]
                )

        print(f"[done] Wrote {out_json}, {iso_csv}, {conc_csv}", file=sys.stderr)
        return 0
    finally:
        for p in (single_probe, raid_probe):
            if p.exists():
                p.unlink()
                print(f"[cleanup] Removed {p}", file=sys.stderr, flush=True)
        if args.raid_probe_dir.exists():
            try:
                args.raid_probe_dir.rmdir()
                print(
                    f"[cleanup] Removed {args.raid_probe_dir}",
                    file=sys.stderr,
                    flush=True,
                )
            except OSError as exc:
                print(
                    f"[cleanup-warn] Could not rmdir {args.raid_probe_dir}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )


if __name__ == "__main__":
    raise SystemExit(main())
