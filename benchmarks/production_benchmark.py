#!/usr/bin/env python3
"""Repeatable full-registry benchmark for the label-free production path.

Each measured run uses a fresh child process so peak RSS is per-run, and runs
are sequential. No evaluation files or labels are opened by the worker.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def peak_rss_bytes() -> int | None:
    """Return process high-water resident memory, using native OS APIs."""
    if os.name == "nt":
        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == "darwin" else value * 1024)
    except (ImportError, AttributeError):
        return None


def current_cpu_affinity() -> list[int] | None:
    """Return Linux CPU IDs allowed to this process, if the OS exposes them."""
    getter = getattr(os, "sched_getaffinity", None)
    if getter is None:
        return None
    return sorted(int(cpu) for cpu in getter(0))


def worker(args: argparse.Namespace) -> dict:
    stages: dict[str, float] = {}
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    affinity = current_cpu_affinity()
    affinity_verified = affinity is not None and len(affinity) == 1
    if args.require_single_core and not affinity_verified:
        raise RuntimeError(
            "Single-core affinity was required, but the worker cannot verify an affinity set of exactly one CPU."
        )
    from reconciler.pipeline import run_pipeline

    result = run_pipeline(
        args.register_a,
        args.register_b,
        args.output,
        stage_callback=lambda name, seconds: stages.__setitem__(name, seconds),
    )
    wall = time.perf_counter() - started_wall
    cpu = time.process_time() - started_cpu
    result.update({
        "wall_seconds": wall,
        "process_cpu_seconds": cpu,
        "cpu_cores_utilized_estimate": cpu / wall if wall else None,
        "python_active_threads_at_end": threading.active_count(),
        "cpu_affinity_ids": affinity,
        "single_core_affinity_verified": affinity_verified,
        "peak_rss_bytes": peak_rss_bytes(),
        "stage_seconds": stages,
        "single_process_sequential": True,
    })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register-a", type=Path, default=ROOT / "data" / "register_a.csv")
    parser.add_argument("--register-b", type=Path, default=ROOT / "data" / "register_b.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "matches.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "production_benchmark.json")
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--require-single-core", action="store_true",
                        help="Fail unless each worker observes affinity to exactly one CPU.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(worker(args), sort_keys=True))
        return
    if args.runs < 1:
        parser.error("--runs must be at least 1")

    runs = []
    for run_index in range(args.runs):
        command = [
            sys.executable, str(Path(__file__).resolve()),
            "--worker", "--register-a", str(args.register_a.resolve()),
            "--register-b", str(args.register_b.resolve()),
            "--output", str(args.output.resolve()),
        ]
        if args.require_single_core:
            command.append("--require-single-core")
        completed = subprocess.run(command, cwd=ROOT, check=True, text=True,
                                   capture_output=True)
        measured = json.loads(completed.stdout)
        measured["run_index"] = run_index + 1
        measured["complete_run_under_90_seconds"] = measured["wall_seconds"] < 90.0
        runs.append(measured)
        print(json.dumps({"run_index": run_index + 1, "wall_seconds": measured["wall_seconds"],
                          "candidates": measured["candidate_pairs"], "scored": measured["scored_pairs"],
                          "output_records": measured["output_records"]}, sort_keys=True), flush=True)

    runtimes = [run["wall_seconds"] for run in runs]
    report = {
        "status": "completed",
        "measurement_scope": "Complete production pipeline from CSV loading through headerless matches.csv writing.",
        "runs_requested": args.runs,
        "runs_completed": len(runs),
        "summary": {
            "median_wall_seconds": statistics.median(runtimes),
            "min_wall_seconds": min(runtimes),
            "max_wall_seconds": max(runtimes),
            "all_runs_under_90_seconds": all(value < 90.0 for value in runtimes),
            "single_core_affinity_verified_all_runs": all(
                run["single_core_affinity_verified"] for run in runs
            ),
        },
        "runs": runs,
        "notes": [
            "Runs execute sequentially in fresh single-process workers; no multiprocessing or multithreading is used.",
            "CPU core utilization is process CPU seconds divided by wall seconds. Values near 1 indicate one saturated core.",
            "Peak RSS is per-worker high-water resident memory from the operating system.",
            "When requested, each worker must report exactly one Linux CPU in its process affinity set.",
            "The production worker does not open sample_key.csv or evaluation artifacts.",
        ],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], sort_keys=True))


if __name__ == "__main__":
    main()
