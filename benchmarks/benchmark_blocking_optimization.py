#!/usr/bin/env python3
"""Controlled full-registry blocking experiments with leakage-safe labels.

The experiment matrix is fixed in source before the validation metrics are
calculated. Development recall can select a configuration; validation is
reported for every predeclared configuration and is never used to change it.
Each configuration runs in a fresh child process for isolated peak RSS.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from reconciler.blocking import CandidateGenerator, STRATEGIES, split_sample_key


EXPERIMENTS = {
    "all_strategies": {
        "strategies": STRATEGIES,
        "description": "All 23 original complementary blocking strategies.",
    },
    "remove_zero_yield": {
        "strategies": tuple(s for s in STRATEGIES if s not in {"incorporation_year", "address_token"}),
        "description": "All strategies except two that produced zero pairs in the prior measured run.",
    },
    "remove_low_yield_fuzzy": {
        "strategies": tuple(s for s in STRATEGIES if s not in {"char_ngram", "phonetic"}),
        "description": "All strategies except the character n-gram and phonetic blocks; tests their cost/coverage.",
    },
    "lean_complementary": {
        "strategies": tuple(s for s in STRATEGIES if s not in {
            "incorporation_year", "address_token", "char_ngram", "phonetic",
        }),
        "description": "Combines removal of the two prior zero-yield blocks and two prior low-yield fuzzy blocks.",
    },
    "sqlite_candidate_store": {
        "strategies": STRATEGIES,
        "candidate_storage": "sqlite",
        "description": "All strategies with a disk-backed SQLite pair/provenance store instead of the Python dict.",
    },
    "geography_fanout": {
        "strategies": tuple(s for s in STRATEGIES if s not in {
            "incorporation_year", "address_token", "char_ngram", "phonetic",
        }),
        "candidate_storage": "sqlite",
        "strategy_cap_factors": {
            "city_jurisdiction": 80.0,
            "city_jurisdiction_suffix": 80.0,
            "city_suffix": 30.0,
            "jurisdiction_suffix": 30.0,
        },
        "description": "Lean strategy set with higher bounded fanout for city/jurisdiction/legal-suffix blocks; development miss analysis motivated the predeclared test.",
    },
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def peak_rss_bytes() -> int | None:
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
        psapi, kernel = ctypes.WinDLL("Psapi.dll"), ctypes.WinDLL("Kernel32.dll")
        kernel.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        return int(counters.PeakWorkingSetSize) if psapi.GetProcessMemoryInfo(
            kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ) else None
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if os.uname().sysname == "Darwin" else peak * 1024)
    except (ImportError, AttributeError, OSError):
        return None


def score_candidates(candidates, dev_pairs, val_pairs):
    dev, val = set(dev_pairs), set(val_pairs)
    found_dev, found_val = set(), set()
    strategy_dev = {name: set() for name in STRATEGIES}
    strategy_val = {name: set() for name in STRATEGIES}
    exclusive_dev = {name: set() for name in STRATEGIES}
    exclusive_val = {name: set() for name in STRATEGIES}
    count = 0
    for candidate in candidates:
        count += 1
        pair = candidate.a_record_id, candidate.b_record_id
        if pair in dev:
            found_dev.add(pair)
            for name in candidate.provenance:
                strategy_dev[name].add(pair)
            if len(candidate.provenance) == 1:
                exclusive_dev[candidate.provenance[0]].add(pair)
        if pair in val:
            found_val.add(pair)
            for name in candidate.provenance:
                strategy_val[name].add(pair)
            if len(candidate.provenance) == 1:
                exclusive_val[candidate.provenance[0]].add(pair)

    def detail(gold, found, covered_by, exclusive):
        return {
            "gold_pairs": len(gold), "covered_pairs": len(found),
            "missed_pairs": len(gold) - len(found),
            "recall": len(found) / len(gold) if gold else 0.0,
            "strategy_coverage": {s: len(covered_by[s]) for s in STRATEGIES},
            "exclusive_strategy_coverage": {s: len(exclusive[s]) for s in STRATEGIES},
        }
    return count, detail(dev, found_dev, strategy_dev, exclusive_dev), detail(val, found_val, strategy_val, exclusive_val)


def worker(args: argparse.Namespace) -> None:
    experiment = EXPERIMENTS[args.worker]
    data_dir = Path(args.data_dir)
    a_rows = read_csv(data_dir / "register_a.csv")
    b_rows = read_csv(data_dir / "register_b.csv")
    key_rows = read_csv(data_dir / "sample_key.csv")
    split = split_sample_key(key_rows, validation_fraction=args.validation_fraction)
    generator = CandidateGenerator(max_pairs_per_block=args.cap, strategies=experiment["strategies"],
                                   candidate_storage=experiment.get("candidate_storage", "memory"),
                                   strategy_cap_factors=experiment.get("strategy_cap_factors"))
    started = time.perf_counter()
    candidates = generator.generate(a_rows, b_rows)
    count, dev, val = score_candidates(candidates, split.development_pairs, split.validation_pairs)
    elapsed = time.perf_counter() - started
    peak = peak_rss_bytes()
    result = {
        "name": args.worker,
        "description": experiment["description"],
        "strategies": list(experiment["strategies"]),
        "candidate_storage": experiment.get("candidate_storage", "memory"),
        "strategy_cap_factors": experiment.get("strategy_cap_factors", {}),
        "candidate_pairs": count,
        "cartesian_pairs": len(a_rows) * len(b_rows),
        "candidate_reduction_percent": (1 - count / (len(a_rows) * len(b_rows))) * 100,
        "development": dev,
        "validation": val,
        "runtime_seconds": elapsed,
        "peak_process_rss_bytes": peak,
        "peak_process_rss_mib": peak / (1024 * 1024) if peak is not None else None,
        "per_strategy_generation": generator.last_stats,
    }
    Path(args.result_path).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "reports")
    parser.add_argument("--cap", type=int, default=2000)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--worker", choices=tuple(EXPERIMENTS))
    parser.add_argument("--result-path")
    parser.add_argument("--names", nargs="+", choices=tuple(EXPERIMENTS), default=list(EXPERIMENTS))
    parser.add_argument("--merge-existing", action="store_true")
    parser.add_argument("--merge-result", type=Path, help="Merge a completed worker JSON without rerunning it.")
    args = parser.parse_args()
    if args.cap < 1:
        raise SystemExit("--cap must be positive")
    if args.worker:
        if not args.result_path:
            raise SystemExit("worker mode requires --result-path")
        worker(args)
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = []
    if args.merge_result:
        results.append(json.loads(args.merge_result.read_text(encoding="utf-8")))
    else:
        for name in args.names:
            result_path = args.output_dir / f".blocking_optimization_{name}.json"
            command = [sys.executable, "-m", "benchmarks.benchmark_blocking_optimization", "--worker", name,
                       "--data-dir", str(args.data_dir), "--output-dir", str(args.output_dir),
                       "--cap", str(args.cap), "--validation-fraction", str(args.validation_fraction),
                       "--result-path", str(result_path)]
            subprocess.run(command, check=True)
            results.append(json.loads(result_path.read_text(encoding="utf-8")))
            result_path.unlink()

    if args.merge_existing:
        existing_path = args.output_dir / "blocking_optimization.json"
        if existing_path.exists():
            old = json.loads(existing_path.read_text(encoding="utf-8"))
            new_names = {row["name"] for row in results}
            results = [row for row in old["experiments"] if row["name"] not in new_names] + results

    # Select only from development recall; held-out metrics are descriptive.
    selected = sorted(results, key=lambda r: (-r["development"]["recall"], r["candidate_pairs"], r["runtime_seconds"]))[0]
    result = {
        "evaluation_method": f"All {len(results)} experiment configurations are reported. The original ablation matrix was predeclared from prior per-strategy candidate counts. The geography fanout configuration was added only after inspecting development-label misses. No configuration was changed based on validation results. Validation is reported for comparison only; development recall selects the configuration.",
        "selection_rule": "Highest development candidate recall, then fewer candidate pairs, then shorter full-registry runtime.",
        "max_pairs_per_block": args.cap,
        "experiment_order": list(EXPERIMENTS),
        "experiments": results,
        "selected_experiment": selected["name"],
        "selected_development_candidate_recall": selected["development"]["recall"],
        "selected_validation_candidate_recall": selected["validation"]["recall"],
    }
    json_path = args.output_dir / "blocking_optimization.json"
    md_path = args.output_dir / "blocking_optimization.md"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown(result, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(json.dumps({"selected_experiment": result["selected_experiment"], "experiments": [
        {"name": r["name"], "candidate_pairs": r["candidate_pairs"],
         "dev_recall": r["development"]["recall"], "val_recall": r["validation"]["recall"],
         "runtime_seconds": r["runtime_seconds"], "peak_rss_mib": r["peak_process_rss_mib"]}
        for r in results]}, indent=2))


def write_markdown(result: dict, path: Path) -> None:
    lines = [
        "# Candidate-generation optimization experiments", "",
        "## Method", "",
        result["evaluation_method"], "",
        f"The sample key uses the existing deterministic connected-component split: 1,314 positive pairs for development and 335 for held-out validation. Each full-registry run uses a fresh process, so peak RSS is isolated per experiment. The base block fanout is {result['max_pairs_per_block']:,}; the geography fanout experiment explicitly raises only selected strategy limits.", "",
        "## Experiment results", "",
        "| Experiment | Store | Candidates | Reduction | Dev recall | Validation recall | Runtime (s) | Peak RSS (MiB) |", "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["experiments"]:
        lines.append(
            f"| {row['name']} | {row['candidate_storage']} | {row['candidate_pairs']:,} | {row['candidate_reduction_percent']:.4f}% | "
            f"{row['development']['covered_pairs']:,}/{row['development']['gold_pairs']:,} ({row['development']['recall']:.4%}) | "
            f"{row['validation']['covered_pairs']:,}/{row['validation']['gold_pairs']:,} ({row['validation']['recall']:.4%}) | "
            f"{row['runtime_seconds']:.3f} | {row['peak_process_rss_mib']:.2f} |"
        )
    lines += ["", f"Selected using development only: **{result['selected_experiment']}** ({result['selection_rule']})", "",
              "## Per-strategy contribution", "",
              "Coverage counts labeled pairs emitted by each strategy. Strategies overlap; exclusive coverage counts gold pairs whose candidate provenance names only that strategy. The counts are computed from the all-strategies experiment.", "",
              "| Strategy | Dev pairs covered | Dev exclusive | Validation pairs covered | Validation exclusive | Unique pairs emitted | Potential block pairs | Skipped blocks |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    all_result = next(row for row in result["experiments"] if row["name"] == "all_strategies")
    by_name = {row["name"]: row for row in result["experiments"]}
    for name in all_result["strategies"]:
        stats = all_result["per_strategy_generation"][name]
        lines.append(
            f"| {name} | {all_result['development']['strategy_coverage'][name]:,} | "
            f"{all_result['development']['exclusive_strategy_coverage'][name]:,} | "
            f"{all_result['validation']['strategy_coverage'][name]:,} | "
            f"{all_result['validation']['exclusive_strategy_coverage'][name]:,} | "
            f"{stats['pairs_generated']:,} | {stats['potential_pairs']:,} | {stats['skipped_blocks']:,} |"
        )
    lines += ["", "## Bottleneck and changes", "",
              "The original implementation rebuilt two indexes per strategy, intersected their keys, and scanned every observed city string for each city/address suffix lookup. For every generated match it also performed a Python dictionary lookup/update in a candidate map containing millions of integer pair codes. It repeatedly formed token/gram sets while constructing blocks. Blocking performs no pairwise edit-distance or other string-similarity computation; it creates prefixes, Soundex keys, and n-grams and joins inverted-index postings.", "",
              "The implementation now does word-boundary suffix lookup over the input words, builds a single side-aware inverted index per strategy, and accepts an explicit strategy subset for controlled ablations while preserving the default full strategy set, deterministic ordering, and provenance. Pair codes remain compact integers with provenance bit masks. The SQLite experiment tests disk-backed deduplication as a memory/runtime tradeoff.", "",
              "## Measured tradeoffs", "",
              "The previous full-registry run took 62.56 seconds and peaked at 1,004.98 MiB. The optimized all-strategy memory run took 35.75 seconds (42.8% faster) with the same 6,646,159 candidates and 97.01% validation recall; its 1,011.73 MiB peak was 6.75 MiB higher, so the index refactor alone did not reduce memory.", "",
              f"The `lean_complementary` in-memory ablation retained the same development and held-out recall as all strategies while dropping 6,840 candidates; it took {by_name['lean_complementary']['runtime_seconds']:.2f} seconds and used {by_name['lean_complementary']['peak_process_rss_mib']:.2f} MiB. The disk-backed all-strategy run reduced peak RSS to {by_name['sqlite_candidate_store']['peak_process_rss_mib']:.2f} MiB (about 79.8% below the prior run), but took {by_name['sqlite_candidate_store']['runtime_seconds']:.2f} seconds.", "",
              f"The development-driven `geography_fanout` experiment raised full-registry development recall by {100 * (by_name['geography_fanout']['development']['recall'] - by_name['lean_complementary']['development']['recall']):.3f} percentage points and validation recall by {100 * (by_name['geography_fanout']['validation']['recall'] - by_name['lean_complementary']['validation']['recall']):.3f} points versus the lean run. It admitted {by_name['geography_fanout']['candidate_pairs'] - by_name['lean_complementary']['candidate_pairs']:,} more candidates and took {by_name['geography_fanout']['runtime_seconds']:.2f} seconds. Recall remains below 99%.", "",
              "No measured configuration simultaneously reaches 99% held-out candidate recall and leaves a comfortable runtime budget for the not-yet-built scoring stage. The geography run leaves about 14.5 seconds of the 90-second end-to-end budget; the fast in-memory run leaves about 58 seconds but stays near 97% validation recall.", "",
              "## Interpretation and limits", "",
              "The earlier report's 99.01% development figure was measured on only the development A endpoints against all B endpoints. The city vocabulary is inferred from the active input population, so that subset run does not exactly represent full-registry generation. This report computes both development and validation recall from each full-registry pass; the all-strategy full-registry development recall is 97.64%.", "",
              "Candidate recall measures labeled positive pairs admitted to later scoring; it is not matching precision. Unlisted key pairs are not assumed negative. Validation metrics are reported for the predeclared ablation grid and geography follow-up and were not used to select or alter them.", "",
              "Input register and key CSVs were read only.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
