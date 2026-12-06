#!/usr/bin/env python3
"""Benchmark blocking on Problem A data with grouped dev/validation labels."""

from __future__ import annotations

import argparse
import csv
import ctypes
import json
import os
from pathlib import Path
import time

from reconciler.blocking import CandidateGenerator, recall_against_pair_sets, split_sample_key


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def candidate_stats(candidate_count: int, pair_space: int) -> dict[str, int | float]:
    ratio = candidate_count / pair_space if pair_space else 0.0
    return {
        "total_candidate_pairs": candidate_count,
        "cartesian_pair_space": pair_space,
        "candidate_ratio": ratio,
        "candidate_reduction_ratio": 1.0 - ratio,
        "candidate_reduction_percent": (1.0 - ratio) * 100,
    }


def peak_process_rss_bytes() -> int | None:
    """Return process peak resident memory using only platform stdlib APIs."""
    if os.name == "nt":
        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        psapi = ctypes.WinDLL("Psapi.dll")
        kernel32 = ctypes.WinDLL("Kernel32.dll")
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong
        ]
        psapi.GetProcessMemoryInfo.restype = ctypes.c_int
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else None
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if os.uname().sysname == "Darwin" else peak * 1024)
    except (ImportError, AttributeError, OSError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "reports")
    parser.add_argument("--caps", nargs="+", type=int, default=[250, 500, 1000, 2000])
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    args = parser.parse_args()
    if not args.caps or any(cap < 1 for cap in args.caps):
        raise SystemExit("Every --caps value must be a positive integer")

    a_rows = read_csv(args.data_dir / "register_a.csv")
    b_rows = read_csv(args.data_dir / "register_b.csv")
    key_rows = read_csv(args.data_dir / "sample_key.csv")
    split = split_sample_key(key_rows, validation_fraction=args.validation_fraction)
    pair_space = len(a_rows) * len(b_rows)

    development_a_ids = {
        a_id for a_id, _ in split.development_pairs
    } | set(split.development_unmatched_a)
    development_a_rows = [row for row in a_rows if str(row.get("record_id", "")).strip() in development_a_ids]

    # Configuration selection runs the A-side development sample against the
    # full B registry. The validation pairs are not scored until the cap is
    # frozen below.
    development_results = []
    for cap in sorted(set(args.caps)):
        generator = CandidateGenerator(max_pairs_per_block=cap)
        started = time.perf_counter()
        candidates = generator.generate(development_a_rows, b_rows)
        recalls, candidate_count = recall_against_pair_sets(candidates, {"development": split.development_pairs})
        # ``generate`` is lazy; elapsed time must include consuming the full
        # iterator and therefore completing generation.
        elapsed = time.perf_counter() - started
        dev_recall = recalls["development"]
        development_results.append({
            "max_pairs_per_block": cap,
            **candidate_stats(candidate_count, len(development_a_rows) * len(b_rows)),
            "development_candidate_recall": dev_recall,
            "generation_runtime_seconds": elapsed,
        })
        del candidates, generator

    # Prefer highest development recall. Only among equal recall choose fewer
    # candidate pairs; validation outcomes never select the configuration.
    selected = sorted(
        development_results,
        key=lambda result: (
            -result["development_candidate_recall"]["recall"],
            result["total_candidate_pairs"],
            result["max_pairs_per_block"],
        ),
    )[0]
    selected_cap = selected["max_pairs_per_block"]

    # Run the selected configuration once over the full registries. Process
    # peak RSS includes inputs and the development sweep, so its scope is
    # explicit in the emitted report.
    generator = CandidateGenerator(max_pairs_per_block=selected_cap)
    started = time.perf_counter()
    candidates = generator.generate(a_rows, b_rows)
    recalls, candidate_count = recall_against_pair_sets(candidates, {
        "development": split.development_pairs,
        "validation": split.validation_pairs,
        "all_labeled": (*split.development_pairs, *split.validation_pairs),
    })
    runtime = time.perf_counter() - started
    validation_recall = recalls["validation"]
    full_labeled_recall = recalls["all_labeled"]
    final_stats = generator.last_stats
    del generator
    peak_bytes = peak_process_rss_bytes()

    result = {
        "inputs": {
            "register_a_records": len(a_rows),
            "register_b_records": len(b_rows),
            "sample_key_rows": len(key_rows),
            "positive_match_pairs": len(split.development_pairs) + len(split.validation_pairs),
            "explicit_unmatched_a_records": len(split.development_unmatched_a) + len(split.validation_unmatched_a),
            "development_positive_pairs": len(split.development_pairs),
            "validation_positive_pairs": len(split.validation_pairs),
            "development_unmatched_a_records": len(split.development_unmatched_a),
            "validation_unmatched_a_records": len(split.validation_unmatched_a),
            "development_groups": split.development_group_count,
            "validation_groups": split.validation_group_count,
            "split_seed": "solvendo-problem-a-v1",
            "split_method": "SHA-256 deterministic assignment of bipartite connected components; explicitly unmatched IDs are singleton or endpoint-attached groups.",
        },
        "selection_method": "Highest development candidate recall; among equal-recall configurations select the fewest candidate pairs. Validation labels are read only for the final selected configuration.",
        "configuration_sweep": development_results,
        "selected_max_pairs_per_block": selected_cap,
        "selected_configuration": {
            **candidate_stats(candidate_count, pair_space),
            "development_candidate_recall": selected["development_candidate_recall"],
            "validation_candidate_recall": validation_recall,
            "all_labeled_pair_candidate_recall": full_labeled_recall,
            "generation_runtime_seconds": runtime,
            "peak_process_rss_bytes": peak_bytes,
            "peak_process_rss_mib": peak_bytes / (1024 * 1024) if peak_bytes is not None else None,
            "memory_note": "Peak process resident set for the whole benchmark process, including CSV inputs, dev sweep, and full candidate generation.",
            "per_strategy": final_stats,
        },
        "candidate_generation": {
            "strategies": list(final_stats),
            "provenance": "Each output pair contains the sorted set of strategies that generated it.",
            "block_limit": "A shared block is skipped only when its A×B fanout exceeds the selected cap. Other independent blocks can still generate the pair.",
        },
        "evaluation_caveats": [
            "Candidate recall counts only labeled positive pairs; unmatched sampled A records are not pairwise recall cases.",
            "The labeled pairs are split by connected component so no endpoint appears in both development and validation.",
            "Candidate recall is not precision: non-key pairs are not assumed to be false matches.",
        ],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "blocking_benchmark.json"
    md_path = args.output_dir / "blocking_benchmark.md"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown(result, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")
    print(json.dumps(result["selected_configuration"], indent=2))


def write_markdown(result: dict, path: Path) -> None:
    selected = result["selected_configuration"]
    inputs = result["inputs"]
    lines = [
        "# Problem A candidate-generation benchmark", "",
        "## Method", "",
        "Candidate generation uses multiple independent inverted-index blocks. It does not compare the full A×B Cartesian product. The selected base fanout is scaled by strategy: exact/core/address blocks get more room, while noisy n-gram and phonetic blocks get less. Only an oversized block is skipped; other independent blocks remain active. Candidate pairs are deduplicated and retain strategy provenance.", "",
        "Labeled pairs are split by deterministic SHA-256 assignment of bipartite connected components. A/B endpoints and associated unmatched A labels remain within one partition. Configuration selection uses development recall only; validation is evaluated once for the selected cap.", "",
        "## Data and split", "",
        f"- Registry A: {inputs['register_a_records']:,} records; registry B: {inputs['register_b_records']:,} records.",
        f"- Labeled positive pairs: {inputs['positive_match_pairs']:,}; explicit unmatched A records: {inputs['explicit_unmatched_a_records']:,}.",
        f"- Development: {inputs['development_positive_pairs']:,} positive pairs across {inputs['development_groups']:,} groups; {inputs['development_unmatched_a_records']:,} unmatched A records.",
        f"- Validation: {inputs['validation_positive_pairs']:,} positive pairs across {inputs['validation_groups']:,} groups; {inputs['validation_unmatched_a_records']:,} unmatched A records.", "",
        "## Development cap sweep", "", "| Max pairs per block | Candidates | Candidate reduction | Development recall | Runtime (s) |", "|---:|---:|---:|---:|---:|",
    ]
    for row in result["configuration_sweep"]:
        lines.append(
            f"| {row['max_pairs_per_block']:,} | {row['total_candidate_pairs']:,} | {row['candidate_reduction_percent']:.5f}% | "
            f"{row['development_candidate_recall']['covered_pairs']:,}/{row['development_candidate_recall']['gold_pairs']:,} ({row['development_candidate_recall']['recall']:.5%}) | "
            f"{row['generation_runtime_seconds']:.3f} |"
        )
    lines += [
        "", "## Selected configuration", "",
        f"Selected maximum fanout: **{result['selected_max_pairs_per_block']:,} pairs per block**.", "",
        f"- Candidate pairs: **{selected['total_candidate_pairs']:,}** from a Cartesian space of {selected['cartesian_pair_space']:,}.",
        f"- Candidate reduction: **{selected['candidate_reduction_percent']:.5f}%** (candidate/pair-space ratio {selected['candidate_ratio']:.8%}).",
        f"- Development candidate recall: **{selected['development_candidate_recall']['covered_pairs']:,}/{selected['development_candidate_recall']['gold_pairs']:,} ({selected['development_candidate_recall']['recall']:.5%})**.",
        f"- Held-out validation candidate recall: **{selected['validation_candidate_recall']['covered_pairs']:,}/{selected['validation_candidate_recall']['gold_pairs']:,} ({selected['validation_candidate_recall']['recall']:.5%})**.",
        f"- All labeled pairs: {selected['all_labeled_pair_candidate_recall']['covered_pairs']:,}/{selected['all_labeled_pair_candidate_recall']['gold_pairs']:,} ({selected['all_labeled_pair_candidate_recall']['recall']:.5%}); descriptive only, not a held-out estimate.",
        f"- Candidate generation runtime: **{selected['generation_runtime_seconds']:.3f} seconds**.",
        f"- Peak process RSS: **{selected['peak_process_rss_mib']:.2f} MiB**. {selected['memory_note']}", "",
        "## Strategy contributions", "", "Counts are unique pairs first emitted by each strategy; pairs can appear under several strategies.", "", "| Strategy | Unique pairs | Shared blocks | Skipped broad blocks | Potential block pairs |", "|---|---:|---:|---:|---:|",
    ]
    for name, stats in selected["per_strategy"].items():
        lines.append(f"| {name} | {stats['pairs_generated']:,} | {stats['shared_blocks']:,} | {stats['skipped_blocks']:,} | {stats['potential_pairs']:,} |")
    lines += ["", "## Interpretation and caveats", "", "- Candidate recall measures whether labeled matches enter the candidate set. It is not match precision and does not validate whether unlisted pairs are negative.", "- The 920 explicitly unmatched A labels are not positive-pair recall cases; they are useful for downstream false-positive checks within that sample.", "- Strategy provenance is included in each candidate pair for diagnostics and later scoring.", "- Input CSV files were read only.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
