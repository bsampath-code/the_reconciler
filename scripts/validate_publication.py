#!/usr/bin/env python3
"""Static publication checks; does not open or require registry datasets."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
SAFE_REPORTS = {
    "reports/blocking_benchmark.json",
    "reports/blocking_benchmark.md",
    "reports/blocking_optimization.json",
    "reports/blocking_optimization.md",
    "reports/evaluation_methodology.md",
    "reports/evaluation_report.md",
    "reports/evaluation_results.json",
    "reports/matching_evaluation.json",
    "reports/matching_evaluation.md",
    "reports/nested_evaluation_summary.json",
    "reports/threshold_experiments.csv",
    "reports/publication_audit.md",
}
PRIVATE_BASENAMES = {
    "register_a.csv",
    "register_b.csv",
    "sample_key.csv",
    "matches.csv",
    "nested_evaluation_results.json",
}


def tracked_paths() -> list[str]:
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    )
    return [path.decode("utf-8", errors="replace") for path in result.stdout.split(b"\0") if path]


def validate_tracked_files() -> list[str]:
    errors = []
    for path in tracked_paths():
        normalized = path.replace("\\", "/").lower()
        basename = normalized.rsplit("/", 1)[-1]
        if basename in PRIVATE_BASENAMES:
            errors.append(path)
        elif basename.startswith("error_analysis") or basename.startswith("data_profile"):
            errors.append(path)
        elif normalized.startswith("local_only/"):
            errors.append(path)
        elif normalized == "analysis/inspect_blocking_labels.py":
            errors.append(path)
        elif normalized.startswith("reports/") and normalized not in SAFE_REPORTS:
            errors.append(path)
        elif normalized.endswith(".csv") and normalized not in SAFE_REPORTS:
            errors.append(path)
        elif "/__pycache__/" in normalized or normalized.endswith((".pyc", ".pyo")):
            errors.append(path)
        elif normalized == ".github/workflows/production-benchmark.yml":
            errors.append(path)
    return errors


def validate_claims() -> list[str]:
    errors = []
    claims = json.loads((ROOT / "claims.json").read_text(encoding="utf-8-sig"))
    summary = json.loads(
        (ROOT / "reports" / "nested_evaluation_summary.json").read_text(encoding="utf-8-sig")
    )
    if claims.get("status") != "validation_estimate":
        errors.append("claims.json must label results as validation estimates")
    if summary.get("status") != "nested_cross_validation_validation_estimate":
        errors.append("nested aggregate report has an unexpected status")
    metrics = claims.get("metrics", {})
    pooled = summary.get("pooled_oof", {})
    for claim_key, summary_key in (
        ("pooled_precision", "precision"),
        ("pooled_recall", "recall"),
        ("pooled_f1", "f1"),
    ):
        try:
            if abs(float(metrics[claim_key]) - float(pooled[summary_key])) > 1e-12:
                errors.append(f"claims.json {claim_key} differs from the safe nested summary")
        except (KeyError, TypeError, ValueError):
            errors.append(f"claims.json is missing a valid {claim_key}")
    sensitive_keys = {
        "record_id", "a_record_id", "b_record_id", "name", "address_line",
        "registry_ref",
    }
    stack = [summary]
    while stack:
        value = stack.pop()
        if isinstance(value, dict):
            for key, child in value.items():
                if str(key).lower() in sensitive_keys:
                    errors.append(f"safe nested summary contains a record-level field: {key}")
                stack.append(child)
        elif isinstance(value, list):
            stack.extend(value)
    return errors


def main() -> int:
    errors = validate_tracked_files() + validate_claims()
    if errors:
        print("Publication validation failed:")
        for item in sorted(set(errors)):
            print(f"- {item}")
        return 1
    print("Publication checks passed: no protected data/output paths are tracked; claims match the safe validation summary.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
