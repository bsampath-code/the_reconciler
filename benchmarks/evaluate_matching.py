#!/usr/bin/env python3
"""Compare transparent matching models on development, then validate once.

Pairwise negative labels for sampled matched A records are inferred from
sample_key completeness. See the generated report for this explicit condition.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

from reconciler.blocking import CandidateGenerator, split_sample_key
from reconciler.features import FeatureExtractor
from reconciler.matching import (
    BALANCED_WEIGHTS,
    CONTEXT_FORWARD_WEIGHTS,
    NAME_FORWARD_WEIGHTS,
    WeightedScorer,
)


APPROACHES = {
    "balanced": BALANCED_WEIGHTS,
    "name_forward": NAME_FORWARD_WEIGHTS,
    "context_forward": CONTEXT_FORWARD_WEIGHTS,
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def labels_by_a(pairs: tuple[tuple[str, str], ...], unmatched: tuple[str, ...]):
    gold = set(pairs)
    ids = {a for a, _ in pairs} | set(unmatched)
    return ids, gold


def metrics(rows: list[tuple[float, bool, bool]], gold_count: int, threshold: float) -> dict:
    tp = sum(1 for score, positive, independent in rows
             if score >= threshold and independent and positive)
    predicted = sum(1 for score, _positive, independent in rows
                    if score >= threshold and independent)
    fp = predicted - tp
    fn = gold_count - tp
    precision = tp / predicted if predicted else 0.0
    recall = tp / gold_count if gold_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "true_positives": tp, "false_positives": fp, "false_negatives": fn,
        "predicted_pairs": predicted, "gold_pairs": gold_count,
        "precision": precision, "recall": recall, "f1": f1,
    }


def best_threshold(rows: list[tuple[float, bool, bool]], gold_count: int) -> tuple[float, dict]:
    eligible = sorted((row for row in rows if row[2]), key=lambda row: row[0], reverse=True)
    if not eligible:
        threshold = 0.0
        return threshold, metrics(rows, gold_count, threshold)
    best_threshold_value = eligible[0][0] + 1.0
    best_metrics = metrics(rows, gold_count, best_threshold_value)
    tp = fp = index = 0
    while index < len(eligible):
        threshold = eligible[index][0]
        while index < len(eligible) and eligible[index][0] == threshold:
            if eligible[index][1]:
                tp += 1
            else:
                fp += 1
            index += 1
        fn = gold_count - tp
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / gold_count if gold_count else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        candidate_metrics = {
            "true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "predicted_pairs": tp + fp, "gold_pairs": gold_count,
            "precision": precision, "recall": recall, "f1": f1,
        }
        if (f1, precision, threshold) > (
            best_metrics["f1"], best_metrics["precision"], best_threshold_value
        ):
            best_threshold_value, best_metrics = threshold, candidate_metrics
    return best_threshold_value, best_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--report-dir", type=Path, default=Path(__file__).resolve().parents[1] / "reports")
    parser.add_argument("--max-pairs-per-block", type=int, default=2000)
    parser.add_argument("--candidate-storage", choices=("memory", "sqlite"), default="memory")
    args = parser.parse_args()

    a_rows = read_csv(args.data_dir / "register_a.csv")
    b_rows = read_csv(args.data_dir / "register_b.csv")
    key_rows = read_csv(args.data_dir / "sample_key.csv")
    split = split_sample_key(key_rows)
    dev_a, dev_gold = labels_by_a(split.development_pairs, split.development_unmatched_a)
    val_a, val_gold = labels_by_a(split.validation_pairs, split.validation_unmatched_a)
    if dev_a & val_a:
        raise RuntimeError("Sample endpoint leakage between development and validation")

    extractor = FeatureExtractor(a_rows, b_rows)
    scorers = {name: WeightedScorer(weights=weights) for name, weights in APPROACHES.items()}
    dev_rows = {name: [] for name in APPROACHES}
    val_rows = {name: [] for name in APPROACHES}
    scored_candidates = {"development": 0, "validation": 0}
    feature_seconds = 0.0
    generator = CandidateGenerator(
        max_pairs_per_block=args.max_pairs_per_block,
        candidate_storage=args.candidate_storage,
    )
    started = time.perf_counter()
    for candidate in generator.generate(a_rows, b_rows):
        side = "development" if candidate.a_record_id in dev_a else (
            "validation" if candidate.a_record_id in val_a else None
        )
        if side is None:
            continue
        start_feature = time.perf_counter()
        features = extractor.extract(candidate)
        feature_seconds += time.perf_counter() - start_feature
        pair = candidate.a_record_id, candidate.b_record_id
        if side == "development":
            scored_candidates[side] += 1
            for name, scorer in scorers.items():
                dev_rows[name].append((scorer.score(features), pair in dev_gold,
                                       scorer.has_independent_evidence(features)))
        else:
            scored_candidates[side] += 1
            for name, scorer in scorers.items():
                val_rows[name].append((scorer.score(features), pair in val_gold,
                                       scorer.has_independent_evidence(features)))
    elapsed = time.perf_counter() - started

    # Tune weights only by choosing among the predeclared weight sets and
    # thresholds on development. Do not inspect validation labels until frozen.
    development_results = {}
    for name in APPROACHES:
        threshold, result = best_threshold(dev_rows[name], len(dev_gold))
        development_results[name] = {
            "threshold": threshold,
            "metrics": result,
            "weight_set": name,
            "independent_evidence_gate": True,
        }
    selected_name = sorted(
        development_results,
        key=lambda name: (
            -development_results[name]["metrics"]["f1"],
            -development_results[name]["metrics"]["precision"],
            -development_results[name]["threshold"],
        ),
    )[0]
    selected_threshold = development_results[selected_name]["threshold"]
    selected_scorer = scorers[selected_name]
    selected_scorer.threshold = selected_threshold
    heldout = metrics(val_rows[selected_name], len(val_gold), selected_threshold)

    result = {
        "data": {"register_a_records": len(a_rows), "register_b_records": len(b_rows),
                 "development_positive_pairs": len(dev_gold), "validation_positive_pairs": len(val_gold),
                 "development_sample_a_records": len(dev_a), "validation_sample_a_records": len(val_a),
                 "development_explicit_unmatched_a": len(split.development_unmatched_a),
                 "validation_explicit_unmatched_a": len(split.validation_unmatched_a)},
        "split": "Deterministic connected-component split from reconciler.blocking.split_sample_key; A and B endpoints do not cross partitions.",
        "candidate_generation": {"max_pairs_per_block": args.max_pairs_per_block,
                                 "storage": args.candidate_storage,
                                 "full_candidate_pairs": generator.last_candidate_count,
                                 "development_sample_a_candidate_pairs_scored": scored_candidates["development"],
                                 "validation_sample_a_candidate_pairs_scored": scored_candidates["validation"]},
        "model_method": "Three fixed, transparent weighted feature sets are compared. Development selects the model and threshold by pairwise F1, then precision, then higher threshold. No fitted coefficients or validation-guided changes are used.",
        "registry_reference_usage": "Excluded: exact nonmissing registry_ref equality was observed in 0 of 1,649 labeled positive pairs.",
        "development_approaches": development_results,
        "selected_approach": selected_name,
        "selected_threshold": selected_threshold,
        "validation_metrics": heldout,
        "validation_used_for_model_selection": False,
        "runtime_seconds_generation_and_sample_scoring": elapsed,
        "runtime_seconds_feature_extraction_for_sample_candidates": feature_seconds,
        "evaluation_assumption": "Pairwise precision treats an unlisted B pair as negative only for sampled A records classified by sample_key. This is valid only if the positive links are exhaustive for each matched sampled A; unlisted pairs elsewhere in the registries are not treated as negatives.",
        "evaluation_caveats": [
            "Validation endpoints are disjoint from development by connected component.",
            "Threshold selection and model choice use development labels only.",
            "Reported precision, recall, and F1 describe candidate pairs for sampled A records under the stated exhaustive-key assumption; they do not establish population-wide performance.",
            "The engine does not use sample_key at inference time.",
        ],
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.report_dir / "matching_evaluation.json"
    markdown_path = args.report_dir / "matching_evaluation.md"
    json_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_markdown(result, markdown_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {markdown_path}")
    print(json.dumps({"selected_approach": selected_name,
                      "development": development_results[selected_name],
                      "validation": heldout,
                      "runtime_seconds_generation_and_sample_scoring": elapsed,
                      "full_candidate_pairs": generator.last_candidate_count}, indent=2))


def write_markdown(result: dict, path: Path) -> None:
    lines = [
        "# Matching model evaluation", "",
        "## Method", "",
        result["model_method"], "",
        result["split"], "",
        "Each scorer requires at least one independent location, address, or date signal. Exact/core names and blocking provenance alone cannot accept a match. Missing fields have no negative weights. Conflicting jurisdiction and date evidence reduces the score.", "",
        "## Development comparison", "",
        "| Approach | Dev threshold | TP | FP | FN | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["development_approaches"].items():
        m = item["metrics"]
        lines.append(f"| {name} | {item['threshold']:.6f} | {m['true_positives']:,} | {m['false_positives']:,} | {m['false_negatives']:,} | {m['precision']:.4%} | {m['recall']:.4%} | {m['f1']:.4%} |")
    m = result["validation_metrics"]
    lines += ["", "## Held-out validation", "",
              f"Selected on development: **{result['selected_approach']}**, threshold **{result['selected_threshold']:.6f}**.", "",
              f"Validation pair metrics: **precision {m['precision']:.4%}**, **recall {m['recall']:.4%}**, **F1 {m['f1']:.4%}** (TP={m['true_positives']:,}, FP={m['false_positives']:,}, FN={m['false_negatives']:,}; {m['predicted_pairs']:,} pairs predicted from {m['gold_pairs']:,} labeled positive pairs).", "",
              "The model and threshold were fixed using development labels before validation scoring; validation results did not affect selection. The full validation candidate pass scored only candidate pairs whose A endpoint belongs to the held-out labeled sample.", "",
              "## Scope and limits", "",
              result["evaluation_assumption"], "",
              result["registry_reference_usage"], "",
              f"Full candidate pairs: {result['candidate_generation']['full_candidate_pairs']:,}. Development sample-A candidate pairs scored: {result['candidate_generation']['development_sample_a_candidate_pairs_scored']:,}; validation sample-A candidate pairs scored: {result['candidate_generation']['validation_sample_a_candidate_pairs_scored']:,}.", "",
              f"Measured generation plus sample scoring time: {result['runtime_seconds_generation_and_sample_scoring']:.2f}s; feature extraction for sampled candidate pairs: {result['runtime_seconds_feature_extraction_for_sample_candidates']:.2f}s.", "",
              "The published pair precision/recall/F1 are conditional on complete positive-link labels for the sampled A records. They are not claims about all 50,000 records or about matching decisions outside that labeled scope.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
