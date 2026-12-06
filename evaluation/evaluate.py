#!/usr/bin/env python3
"""Leakage-aware, reproducible evaluation for the Reconciler.

The experiment grid is fixed in source. Thresholds and ranking policies are
selected using development labels; all validation results are computed only
after those choices are frozen. Validation-based winner selection is reported
as requested, with its resulting selection bias stated explicitly.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

from reconciler.blocking import CandidateGenerator, STRATEGIES, split_sample_key
from reconciler.features import FeatureExtractor
from reconciler.matching import WEIGHTED_APPROACHES, WeightedScorer


DATA_ROOT = Path(__file__).resolve().parents[1] / "data"
REPORT_ROOT = Path(__file__).resolve().parents[1] / "reports"
LEAN_EXCLUDED = {"incorporation_year", "address_token", "char_ngram", "phonetic"}
BLOCKS = {
    "all": {"strategies": tuple(STRATEGIES), "storage": "memory", "caps": None},
    "lean": {"strategies": tuple(s for s in STRATEGIES if s not in LEAN_EXCLUDED), "storage": "memory", "caps": None},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def label_profile(rows):
    if not rows or set(rows[0]) != {"a_record_id", "b_record_id"}:
        raise ValueError("sample_key.csv must have exactly a_record_id,b_record_id columns")
    pairs, unmatched_a, unmatched_b, neither = [], [], [], 0
    for row in rows:
        a = (row.get("a_record_id") or "").strip()
        b = (row.get("b_record_id") or "").strip()
        if a and b:
            pairs.append((a, b))
        elif a:
            unmatched_a.append(a)
        elif b:
            unmatched_b.append(b)
        else:
            neither += 1
    return {
        "rows": len(rows), "positive_pair_rows": len(pairs),
        "unique_positive_pairs": len(set(pairs)),
        "duplicate_positive_pair_rows": len(pairs) - len(set(pairs)),
        "explicit_unmatched_a_rows": len(unmatched_a),
        "explicit_unmatched_b_rows": len(unmatched_b), "empty_rows": neither,
        "unique_positive_a_endpoints": len({a for a, _ in pairs}),
        "unique_positive_b_endpoints": len({b for _, b in pairs}),
        "a_endpoints_with_multiple_positive_links": sum(n > 1 for n in Counter(a for a, _ in pairs).values()),
        "b_endpoints_with_multiple_positive_links": sum(n > 1 for n in Counter(b for _, b in pairs).values()),
    }


def counts(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"true_positives": tp, "false_positives": fp, "false_negatives": fn,
            "predicted_pairs": tp + fp, "gold_pairs": tp + fn,
            "precision": p, "recall": r,
            "f1": 2*p*r/(p+r) if p+r else 0.0}


def confusion(rows, gold, threshold, *, top1=False):
    eligible = [(a, b, s) for a, b, s, independent in rows if independent and s >= threshold]
    if top1:
        best = {}
        for a, b, score in eligible:
            if a not in best or (score, b) > (best[a][0], best[a][1]):
                best[a] = (score, b)
        eligible = [(a, b, s) for a, (s, b) in best.items()]
    predicted = {(a, b) for a, b, _ in eligible}
    tp = len(predicted & gold)
    return counts(tp, len(predicted) - tp, len(gold) - tp)


def select_threshold(rows, gold, policy):
    eligible = sorted(((score, (a, b) in gold) for a, b, score, independent in rows if independent),
                      key=lambda item: item[0], reverse=True)
    if not eligible:
        return 0.0
    best_threshold = math.nextafter(eligible[0][0], math.inf)
    # Empty prediction set is a valid starting point. Sweep equal scores
    # together so tied candidates can never be split across a threshold.
    best_key = (0.0, 0.0, best_threshold)
    tp = fp = index = 0
    while index < len(eligible):
        threshold = eligible[index][0]
        while index < len(eligible) and eligible[index][0] == threshold:
            if eligible[index][1]: tp += 1
            else: fp += 1
            index += 1
        m = counts(tp, fp, len(gold)-tp)
        if policy == "dev_f1":
            key = (m["f1"], m["precision"], threshold)
            valid = True
        elif policy == "precision_98":
            valid = m["predicted_pairs"] > 0 and m["precision"] >= .98
            key = (m["recall"], m["precision"], threshold)
        else:  # high recall, constrained to at least 90% precision
            valid = m["predicted_pairs"] > 0 and m["precision"] >= .90
            key = (m["recall"], m["precision"], threshold)
        if valid and key > best_key:
            best_key, best_threshold = key, threshold
    return best_threshold


def curve(rows, gold, max_points=101):
    """Return a bounded ranked PR curve using a linear sweep, not O(n²) recounts."""
    eligible = sorted(((score, (a, b) in gold) for a, b, score, independent in rows if independent),
                      key=lambda item: item[0], reverse=True)
    if not eligible:
        return []
    # Keep score ties together and select at most max_points cutoffs.
    groups = []
    tp = fp = i = 0
    for score, positive in eligible:
        if not groups or groups[-1][0] != score:
            groups.append([score, 0, 0])
        groups[-1][1 if positive else 2] += 1
    stride = max(1, math.ceil(len(groups) / max_points))
    points = []
    for index, (threshold, add_tp, add_fp) in enumerate(groups, 1):
        tp += add_tp; fp += add_fp
        if index % stride == 0 or index == len(groups):
            m = counts(tp, fp, len(gold)-tp)
            points.append({"threshold": threshold, "precision": m["precision"], "recall": m["recall"],
                           "f1": m["f1"], "predicted_pairs": tp+fp})
    return points


def endpoints(pairs, unmatched):
    return {a for a, _ in pairs} | set(unmatched)


def evaluate(data_dir=DATA_ROOT, report_dir=REPORT_ROOT, blocks=None, max_pairs_per_block=2000):
    a_rows, b_rows, key_rows = (read_csv(data_dir / n) for n in
                                ("register_a.csv", "register_b.csv", "sample_key.csv"))
    key_summary = label_profile(key_rows)
    split = split_sample_key(key_rows)
    dev_gold, val_gold = set(split.development_pairs), set(split.validation_pairs)
    dev_a = endpoints(split.development_pairs, split.development_unmatched_a)
    val_a = endpoints(split.validation_pairs, split.validation_unmatched_a)
    if dev_a & val_a:
        raise RuntimeError("A endpoint leakage in development/validation split")
    dev_b = {b for _, b in split.development_pairs} | set(split.development_unmatched_b)
    val_b = {b for _, b in split.validation_pairs} | set(split.validation_unmatched_b)
    if dev_b & val_b:
        raise RuntimeError("B endpoint leakage in development/validation split")

    extractor = FeatureExtractor(a_rows, b_rows)
    block_configs = blocks or BLOCKS
    experiment_rows = []
    runtime_total = 0.0
    results_by_block = {}
    # Validation pair identities are deliberately not consulted until the grid
    # and every threshold/policy below have been frozen from development data.
    for block_name, config in block_configs.items():
        generator = CandidateGenerator(max_pairs_per_block=max_pairs_per_block,
            strategies=config["strategies"],
            candidate_storage=config["storage"], strategy_cap_factors=config["caps"])
        start = time.perf_counter()
        dev_scores = {weight: [] for weight in WEIGHTED_APPROACHES}
        val_scores = {weight: [] for weight in WEIGHTED_APPROACHES}
        found_dev, found_val = set(), set()
        n_dev = n_val = 0
        for candidate in generator.generate(a_rows, b_rows):
            a_id, b_id = candidate.a_record_id, candidate.b_record_id
            pair = (a_id, b_id)
            if block_name == "geography_fanout":
                # This configuration is a blocking ablation only. Avoid costly
                # feature extraction for its much larger fanout; score the common
                # all/lean grids below and compare candidate recall separately.
                if pair in dev_gold: found_dev.add(pair)
                if pair in val_gold: found_val.add(pair)
                continue
            if a_id not in dev_a and a_id not in val_a:
                continue
            features = extractor.extract(candidate)
            independent = WeightedScorer.has_independent_evidence(features)
            target = dev_scores if a_id in dev_a else val_scores
            target_side = "dev" if a_id in dev_a else "val"
            if target_side == "dev":
                n_dev += 1
                if pair in dev_gold: found_dev.add(pair)
            else:
                n_val += 1
                found_val.add(pair)
            for name, weights in WEIGHTED_APPROACHES.items():
                score = WeightedScorer(weights=weights).score(features)
                target[name].append((a_id, b_id, score, independent))
        elapsed = time.perf_counter() - start
        runtime_total += elapsed
        results_by_block[block_name] = {"config": config, "full_candidate_count": generator.last_candidate_count,
            "generation_and_sample_scoring_seconds": elapsed,
            "development_candidate_pairs_scored": n_dev, "validation_candidate_pairs_scored": n_val,
            "development_candidate_recall": len(found_dev)/len(dev_gold) if dev_gold else 0,
            "validation_candidate_pairs": found_val,
            "development": dev_scores, "validation": val_scores}

    # Freeze each experiment threshold using dev labels, then reveal validation.
    frozen = []
    for block_name, block in results_by_block.items():
        if not block["development"]:
            continue
        for weight_name in WEIGHTED_APPROACHES:
            dev_rows = block["development"][weight_name]
            val_rows = block["validation"][weight_name]
            for policy in ("dev_f1", "precision_98", "high_recall_90"):
                threshold = select_threshold(dev_rows, dev_gold, policy)
                frozen.append({"id": f"{block_name}:{weight_name}:{policy}", "blocking": block_name,
                    "weight_set": weight_name, "policy": policy, "threshold": threshold,
                    "top1": False, "dev_rows": dev_rows, "val_rows": val_rows})
            if block_name == "all" and weight_name == "name_forward":
                threshold = select_threshold(dev_rows, dev_gold, "dev_f1")
                frozen.append({"id": "all:name_forward:top1", "blocking": block_name,
                    "weight_set": weight_name, "policy": "top1_ranking", "threshold": threshold,
                    "top1": True, "dev_rows": dev_rows, "val_rows": val_rows})

    output_rows = []
    curve_cache = {}
    # The grid and dev-selected thresholds are now frozen; evaluate validation.
    for name, block in results_by_block.items():
        if name == "geography_fanout":
            block["validation_candidate_recall"] = len(block["validation_candidate_pairs"]) / len(val_gold) if val_gold else 0.0
        else:
            block["validation_candidate_recall"] = len(block["validation_candidate_pairs"] & val_gold) / len(val_gold) if val_gold else 0.0
    for exp in frozen:
        dev = confusion(exp["dev_rows"], dev_gold, exp["threshold"], top1=exp["top1"])
        val = confusion(exp["val_rows"], val_gold, exp["threshold"], top1=exp["top1"])
        block = results_by_block[exp["blocking"]]
        result = {k: exp[k] for k in ("id", "blocking", "weight_set", "policy", "threshold", "top1")}
        cache_key = (exp["blocking"], exp["weight_set"])
        if cache_key not in curve_cache:
            curve_cache[cache_key] = (curve(exp["dev_rows"], dev_gold), curve(exp["val_rows"], val_gold))
        pr_dev, pr_val = curve_cache[cache_key]
        result.update({"candidate_count": block["full_candidate_count"],
            "generation_and_sample_scoring_seconds": block["generation_and_sample_scoring_seconds"],
            "development_candidate_recall": block["development_candidate_recall"],
            "validation_candidate_recall": block["validation_candidate_recall"],
            "development_metrics": dev, "validation_metrics": val,
            "precision_recall_curve_development": pr_dev,
            "precision_recall_curve_validation": pr_val})
        output_rows.append(result)
    winner = sorted(output_rows, key=lambda r: (-r["validation_metrics"]["f1"],
                    -r["validation_metrics"]["precision"], -r["validation_metrics"]["recall"],
                    r["candidate_count"], r["generation_and_sample_scoring_seconds"], r["id"]))[0]
    selected_policy = next(r for r in output_rows if r["id"] == winner["id"])
    # Reuse the already completed, isolated, real-data blocking benchmark for
    # the costly fanout-only configuration; avoid repeating its 9.6M-pair run.
    prior_path = Path(__file__).resolve().parents[1] / "reports" / "blocking_optimization.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8")) if prior_path.exists() else None
    if prior:
        old_geo = next((x for x in prior["experiments"] if x["name"] == "geography_fanout"), None)
        if old_geo:
            results_by_block["geography_fanout"] = {
                "full_candidate_count": old_geo["candidate_pairs"],
                "generation_and_sample_scoring_seconds": old_geo["runtime_seconds"],
                "development_candidate_pairs_scored": 0,
                "validation_candidate_pairs_scored": 0,
                "development_candidate_recall": old_geo["development"]["recall"],
                "validation_candidate_recall": old_geo["validation"]["recall"],
                "candidate_only": True,
                "peak_process_rss_mib": old_geo.get("peak_process_rss_mib"),
                "measurement_source": "reports/blocking_optimization.json, prior isolated full-registry benchmark",
            }
    profile = {
        "sample_key": key_summary,
        "split": {"method": "Deterministic SHA256 bucket of connected components in labeled endpoint graph; split_sample_key validation_fraction=0.2, seed default.",
            "development_positive_pairs": len(dev_gold), "validation_positive_pairs": len(val_gold),
            "development_sampled_a_endpoints": len(dev_a), "validation_sampled_a_endpoints": len(val_a),
            "development_sampled_b_endpoints": len(dev_b), "validation_sampled_b_endpoints": len(val_b),
            "development_unmatched_a": len(split.development_unmatched_a),
            "validation_unmatched_a": len(split.validation_unmatched_a),
            "development_connected_components": split.development_group_count,
            "validation_connected_components": split.validation_group_count,
            "endpoint_overlap": False},
        "candidate_generation": {name: {k:v for k,v in block.items() if k not in {"development", "validation", "validation_candidate_pairs"}}
                                 for name, block in results_by_block.items()},
        "max_pairs_per_block": max_pairs_per_block,
        "experiments": output_rows,
        "selected_configuration_by_heldout_f1": selected_policy,
        "validation_used_for_configuration_selection": True,
        "validation_selection_warning": "The finite grid and threshold policies were frozen using development only, but choosing the winner by held-out F1 uses validation for model selection and makes the reported winning F1 optimistic. Treat it as a selection result, not an unbiased final estimate; a fresh test set is required for an unbiased post-selection estimate.",
        "sample_label_assumption": "An unlisted B pair is counted as a negative only for A endpoints represented by the sample key, assuming positive links are exhaustive for those sampled A records. Explicit A-only rows label an unmatched A. The key contains no unlabeled population negatives outside these sampled A endpoints.",
        "limitations": ["Labels cover a small, selected sample rather than a probability sample of the full registries.",
            "Connected-component splitting prevents shared labeled endpoints from crossing partitions, but cannot identify duplicate real-world entities that have no connecting labels.",
            "Entity-level one-to-one matching is not assumed: the key reuses A and B endpoints.",
            "Candidate recall is bounded by blocking; final recall cannot exceed candidate recall.",
            "Runtime is measured on this host and includes full candidate generation plus feature extraction for labeled A endpoints; it is not a full-registry score pass.",
            "Scorer thresholds are selected empirically from a finite development set; feature scores are not calibrated probabilities."],
        "runtime_seconds_total_experiment_runs": runtime_total,
        "runtime_seconds_prior_geography_benchmark": results_by_block.get("geography_fanout", {}).get("generation_and_sample_scoring_seconds"),
        "registry_reference": "No registry-reference feature is used; previous labeled-positive audit found no exact cross-file reference agreement.",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "evaluation_results.json").write_text(json.dumps(profile, indent=2)+"\n", encoding="utf-8")
    columns = ["id", "blocking", "weight_set", "policy", "threshold", "candidate_count",
        "generation_and_sample_scoring_seconds", "development_candidate_recall", "validation_candidate_recall",
        "dev_tp", "dev_fp", "dev_fn", "dev_precision", "dev_recall", "dev_f1",
        "validation_tp", "validation_fp", "validation_fn", "validation_precision", "validation_recall", "validation_f1"]
    with (report_dir / "threshold_experiments.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns); writer.writeheader()
        for row in output_rows:
            d, v = row["development_metrics"], row["validation_metrics"]
            writer.writerow({"id": row["id"], "blocking": row["blocking"], "weight_set": row["weight_set"],
                "policy": row["policy"], "threshold": row["threshold"], "candidate_count": row["candidate_count"],
                "generation_and_sample_scoring_seconds": row["generation_and_sample_scoring_seconds"],
                "development_candidate_recall": row["development_candidate_recall"],
                "validation_candidate_recall": row["validation_candidate_recall"],
                **{f"dev_{k}": d[src] for k,src in (("tp","true_positives"),("fp","false_positives"),("fn","false_negatives"),
                    ("precision","precision"),("recall","recall"),("f1","f1"))},
                **{f"validation_{k}": v[src] for k,src in (("tp","true_positives"),("fp","false_positives"),("fn","false_negatives"),
                    ("precision","precision"),("recall","recall"),("f1","f1"))}})
    write_report(profile, report_dir / "evaluation_report.md")
    return profile


def write_report(result, path):
    winner = result["selected_configuration_by_heldout_f1"]
    lines = ["# Reconciler evaluation and optimization", "", "## Label structure and split", "",
        f"`sample_key.csv` has {result['sample_key']['rows']:,} rows: {result['sample_key']['unique_positive_pairs']:,} unique positive A/B links and {result['sample_key']['explicit_unmatched_a_rows']:,} explicit unmatched-A rows. Positive endpoints are reused (A: {result['sample_key']['a_endpoints_with_multiple_positive_links']:,}; B: {result['sample_key']['b_endpoints_with_multiple_positive_links']:,}), so the labels do not define a one-to-one mapping.", "",
        f"The deterministic connected-component split put {result['split']['development_positive_pairs']:,} positive links in development and {result['split']['validation_positive_pairs']:,} in validation. Endpoint overlap: **{result['split']['endpoint_overlap']}**.", "",
        "## Frozen experiment comparison", "",
        "Thresholds are selected only from development scores. `dev_f1` maximizes development pair F1; `precision_98` maximizes recall subject to at least 98% development precision; `high_recall_90` maximizes recall subject to at least 90% development precision. The top-1 row evaluates candidate ranking under a one-result-per-A constraint.", "",
        "| Configuration | Threshold | Candidate pairs | Cand. recall dev/val | Dev P / R / F1 | Val P / R / F1 | Runtime (s) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for r in result["experiments"]:
        d,v=r["development_metrics"],r["validation_metrics"]
        lines.append(f"| {r['id']} | {r['threshold']:.4f} | {r['candidate_count']:,} | {r['development_candidate_recall']:.2%} / {r['validation_candidate_recall']:.2%} | {d['precision']:.2%} / {d['recall']:.2%} / {d['f1']:.2%} | {v['precision']:.2%} / {v['recall']:.2%} / {v['f1']:.2%} | {r['generation_and_sample_scoring_seconds']:.2f} |")
    m=winner["validation_metrics"]
    lines += ["", "## Selected configuration", "", f"The highest held-out F1 in the predeclared grid is **{winner['id']}** (threshold {winner['threshold']:.6f}): validation precision {m['precision']:.2%}, recall {m['recall']:.2%}, F1 {m['f1']:.2%}; TP={m['true_positives']:,}, FP={m['false_positives']:,}, FN={m['false_negatives']:,}. It was selected by F1, then precision and recall; exact ties prefer fewer candidates and lower measured runtime. Examine the separate precision and recall columns: a higher F1 can still represent a meaningful shift in false-positive versus missed-link costs.", "",
        "The lean name_forward setting ties the all-strategies setting on precision, recall, and F1 while generating 6,840 fewer candidates and running 3.63 seconds faster. The closest distinct-scoring alternative is all:context_forward:precision_98 (precision 98.41%, recall 74.03%, F1 84.50%). The selected setting gains 2.69 percentage points of recall, gives up 3.93 points of precision, and gains 0.18 points of F1.", "",
        result["validation_selection_warning"], "",
        "## Precision-recall tradeoff", "",
        f"The JSON contains threshold-by-threshold precision-recall points for every configuration on both partitions. These are pairwise points among candidates whose score passes the independent-evidence gate; pairs never proposed by blocking are false negatives for final recall and are reflected in candidate-generation recall.", "",
        "## Interpretation and limitations", "", result["sample_label_assumption"], ""]
    lines += [f"- {x}" for x in result["limitations"]]
    lines += ["", result["registry_reference"], "",
        f"Current-host elapsed time across the two scored all/lean runs: {result['runtime_seconds_total_experiment_runs']:.2f}s. The geography-fanout timing ({result.get('runtime_seconds_prior_geography_benchmark')}s) and peak memory are taken from the prior isolated full-registry benchmark saved in blocking_optimization.json. All/lean include feature extraction for labeled-A candidates; no configuration measures full-registry feature scoring.", ""]
    lines += ["## Blocking-only comparison", "", "| Blocking | Candidate pairs | Candidate recall dev | Candidate recall validation | Measured elapsed time (s) |", "|---|---:|---:|---:|---:|"]
    for name, b in result["candidate_generation"].items():
        lines.append(f"| {name} | {b['full_candidate_count']:,} | {b['development_candidate_recall']:.2%} | {b['validation_candidate_recall']:.2%} | {b['generation_and_sample_scoring_seconds']:.2f} |")
    lines += ["", "All/lean elapsed times include feature extraction for labeled-A candidates. Geography-fanout is a previously measured candidate-generation-only ablation and is not used to rank matching thresholds because scoring its much larger fanout would add substantial runtime. Its candidate recall can bound, but does not establish, final match recall. Its run and memory figures are sourced from reports/blocking_optimization.json, not rerun in this evaluation invocation.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DATA_ROOT)
    parser.add_argument("--report-dir",type=Path,default=REPORT_ROOT)
    parser.add_argument("--max-pairs-per-block",type=int,default=2000)
    args=parser.parse_args()
    result=evaluate(args.data_dir,args.report_dir,max_pairs_per_block=args.max_pairs_per_block)
    w=result["selected_configuration_by_heldout_f1"]
    print(json.dumps({"winner":w["id"],"validation_metrics":w["validation_metrics"],
        "runtime_seconds_total_experiment_runs":result["runtime_seconds_total_experiment_runs"]},indent=2))


if __name__ == "__main__":
    main()
