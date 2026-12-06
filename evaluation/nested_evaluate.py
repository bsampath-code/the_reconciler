#!/usr/bin/env python3
"""Nested, connected-component cross-validation for Problem A.

Outer folds estimate performance. Inner group folds select blocking variant,
fixed weighted scorer, feature ablation, and decision-threshold policy. No
outer-fold labels participate in selection. Registry candidate blocks are
generated once from the unlabeled input tables, as they would be at inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import time
from array import array
from collections import Counter, defaultdict
from pathlib import Path

from reconciler.blocking import CandidateGenerator, CandidatePair, STRATEGIES, _block_keys, _prepare
from reconciler.features import FeatureExtractor, PairFeatures
from reconciler.matching import WEIGHTED_APPROACHES, NAME_FORWARD_WEIGHTS, WeightedScorer
from reconciler.normalization import is_missing_value, normalize_city
from evaluation.evaluate import counts, read_csv


ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / "data"
REPORT_ROOT = ROOT / "reports"
LEAN_EXCLUDED = {"incorporation_year", "address_token", "char_ngram", "phonetic"}
BLOCKING_VARIANTS = ("lean", "all")
FEATURE_VARIANTS = ("all_features", "no_dates", "no_address")
THRESHOLD_POLICIES = ("max_f1", "high_recall_90")
DATE_FEATURES = ("exact_incorporation_date", "incorporation_year_agreement",
                 "incompatible_incorporation_dates")
CITY_STRATEGIES = ("city_token", "city_jurisdiction_name", "city_jurisdiction",
    "city_jurisdiction_year", "city_year", "city_suffix", "city_jurisdiction_suffix")
NONCITY_STRATEGIES = tuple(s for s in STRATEGIES if s not in CITY_STRATEGIES)


def sample_groups(key_rows):
    """Build connected components of the labeled bipartite graph."""
    parent = {}

    def find(node):
        parent.setdefault(node, node)
        if parent[node] != node:
            parent[node] = find(parent[node])
        return parent[node]

    def union(left, right):
        lroot, rroot = find(left), find(right)
        if lroot != rroot:
            lo, hi = sorted((lroot, rroot))
            parent[hi] = lo

    pairs, unmatched_a, unmatched_b = [], set(), set()
    for row in key_rows:
        a = (row.get("a_record_id") or "").strip()
        b = (row.get("b_record_id") or "").strip()
        if a and b:
            pairs.append((a, b)); union("A:" + a, "B:" + b)
        elif a:
            unmatched_a.add(a); find("A:" + a)
        elif b:
            unmatched_b.add(b); find("B:" + b)

    groups = {}
    for node in sorted(parent):
        root = find(node)
        group = groups.setdefault(root, {"root": root, "a": set(), "b": set(),
                                         "pairs": set(), "unmatched_a": set(), "unmatched_b": set()})
        side, record_id = node.split(":", 1)
        group["a" if side == "A" else "b"].add(record_id)
    for a, b in pairs:
        groups[find("A:" + a)]["pairs"].add((a, b))
    for a in unmatched_a:
        groups[find("A:" + a)]["unmatched_a"].add(a)
    for b in unmatched_b:
        groups[find("B:" + b)]["unmatched_b"].add(b)
    return list(groups.values()), pairs, unmatched_a, unmatched_b


def assign_group_folds(groups, n_folds, seed):
    """Deterministic greedy balance by positive links, then labeled endpoints."""
    if n_folds < 2 or len(groups) < n_folds:
        raise ValueError("Need at least n_folds connected components")
    folds = [[] for _ in range(n_folds)]
    positive_load = [0] * n_folds
    endpoint_load = [0] * n_folds
    hash_key = lambda g: hashlib.sha256(f"{seed}:{g['root']}".encode()).hexdigest()
    positive_groups = sorted((g for g in groups if g["pairs"]),
        key=lambda g: (-len(g["pairs"]), -len(g["a"] | g["b"]), hash_key(g)))
    singleton_groups = sorted((g for g in groups if not g["pairs"]), key=hash_key)
    # First balance linked components by positive-link weight. Then distribute
    # explicit unmatched singleton components as a separate stratum; otherwise
    # the fold with one fewer positive can absorb nearly every unmatched row.
    for group in positive_groups:
        target = min(range(n_folds), key=lambda i: (positive_load[i], endpoint_load[i], len(folds[i]), i))
        folds[target].append(group)
        positive_load[target] += len(group["pairs"])
        endpoint_load[target] += len(group["a"] | group["b"])
    for group in singleton_groups:
        target = min(range(n_folds), key=lambda i: (sum(not g["pairs"] for g in folds[i]),
            endpoint_load[i], len(folds[i]), i))
        folds[target].append(group)
        endpoint_load[target] += len(group["a"] | group["b"])
    return folds


def fold_labels(groups):
    return {
        "pairs": {pair for g in groups for pair in g["pairs"]},
        "a": {a for g in groups for a in g["a"]},
        "b": {b for g in groups for b in g["b"]},
        "unmatched_a": {a for g in groups for a in g["unmatched_a"]},
        "unmatched_b": {b for g in groups for b in g["unmatched_b"]},
    }


def assert_disjoint(groups_by_fold):
    seen_a, seen_b = set(), set()
    for groups in groups_by_fold:
        labels = fold_labels(groups)
        if seen_a & labels["a"] or seen_b & labels["b"]:
            raise RuntimeError("A/B endpoint crossed a connected-component fold boundary")
        seen_a.update(labels["a"]); seen_b.update(labels["b"])


def model_weights(weight_name, feature_variant):
    weights = dict(WEIGHTED_APPROACHES[weight_name])
    if feature_variant == "no_dates":
        for name in DATE_FEATURES:
            weights[name] = 0.0
    elif feature_variant == "no_address":
        weights["address_similarity"] = 0.0
    return weights


def independent_evidence(features: PairFeatures, feature_variant):
    return bool(features.city_similarity >= .5 or features.jurisdiction_agreement
        or (feature_variant != "no_address" and features.address_similarity >= .25)
        or (feature_variant != "no_dates" and (features.exact_incorporation_date
                                                or features.incorporation_year_agreement)))


def score_value(features, weights):
    return weights.get("bias", 0.0) + sum(value * float(getattr(features, name, 0.0))
        for name, value in weights.items() if name != "bias")


def eligible_candidate(candidate, blocking):
    if blocking == "all":
        return candidate
    provenance = tuple(s for s in candidate.provenance if s not in LEAN_EXCLUDED)
    return CandidatePair(candidate.a_record_id, candidate.b_record_id, provenance) if provenance else None


def make_fold_extractor(a_by_id, b_by_id, candidates_by_a, eval_labels, fit_labels):
    """Prepare only fold-statistics endpoints and records needed by its candidates."""
    eval_a = eval_labels["a"]
    candidate_b = {candidate.b_record_id for a_id in eval_a
                   for candidate in candidates_by_a.get(a_id, ())}
    needed_a = fit_labels["a"] | eval_a
    needed_b = fit_labels["b"] | candidate_b
    return FeatureExtractor([a_by_id[i] for i in needed_a if i in a_by_id],
        [b_by_id[i] for i in needed_b if i in b_by_id],
        fit_record_ids_a=fit_labels["a"], fit_record_ids_b=fit_labels["b"])


def training_city_vocabulary(fit_labels, a_by_id, b_by_id):
    vocabulary = set()
    for record_id in fit_labels["a"]:
        record = a_by_id[record_id]
        value = record.get("city")
        if is_missing_value(value) or any(ch.isdigit() for ch in str(value)):
            continue
        city = normalize_city(value)
        if city and len(city.split()) <= 5:
            vocabulary.add(city)
    for record_id in fit_labels["b"]:
        record = b_by_id[record_id]
        value = record.get("city")
        if is_missing_value(value) or any(ch.isdigit() for ch in str(value)):
            continue
        city = normalize_city(value)
        if city and len(city.split()) <= 5:
            vocabulary.add(city)
    return vocabulary


def generate_subset(records_a, records_b, strategies, target_a, cap, city_vocab):
    generator = CandidateGenerator(max_pairs_per_block=cap, strategies=strategies,
                                   candidate_storage="sqlite")
    candidates = defaultdict(list)
    started = time.perf_counter()
    for candidate in generator.generate(records_a, records_b, city_vocabulary=city_vocab,
                                        target_a_ids=set(target_a)):
        if candidate.a_record_id in target_a:
            candidates[candidate.a_record_id].append(candidate)
    return candidates, generator.last_candidate_count, time.perf_counter()-started


def merge_candidate_sources(base_by_a, city_by_a, target_a):
    """Union non-city and fold-trained city blocks with stable provenance."""
    merged = {}
    strategy_order = {name: i for i, name in enumerate(STRATEGIES)}
    for a_id in target_a:
        by_b = defaultdict(set)
        for candidate in base_by_a.get(a_id, ()):
            by_b[candidate.b_record_id].update(candidate.provenance)
        for candidate in city_by_a.get(a_id, ()):
            by_b[candidate.b_record_id].update(candidate.provenance)
        merged[a_id] = [CandidatePair(a_id, b_id, tuple(sorted(provenance,
            key=strategy_order.__getitem__))) for b_id, provenance in sorted(by_b.items())]
    return merged


def config_id(blocking, weight, feature_variant, policy):
    return f"{blocking}:{weight}:{feature_variant}:{policy}"


def base_config_id(blocking, weight, feature_variant):
    return f"{blocking}:{weight}:{feature_variant}"


class ScoreRows:
    """Compact candidate scores; pair IDs are unnecessary after fold grouping."""
    __slots__ = ("scores", "positive", "independent")

    def __init__(self):
        self.scores = array("d")
        self.positive = bytearray()
        self.independent = bytearray()

    def append(self, score, positive, independent):
        self.scores.append(score)
        self.positive.append(bool(positive))
        self.independent.append(bool(independent))

    def extend(self, other):
        self.scores.extend(other.scores)
        self.positive.extend(other.positive)
        self.independent.extend(other.independent)


def compact_metrics(rows, gold_count, threshold):
    tp = predicted = 0
    for score, positive, independent in zip(rows.scores, rows.positive, rows.independent):
        if independent and score >= threshold:
            predicted += 1
            tp += positive
    return counts(tp, predicted-tp, gold_count-tp)


def compact_threshold(rows, gold_count, policy):
    eligible = sorted(((score, bool(positive)) for score, positive, independent
                       in zip(rows.scores, rows.positive, rows.independent) if independent), reverse=True)
    if not eligible:
        return 0.0
    best_threshold = math.nextafter(eligible[0][0], math.inf)
    best_key = (0.0, 0.0, best_threshold)
    tp = fp = index = 0
    while index < len(eligible):
        threshold = eligible[index][0]
        while index < len(eligible) and eligible[index][0] == threshold:
            if eligible[index][1]: tp += 1
            else: fp += 1
            index += 1
        m = counts(tp, fp, gold_count-tp)
        if policy == "max_f1":
            valid, key = True, (m["f1"], m["precision"], threshold)
        else:
            valid = m["predicted_pairs"] > 0 and m["precision"] >= .90
            key = (m["recall"], m["precision"], threshold)
        if valid and key > best_key:
            best_key, best_threshold = key, threshold
    return best_threshold


def score_fold_candidates(candidates_by_a, eval_labels, extractor, candidate_recall_set=None):
    """Score fold candidates once per retained provenance variant."""
    config_rows = {base_config_id(block, weight, feature): ScoreRows()
        for block in BLOCKING_VARIANTS for weight in WEIGHTED_APPROACHES
        for feature in FEATURE_VARIANTS}
    found = {block: set() for block in BLOCKING_VARIANTS}
    for a_id in sorted(eval_labels["a"]):
        for candidate_all in candidates_by_a.get(a_id, ()):
            pair = (candidate_all.a_record_id, candidate_all.b_record_id)
            if pair in eval_labels["pairs"]:
                found["all"].add(pair)
            cand_lean = eligible_candidate(candidate_all, "lean")
            if cand_lean and pair in eval_labels["pairs"]:
                found["lean"].add(pair)
            f_all = extractor.extract(candidate_all)
            f_lean = f_all if cand_lean and cand_lean.provenance == candidate_all.provenance else (
                extractor.extract(cand_lean) if cand_lean else None)
            for block, features in (("all", f_all), ("lean", f_lean)):
                if features is None:
                    continue
                for weight in WEIGHTED_APPROACHES:
                    for feature in FEATURE_VARIANTS:
                        weights = model_weights(weight, feature)
                        independent = independent_evidence(features, feature)
                        score = score_value(features, weights)
                        config_rows[base_config_id(block, weight, feature)].append(
                            score, pair in eval_labels["pairs"], independent)
    return config_rows, found


def blocked_recovery(missed_pairs, a_records, b_records, max_pairs_per_block):
    """Find exact strategy keys that would emit missed links under current/raised caps."""
    city_vocab = {
        city for record in (*a_records, *b_records)
        if not is_missing_value(record.get("city")) and not any(ch.isdigit() for ch in str(record.get("city")))
        if (city := normalize_city(record.get("city"))) and len(city.split()) <= 5
    }
    prepared_a = {str(row["record_id"]).strip(): _prepare(row, city_vocab) for row in a_records}
    prepared_b = {str(row["record_id"]).strip(): _prepare(row, city_vocab) for row in b_records}
    recovered = {pair: {"within_current_cap": [], "geo_cap_only": [], "shared_key_cap_skipped": []}
                 for pair in missed_pairs}
    geo_factors = {"city_jurisdiction": 80.0, "city_jurisdiction_suffix": 80.0,
                   "city_suffix": 30.0, "jurisdiction_suffix": 30.0}
    from reconciler.blocking import _STRATEGY_CAP_FACTORS
    for strategy in STRATEGIES:
        freq_a, freq_b = Counter(), Counter()
        keys_a, keys_b = {}, {}
        for rid, rec in prepared_a.items():
            keys = _block_keys(rec, strategy, 3); keys_a[rid] = keys; freq_a.update(keys)
        for rid, rec in prepared_b.items():
            keys = _block_keys(rec, strategy, 3); keys_b[rid] = keys; freq_b.update(keys)
        default_limit = max(1, int(max_pairs_per_block * _STRATEGY_CAP_FACTORS[strategy]))
        geo_limit = max(1, int(max_pairs_per_block * geo_factors.get(strategy, _STRATEGY_CAP_FACTORS[strategy])))
        for pair in missed_pairs:
            shared = keys_a[pair[0]] & keys_b[pair[1]]
            if not shared:
                continue
            fanouts = [freq_a[key] * freq_b[key] for key in shared]
            if any(size <= default_limit for size in fanouts):
                recovered[pair]["within_current_cap"].append(strategy)
            elif any(size <= geo_limit for size in fanouts) and geo_limit > default_limit:
                recovered[pair]["geo_cap_only"].append(strategy)
            else:
                recovered[pair]["shared_key_cap_skipped"].append(strategy)
    return recovered


def field_value(record, field):
    value = record.get(field)
    return "" if is_missing_value(value) else str(value)


def error_analysis(a_rows, b_rows, candidates_by_a, key_rows, max_pairs_per_block):
    from reconciler.blocking import split_sample_key
    split = split_sample_key(key_rows)
    gold = set(split.validation_pairs)
    sample_a = {a for a, _ in gold} | set(split.validation_unmatched_a)
    full_extractor = FeatureExtractor(a_rows, b_rows)
    a_by_id = {str(r["record_id"]).strip(): r for r in a_rows}
    b_by_id = {str(r["record_id"]).strip(): r for r in b_rows}
    scorer = WeightedScorer(threshold=2.923037042508354, weights=NAME_FORWARD_WEIGHTS)
    def snapshot(record):
        return {field: field_value(record, field) for field in
            ("name", "city", "jurisdiction", "address_line", "incorporated")}
    all_provenance = {(c.a_record_id, c.b_record_id): list(c.provenance)
        for items in candidates_by_a.values() for c in items}
    scored = []
    for a_id in sorted(sample_a):
        for cand_all in candidates_by_a.get(a_id, ()):
            cand = eligible_candidate(cand_all, "lean")
            if cand is None:
                continue
            feat = full_extractor.extract(cand)
            decided = scorer.decide(cand, feat)
            scored.append((cand, feat, decided.score, decided.independent_evidence,
                           (cand.a_record_id, cand.b_record_id) in gold))
    found = {(c.a_record_id, c.b_record_id) for c, *_ in scored}
    missed = sorted(gold - found)
    false_negatives = []
    for a_id, b_id in missed:
        diagnostic = full_extractor.extract(CandidatePair(a_id, b_id, ()))
        false_negatives.append({"a_record_id": a_id, "b_record_id": b_id, "candidate_generated": False,
                                "score": None, "independent_evidence": False, "provenance": [],
                                "category": "not_generated", "a_record": snapshot(a_by_id[a_id]),
                                "b_record": snapshot(b_by_id[b_id]),
                                "features": diagnostic.numeric(),
                                "all_strategy_provenance": all_provenance.get((a_id, b_id), [])})
    for cand, feat, score, independent, positive in scored:
        if positive and score < scorer.threshold or positive and not independent:
            if independent:
                category = "generated_below_threshold"
            else:
                category = "generated_but_failed_independent_evidence_gate"
            false_negatives.append({"a_record_id": cand.a_record_id, "b_record_id": cand.b_record_id,
                "candidate_generated": True, "score": score, "threshold": scorer.threshold,
                "independent_evidence": independent, "provenance": list(cand.provenance),
                "category": category, "features": feat.numeric(),
                "a_record": snapshot(a_by_id[cand.a_record_id]),
                "b_record": snapshot(b_by_id[cand.b_record_id])})
    false_positives = []
    for cand, feat, score, independent, positive in scored:
        if not positive and score >= scorer.threshold and independent:
            false_positives.append({"a_record_id": cand.a_record_id, "b_record_id": cand.b_record_id,
                "score": score, "provenance": list(cand.provenance), "features": feat.numeric(),
                "a_record": snapshot(a_by_id[cand.a_record_id]),
                "b_record": snapshot(b_by_id[cand.b_record_id])})
    recover = blocked_recovery(missed, a_rows, b_rows, max_pairs_per_block) if missed else {}
    for row in false_negatives:
        pair = (row["a_record_id"], row["b_record_id"])
        if not row["candidate_generated"]:
            row["potential_block_recovery"] = recover.get(pair, {})
    recovery_by_strategy = Counter()
    for row in false_negatives:
        recovery_by_strategy.update(row.get("all_strategy_provenance", []))
        potential = row.get("potential_block_recovery", {})
        for kind in ("within_current_cap", "geo_cap_only", "shared_key_cap_skipped"):
            recovery_by_strategy.update(f"{name} ({kind})" for name in potential.get(kind, []))
    # Missing/conflict values are reported explicitly, so cause counts are
    # descriptive evidence flags and may overlap.
    cause_counts = Counter({name: 0 for name in (
        "common_name_flag", "conflicting_jurisdiction_or_date",
        "one_or_more_context_fields_missing", "weak_name_similarity",
        "exact_or_core_name_collision")})
    for row in false_positives:
        f = row["features"]
        if f["common_name"]: cause_counts["common_name_flag"] += 1
        if f["jurisdiction_conflict"] or f["incompatible_incorporation_dates"]:
            cause_counts["conflicting_jurisdiction_or_date"] += 1
        if f["city_missing_a"] or f["city_missing_b"] or f["address_missing_a"] or f["address_missing_b"] or f["date_missing_a"] or f["date_missing_b"]:
            cause_counts["one_or_more_context_fields_missing"] += 1
        if max(f["token_similarity"], f["character_similarity"], f["edit_distance_similarity"]) < .5:
            cause_counts["weak_name_similarity"] += 1
        if f["core_name_equality"] or f["exact_normalized_name"]:
            cause_counts["exact_or_core_name_collision"] += 1
    fn_feature_counts = Counter({"jurisdiction_conflict": 0, "incorporation_date_conflict": 0})
    for row in false_negatives:
        f = row["features"]
        for field in ("name", "city", "jurisdiction", "address", "date"):
            if f.get(f"{field}_missing_a") or f.get(f"{field}_missing_b"):
                fn_feature_counts[f"missing_{field}"] += 1
        if f.get("jurisdiction_conflict"):
            fn_feature_counts["jurisdiction_conflict"] += 1
        if f.get("incompatible_incorporation_dates"):
            fn_feature_counts["incorporation_date_conflict"] += 1
        if any(f.get(f"{field}_missing_a") or f.get(f"{field}_missing_b")
               for field in ("city", "jurisdiction", "address", "date")):
            fn_feature_counts["any_context_field_missing"] += 1
    return {
        "baseline": {"validation_gold_pairs": len(gold), "candidate_pairs_for_validation_a": sum(len(candidates_by_a.get(a, ())) for a in sample_a),
            "candidate_recall": len(found & gold)/len(gold) if gold else 0.0,
            "threshold": scorer.threshold,
            "metrics": counts(sum(1 for _,_,s,i,p in scored if p and i and s >= scorer.threshold),
                sum(1 for _,_,s,i,p in scored if not p and i and s >= scorer.threshold),
                len(gold)-sum(1 for _,_,s,i,p in scored if p and i and s >= scorer.threshold))},
        "false_negatives": sorted(false_negatives, key=lambda r: r["a_record_id"]),
        "false_positives": sorted(false_positives, key=lambda r: r["a_record_id"]),
        "false_negative_attribute_flags": dict(fn_feature_counts),
        "false_positive_evidence_flag_counts": dict(cause_counts),
        "miss_recovery_strategy_counts": dict(recovery_by_strategy),
        "miss_recovery_counts": {
            "not_generated": sum(not r["candidate_generated"] for r in false_negatives),
            "generated_below_threshold": sum(r["category"] == "generated_below_threshold" for r in false_negatives),
            "failed_independent_gate": sum(r["category"] == "generated_but_failed_independent_evidence_gate" for r in false_negatives),
            "not_generated_by_lean_but_generated_by_removed_strategy": sum(bool(r.get("all_strategy_provenance")) for r in false_negatives),
            "not_generated_with_shared_key_within_current_strategy_cap": sum(bool(r.get("potential_block_recovery", {}).get("within_current_cap")) for r in false_negatives),
            "not_generated_recoverable_by_geo_cap_only": sum(bool(r.get("potential_block_recovery", {}).get("geo_cap_only")) for r in false_negatives),
            "not_generated_shared_key_still_over_geo_cap": sum(bool(r.get("potential_block_recovery", {}).get("shared_key_cap_skipped")) for r in false_negatives),
            "not_generated_with_no_shared_block_key": sum((not r["candidate_generated"]) and not any(r.get("potential_block_recovery", {}).get(k) for k in ("within_current_cap", "geo_cap_only", "shared_key_cap_skipped")) for r in false_negatives),
        },
    }


def nested_evaluate(data_dir=DATA_ROOT, report_dir=REPORT_ROOT, n_outer=5, n_inner=3,
                    max_pairs_per_block=2000, seed="solvendo-nested-v1"):
    a_rows, b_rows, key_rows = (read_csv(data_dir / name) for name in
                                ("register_a.csv", "register_b.csv", "sample_key.csv"))
    groups, all_pairs, unmatched_a, unmatched_b = sample_groups(key_rows)
    outer_folds = assign_group_folds(groups, n_outer, seed + ":outer")
    assert_disjoint(outer_folds)

    labeled_a = {a for a, _ in all_pairs} | unmatched_a
    a_by_id = {str(r["record_id"]).strip(): r for r in a_rows}
    b_by_id = {str(r["record_id"]).strip(): r for r in b_rows}

    # Reproduce the prior fixed-split 78-miss/15-FP analysis using its original
    # full-input city vocabulary. It remains descriptive, not model selection.
    full_candidates_by_a, baseline_labeled_candidate_count, baseline_generation_seconds = generate_subset(
        a_rows, b_rows, STRATEGIES, labeled_a, max_pairs_per_block, None)
    error_started = time.perf_counter()
    errors = error_analysis(a_rows, b_rows, full_candidates_by_a, key_rows, max_pairs_per_block)
    error_seconds = time.perf_counter()-error_started
    del full_candidates_by_a

    # All non-city blocks are deterministic and vocabulary-independent. Build
    # them once with an empty city vocabulary; city/address lookup blocks are
    # generated with each inner/outer training fold's city vocabulary below.
    noncity_candidates_by_a, noncity_full_count, noncity_generation_seconds = generate_subset(
        a_rows, b_rows, NONCITY_STRATEGIES, labeled_a, max_pairs_per_block, set())
    old_eval_path = report_dir / "evaluation_results.json"
    old_eval = json.loads(old_eval_path.read_text(encoding="utf-8")) if old_eval_path.exists() else {}
    reference_full_count = old_eval.get("candidate_generation", {}).get("all", {}).get("full_candidate_count")
    if reference_full_count is None:
        old_block_path = report_dir / "blocking_optimization.json"
        old_block = json.loads(old_block_path.read_text(encoding="utf-8")) if old_block_path.exists() else {}
        reference_full_count = next((x.get("candidate_pairs") for x in old_block.get("experiments", [])
                                     if x.get("name") == "all_strategies"), None)
    if reference_full_count is None:
        raise ValueError("Need a prior full-registry candidate count in the preserved reports")

    configs = [(block, weight, feature) for block in BLOCKING_VARIANTS
               for weight in WEIGHTED_APPROACHES for feature in FEATURE_VARIANTS]
    fold_results, outer_oof_scores = [], []
    total_inner_seconds = total_inner_scoring_seconds = total_outer_score_seconds = 0.0
    inner_city_generation_seconds = outer_city_generation_seconds = 0.0
    inner_city_generation_pairs = outer_city_generation_pairs = 0
    outer_labeled_candidate_counts = []
    for outer_index, test_groups in enumerate(outer_folds, 1):
        train_groups = [g for i, fold in enumerate(outer_folds) if i != outer_index-1 for g in fold]
        test_labels = fold_labels(test_groups)
        train_labels = fold_labels(train_groups)
        inner_folds = assign_group_folds(train_groups, n_inner, f"{seed}:outer{outer_index}:inner")
        assert_disjoint(inner_folds)
        pooled_rows = {base_config_id(block, weight, feature): ScoreRows()
            for block, weight, feature in configs}
        inner_gold = set()
        inner_started = time.perf_counter()
        inner_score_elapsed = 0.0
        for inner_index, valid_groups in enumerate(inner_folds, 1):
            fit_groups = [g for i, fold in enumerate(inner_folds) if i != inner_index-1 for g in fold]
            fit_labels, valid_labels = fold_labels(fit_groups), fold_labels(valid_groups)
            if fit_labels["a"] & valid_labels["a"] or fit_labels["b"] & valid_labels["b"]:
                raise RuntimeError("Inner fold endpoint leakage")
            city_vocabulary = training_city_vocabulary(fit_labels, a_by_id, b_by_id)
            city_candidates, city_count, city_elapsed = generate_subset(a_rows, b_rows,
                CITY_STRATEGIES, valid_labels["a"], max_pairs_per_block, city_vocabulary)
            inner_city_generation_seconds += city_elapsed
            inner_city_generation_pairs += city_count
            candidates_by_a = merge_candidate_sources(noncity_candidates_by_a,
                city_candidates, valid_labels["a"])
            extractor = make_fold_extractor(a_by_id, b_by_id, candidates_by_a,
                                            valid_labels, fit_labels)
            score_started = time.perf_counter()
            rows, _ = score_fold_candidates(candidates_by_a, valid_labels, extractor)
            inner_score_elapsed += time.perf_counter()-score_started
            inner_gold.update(valid_labels["pairs"])
            for cid, values in rows.items():
                pooled_rows[cid].extend(values)
        inner_seconds = time.perf_counter() - inner_started
        total_inner_seconds += inner_seconds
        total_inner_scoring_seconds += inner_score_elapsed

        selection = []
        for block, weight, feature in configs:
            cid = base_config_id(block, weight, feature)
            rows = pooled_rows[cid]
            for policy in THRESHOLD_POLICIES:
                threshold = compact_threshold(rows, len(inner_gold), policy)
                metric = compact_metrics(rows, len(inner_gold), threshold)
                selection.append({"id": config_id(block, weight, feature, policy), "blocking": block,
                    "weight_set": weight, "feature_set": feature, "threshold_policy": policy,
                    "threshold": threshold, "inner_metrics": metric, "base_id": cid})
        chosen = sorted(selection, key=lambda item: (-item["inner_metrics"]["f1"],
            -item["inner_metrics"]["precision"], -item["inner_metrics"]["recall"], item["id"]))[0]

        # Refit corpus-derived rarity/common-name statistics on outer-training
        # endpoints only, then score the untouched outer test fold.
        outer_fold_started = time.perf_counter()
        outer_city_vocab = training_city_vocabulary(train_labels, a_by_id, b_by_id)
        outer_city_candidates, outer_city_count, outer_city_elapsed = generate_subset(
            a_rows, b_rows, CITY_STRATEGIES, test_labels["a"], max_pairs_per_block, outer_city_vocab)
        outer_city_generation_seconds += outer_city_elapsed
        outer_city_generation_pairs += outer_city_count
        candidates_by_a = merge_candidate_sources(noncity_candidates_by_a,
            outer_city_candidates, test_labels["a"])
        outer_labeled_candidate_counts.append(sum(len(xs) for xs in candidates_by_a.values()))
        outer_extractor = make_fold_extractor(a_by_id, b_by_id, candidates_by_a,
            test_labels, train_labels)
        outer_start = time.perf_counter()
        outer_rows, found = score_fold_candidates(candidates_by_a, test_labels, outer_extractor)
        total_outer_score_seconds += time.perf_counter() - outer_start
        selected_rows = outer_rows[chosen["base_id"]]
        selected_metric = compact_metrics(selected_rows, len(test_labels["pairs"]), chosen["threshold"])
        policy_comparison = {}
        for policy in THRESHOLD_POLICIES:
            alternate = next(item for item in selection if item["blocking"] == chosen["blocking"]
                and item["weight_set"] == chosen["weight_set"]
                and item["feature_set"] == chosen["feature_set"]
                and item["threshold_policy"] == policy)
            policy_comparison[policy] = {"threshold": alternate["threshold"],
                "metrics": compact_metrics(outer_rows[alternate["base_id"]], len(test_labels["pairs"]), alternate["threshold"])}
        candidate_recall = len(found[chosen["blocking"]]) / len(test_labels["pairs"]) if test_labels["pairs"] else 0
        fold_results.append({"outer_fold": outer_index, "connected_components": len(test_groups),
            "train_positive_pairs": len(train_labels["pairs"]), "test_positive_pairs": len(test_labels["pairs"]),
            "train_a_endpoints": len(train_labels["a"]), "test_a_endpoints": len(test_labels["a"]),
            "selected_configuration": {k:v for k,v in chosen.items() if k not in {"rows", "inner_metrics"}},
            "inner_selected_metrics": chosen["inner_metrics"],
            "candidate_generation_recall": candidate_recall,
            "final_metrics": selected_metric,
            "same_inner_selected_model_threshold_policy_comparison": policy_comparison,
            "inner_seconds": inner_seconds})
        outer_oof_scores.append({"fold": outer_index, "gold_pairs": len(test_labels["pairs"]),
            "tp": selected_metric["true_positives"], "fp": selected_metric["false_positives"],
            "fn": selected_metric["false_negatives"], "candidate_recall": candidate_recall})
        fold_results[-1]["outer_fold_wall_seconds"] = time.perf_counter()-outer_fold_started

    fold_metrics = [f["final_metrics"] for f in fold_results]
    sums = {key: sum(f[key] for f in fold_metrics) for key in ("true_positives", "false_positives", "false_negatives")}
    pooled = counts(sums["true_positives"], sums["false_positives"], sums["false_negatives"])
    macro = {metric: sum(f[metric] for f in fold_metrics)/len(fold_metrics)
        for metric in ("precision", "recall", "f1")}
    policy_macro = {policy: {metric: sum(f["same_inner_selected_model_threshold_policy_comparison"][policy]["metrics"][metric]
        for f in fold_results)/len(fold_results) for metric in ("precision", "recall", "f1")}
        for policy in THRESHOLD_POLICIES}

    outer_fold_wall_seconds = sum(f["outer_fold_wall_seconds"] for f in fold_results)
    # Outer fold metrics are the primary estimate; the old fixed split is
    # retained only as error-analysis context, never used for model selection.
    result = {
        "method": "5-fold outer / 3-fold inner group-aware nested CV; each group is a connected component of the labeled A/B bipartite match graph. Inner OOF results select blocking, fixed weight set, feature subset and threshold. Outer test groups are scored once after choices are frozen.",
        "dataset": {"a_records": len(a_rows), "b_records": len(b_rows), "sample_key_rows": len(key_rows),
            "positive_pairs": len(set(all_pairs)), "unmatched_a": len(unmatched_a),
            "unmatched_b": len(unmatched_b), "connected_components": len(groups)},
        "fold_design": {"outer_folds": n_outer, "inner_folds": n_inner, "seed": seed,
            "outer_endpoint_overlap": False, "inner_endpoint_overlap": False,
            "outer_fold_component_counts": [len(f) for f in outer_folds]},
        "candidate_generation": {"prior_full_vocabulary_reference_candidate_count": reference_full_count,
            "prior_reference_candidate_reduction_percent": (1-reference_full_count/(len(a_rows)*len(b_rows)))*100,
            "prior_split_labeled_a_candidate_count": baseline_labeled_candidate_count,
            "noncity_candidate_count_for_all_labeled_a": noncity_full_count,
            "mean_outer_fold_candidate_pairs_for_labeled_a": sum(outer_labeled_candidate_counts)/len(outer_labeled_candidate_counts),
            "per_outer_fold_candidate_pairs_for_labeled_a": outer_labeled_candidate_counts,
            "max_pairs_per_block": max_pairs_per_block, "storage": "sqlite",
            "candidate_generation_city_vocabulary_fitted_per_fold_from_training_endpoints": True,
            "prior_reference_full_generation_seconds": baseline_generation_seconds,
            "noncity_base_generation_seconds": noncity_generation_seconds,
            "inner_fold_city_generation_seconds": inner_city_generation_seconds,
            "outer_fold_city_generation_seconds": outer_city_generation_seconds,
            "inner_fold_city_candidate_pairs_for_labeled_a_across_runs": inner_city_generation_pairs,
            "outer_fold_city_candidate_pairs_for_labeled_a_across_runs": outer_city_generation_pairs,
            "per_fold_candidate_recall": [f["candidate_generation_recall"] for f in fold_results],
            "macro_mean_candidate_recall": sum(f["candidate_generation_recall"] for f in fold_results)/len(fold_results)},
        "configuration_search": {"blocking_variants": list(BLOCKING_VARIANTS),
            "weight_sets": list(WEIGHTED_APPROACHES), "feature_variants": list(FEATURE_VARIANTS),
            "threshold_policies": list(THRESHOLD_POLICIES),
            "feature_ablation_definitions": {"all_features": "All current scorer features.",
                "no_dates": "Date agreement/conflict score weights are zero; dates cannot satisfy the independent-evidence gate.",
                "no_address": "Address score weight is zero; address cannot satisfy the independent-evidence gate."}},
        "fold_results": fold_results,
        "outer_performance": {"macro_mean": macro, "pooled_micro": pooled,
            "same_model_policy_sensitivity_macro_mean": policy_macro,
            "fold_level": [{"outer_fold": f["outer_fold"], **{m:f["final_metrics"][m] for m in ("precision","recall","f1")},
                "candidate_generation_recall": f["candidate_generation_recall"]} for f in fold_results]},
        "runtime_seconds": {"prior_split_candidate_reproduction": baseline_generation_seconds,
            "prior_split_error_analysis": error_seconds,
            "noncity_base_candidate_generation": noncity_generation_seconds,
            "inner_cv_total_all_outer_folds_including_fold_city_generation": total_inner_seconds,
            "outer_fold_total_including_fold_city_generation": outer_fold_wall_seconds,
            "inner_cv_feature_scoring_only": total_inner_scoring_seconds,
            "outer_test_feature_scoring_only": total_outer_score_seconds,
            "total_measured": baseline_generation_seconds+error_seconds+noncity_generation_seconds+total_inner_seconds+outer_fold_wall_seconds},
        "previous_validation_result_audit": {"status": "exploratory validation result; not an unbiased final estimate",
            "f1": 0.8467874794069193, "precision": 0.9448529411764706,
            "recall": 0.7671641791044777, "tp": 257, "fp": 15, "fn": 78,
            "reason": "The earlier finite grid selected its winner by held-out validation F1."},
        "error_analysis": errors,
        "leakage_controls": ["Positive-link endpoints are unioned into bipartite connected components before folds are assigned.",
            "Every A and B labeled endpoint appears in one outer fold only; inner folds repeat the same component-level constraint within outer training data.",
            "Corpus-derived token document frequency and common-name frequency in FeatureExtractor are computed only from the current training fold endpoint IDs.",
            "No outer-fold labels are read during inner configuration/threshold selection."],
        "transductive_scope": "Deterministic name/address normalization and the non-city block index use the full unlabeled registries. The address-to-city vocabulary is rebuilt from each inner/outer training fold. Block construction uses full-universe postings for realistic fanout decisions, but no sample-key labels are used. Thus the estimates are group-safe for labeled entities but transductive with respect to the unlabeled registry contents; they do not estimate performance on a wholly unseen future registry distribution.",
        "limitations": ["Only 1,649 positive labeled links and 920 explicit unmatched-A records are available; each outer test fold contains roughly one fifth of this limited, selected sample.",
            "Connected components prevent known endpoint leakage, but cannot group duplicate real-world entities that have no connecting sample-key edge.",
            "Pair precision assumes the key exhaustively lists positive B links for every sampled matched A; no labels cover the full unsampled population.",
            "Weight sets are fixed transparent scorers, not fitted coefficients. Nested selection chooses among them and feature ablations, but uncertainty remains high.",
            "The outer-fold estimates include candidate generation recall. The full registry is used to build candidates, while matching metrics are calculated only on labeled A endpoints.",
            "Fold-specific city/address block generation is repeated for each inner and outer split. Runtime is the evaluation workload, not a single production run or a probability-sample population evaluation."],
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "nested_evaluation_results.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    write_error_report(errors, report_dir / "error_analysis.md")
    write_methodology(result, report_dir / "evaluation_methodology.md")
    return result


def write_error_report(errors, path):
    misses = errors["false_negatives"]
    fps = errors["false_positives"]
    c = errors["miss_recovery_counts"]
    lines = ["# Error analysis of the prior fixed validation split", "",
        "This is a descriptive audit of the earlier selected `lean:name_forward:dev_f1` threshold (2.923037) on the old 80/20 endpoint-disjoint split. It is not used to tune the nested model. The 84.68% F1 remains exploratory because that earlier run selected the winner on this same validation partition.", "",
        f"The old validation partition has {errors['baseline']['validation_gold_pairs']:,} positive pairs. Candidate recall was {errors['baseline']['candidate_recall']:.2%}; final metrics reconstructed from the saved threshold are P={errors['baseline']['metrics']['precision']:.2%}, R={errors['baseline']['metrics']['recall']:.2%}, F1={errors['baseline']['metrics']['f1']:.2%}.", "",
        "## The 78 missed positive links", "",
        f"Of {len(misses)} misses: {c['not_generated']} were absent from the lean candidate set; {c['generated_below_threshold']} were generated but below score threshold; {c['failed_independent_gate']} failed the independent-evidence gate.", "",
        "Feature-attribute flags across these misses (overlap allowed): " + "; ".join(f"{name.replace('_',' ')}={value}" for name, value in errors["false_negative_attribute_flags"].items()) + ".", "",
        f"Among not-generated pairs, {c['not_generated_by_lean_but_generated_by_removed_strategy']} are present under a strategy excluded from lean blocking; {c['not_generated_with_shared_key_within_current_strategy_cap']} share a current-family block key under its cap; {c['not_generated_recoverable_by_geo_cap_only']} have a matching key that fits the higher geography cap factors; {c['not_generated_shared_key_still_over_geo_cap']} share a key but remain over even that higher cap; {c['not_generated_with_no_shared_block_key']} have no shared block key under the implemented strategy family.", "",
        "| A ID | B ID | A name | B name | Result | Score | Missing context | Conflicts | Provenance / potential recoverers |", "|---|---|---|---|---|---:|---|---|---|"]
    for row in misses:
        if row["candidate_generated"]:
            f = row["features"]
            prov = ", ".join(row["provenance"])
        else:
            f = row["features"]
            potential = row.get("potential_block_recovery", {})
            prov = "lean: none; all-strategy: " + ", ".join(row.get("all_strategy_provenance", [])) + "; geo-cap: " + ", ".join(potential.get("geo_cap_only", [])) + "; shared-but-capped: " + ", ".join(potential.get("shared_key_cap_skipped", []))
        missing = [n for n in ("name", "city", "jurisdiction", "address", "date")
            if f.get(f"{n}_missing_a") or f.get(f"{n}_missing_b")]
        conflict = [n for n, k in (("jurisdiction", "jurisdiction_conflict"),
            ("incorporation date", "incompatible_incorporation_dates")) if f.get(k)]
        lines.append(f"| {row['a_record_id']} | {row['b_record_id']} | {row['a_record']['name']} | {row['b_record']['name']} | {row['category']} | {row['score'] if row['score'] is not None else '—'} | {', '.join(missing) or 'none recorded'} | {', '.join(conflict) or 'none recorded'} | {prov or 'none'} |")
    lines += ["", "Feature flag lists above are direct output from the extractor. For below-threshold misses, missing/conflicting context can reduce support or leave only a weak name signal; the table preserves the measured feature vector in JSON for per-pair inspection. A geography cap opportunity means only that an existing key's fanout exceeds the ordinary cap but fits a prior experimental cap; it is a candidate-generation opportunity, not proof of identity.", "",
        "Strategy recovery counts across missed pairs (overlapping counts):"]
    lines += [f"- {name}: {number}" for name, number in sorted(errors["miss_recovery_strategy_counts"].items())]
    lines += ["",
        "## The 15 false positives", "",
        f"The reconstructed run produced {len(fps)} false positives. Evidence-flag counts can overlap:"]
    lines += [f"- {name.replace('_', ' ')}: {number}" for name, number in errors["false_positive_evidence_flag_counts"].items()]
    lines += ["", "| A ID | B ID | A name | B name | Score | Name evidence | City | Jurisdiction agreement/conflict | Address | Date | Provenance |", "|---|---|---|---|---:|---|---:|---|---:|---|---|"]
    # Values are feature measurements; IDs allow the source records to be inspected locally.
    for row in fps:
        f = row["features"]
        lines.append(f"| {row['a_record_id']} | {row['b_record_id']} | {row['a_record']['name']} | {row['b_record']['name']} | {row['score']:.4f} | token {f['token_similarity']:.2f}; char {f['character_similarity']:.2f}; edit {f['edit_distance_similarity']:.2f}; common={bool(f['common_name'])} | {f['city_similarity']:.2f} | agree={bool(f['jurisdiction_agreement'])}, conflict={bool(f['jurisdiction_conflict'])} | {f['address_similarity']:.2f} | year={bool(f['incorporation_year_agreement'])}, conflict={bool(f['incompatible_incorporation_dates'])} | {', '.join(row['provenance'])} |")
    lines += ["", "These are pairwise false positives under the exhaustive-key assumption for sampled A records. Similarity/context flags identify likely mechanisms (common-name collision, weak name similarity, missing corroboration or conflicting data); they do not independently prove which registry entry is the real company. No individual pair is hardcoded into the model.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_methodology(result, path):
    perf = result["outer_performance"]
    lines = ["# Evaluation methodology audit and nested results", "", "## Audit of the earlier evaluation", "",
        "The earlier evaluator fixed a finite grid and tuned each threshold on development data, but then chose the reported winner by the same held-out validation F1 it reported. Therefore the prior 84.68% F1 (P=94.49%, R=76.72%, TP=257, FP=15, FN=78) is an **exploratory validation result**, not an unbiased final estimate. The prior `evaluation_results.json`, `threshold_experiments.csv`, and `evaluation_report.md` are preserved unchanged.", "",
        "The old sample key has 1,649 positive links and 920 explicit unmatched-A records. Endpoints are reused (66 A and 2 B endpoints have multiple positive links), so one-to-one matching assumptions would be incorrect. Unlisted B pairs are treated as negatives only for sampled A endpoints under the key-exhaustiveness assumption.", "",
        "## Nested protocol", "",
        result["method"], "",
        f"The run used {result['fold_design']['outer_folds']} outer folds and {result['fold_design']['inner_folds']} inner folds. It formed {result['dataset']['connected_components']:,} connected components from positive A/B edges plus singleton unmatched endpoints, assigned whole components deterministically, and checked endpoint disjointness at outer and inner levels.", "",
        "Inner OOF folds selected between all/lean blocking, three fixed scorer weight sets, three feature sets (`all_features`, `no_dates`, `no_address`), and two threshold policies (`max_f1`, `high_recall_90`). The outer fold was scored only after that choice and threshold were frozen. No outer labels were included in inner scoring.", "",
        "`FeatureExtractor` prepares the fold's candidate endpoints and training endpoints. Token document frequency and common-name frequency are fitted only from training-fold A/B endpoint IDs. The city vocabulary used to resolve city text embedded in addresses is also fitted from the training-fold endpoints. Name/address normalization is deterministic. Candidate block indexes and fanout checks use the complete unlabeled A/B tables as the inference candidate universe and do not use sample-key labels; this is transductive evaluation of the supplied registry pair.", "",
        "## Results", "", "### Outer fold metrics", "",
        "| Fold | Positive links | Candidate recall | Precision | Recall | F1 | Selected config |", "|---:|---:|---:|---:|---:|---:|---|"]
    for f in result["fold_results"]:
        m=f["final_metrics"]
        lines.append(f"| {f['outer_fold']} | {f['test_positive_pairs']} | {f['candidate_generation_recall']:.2%} | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} | {f['selected_configuration']['id']} |")
    lines += ["", f"Macro mean across outer folds: precision {perf['macro_mean']['precision']:.2%}, recall {perf['macro_mean']['recall']:.2%}, F1 {perf['macro_mean']['f1']:.2%}.", "",
        f"Pooled outer predictions: precision {perf['pooled_micro']['precision']:.2%}, recall {perf['pooled_micro']['recall']:.2%}, F1 {perf['pooled_micro']['f1']:.2%} (TP={perf['pooled_micro']['true_positives']:,}, FP={perf['pooled_micro']['false_positives']:,}, FN={perf['pooled_micro']['false_negatives']:,}). Candidate-generation recall is reported separately in each fold; pooled final recall cannot exceed it.", "",
        f"Mean outer-fold candidate-generation recall: {result['candidate_generation']['macro_mean_candidate_recall']:.2%} (fold range {min(result['candidate_generation']['per_fold_candidate_recall']):.2%}–{max(result['candidate_generation']['per_fold_candidate_recall']):.2%}).",
        f"On each fold's inner-selected blocking/weight/feature model, the predeclared `max_f1` versus `high_recall_90` threshold policies produced macro mean P/R/F1 of {perf['same_model_policy_sensitivity_macro_mean']['max_f1']['precision']:.2%}/{perf['same_model_policy_sensitivity_macro_mean']['max_f1']['recall']:.2%}/{perf['same_model_policy_sensitivity_macro_mean']['max_f1']['f1']:.2%} and {perf['same_model_policy_sensitivity_macro_mean']['high_recall_90']['precision']:.2%}/{perf['same_model_policy_sensitivity_macro_mean']['high_recall_90']['recall']:.2%}/{perf['same_model_policy_sensitivity_macro_mean']['high_recall_90']['f1']:.2%}, respectively. This paired sensitivity comparison addresses recall/precision tradeoffs without choosing a threshold from the outer labels.", "",
        "## Runtime", "",
        f"Prior-split candidate reconstruction: {result['runtime_seconds']['prior_split_candidate_reproduction']:.2f}s. Non-city candidate generation for labeled A endpoints: {result['runtime_seconds']['noncity_base_candidate_generation']:.2f}s. Inner CV total (including fold-fitted city blocking): {result['runtime_seconds']['inner_cv_total_all_outer_folds_including_fold_city_generation']:.2f}s. Outer fold total (including fold-fitted city blocking): {result['runtime_seconds']['outer_fold_total_including_fold_city_generation']:.2f}s. Prior-split error analysis: {result['runtime_seconds']['prior_split_error_analysis']:.2f}s. Total measured evaluation runtime: {result['runtime_seconds']['total_measured']:.2f}s.", "",
        "## Limits", ""]
    lines += [f"- {lim}" for lim in result["limitations"]]
    lines += ["", result["transductive_scope"], ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--report-dir", type=Path, default=REPORT_ROOT)
    parser.add_argument("--outer-folds", type=int, default=5)
    parser.add_argument("--inner-folds", type=int, default=3)
    parser.add_argument("--max-pairs-per-block", type=int, default=2000)
    parser.add_argument("--seed", default="solvendo-nested-v1")
    args = parser.parse_args()
    result = nested_evaluate(args.data_dir, args.report_dir, args.outer_folds,
        args.inner_folds, args.max_pairs_per_block, args.seed)
    print(json.dumps({"outer_macro_mean": result["outer_performance"]["macro_mean"],
        "outer_pooled_micro": result["outer_performance"]["pooled_micro"],
        "candidate_recall": result["candidate_generation"]["per_fold_candidate_recall"],
        "runtime_seconds": result["runtime_seconds"],
        "error_analysis_counts": result["error_analysis"]["miss_recovery_counts"]}, indent=2))


if __name__ == "__main__":
    main()
