#!/usr/bin/env python3
"""Profile the supplied Problem A CSV files (standard library only)."""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

NULL_MARKERS = {"", "NULL", "N/A", "NA", "NONE", "NAN", "<NA>"}
SUFFIXES = (
    "INCORPORATED", "CORPORATION", "COMPANY", "LIMITED", "PRIVATE LIMITED",
    "PUBLIC LIMITED COMPANY", "SOCIETE ANONYME", "SOCIETE A RESPONSABILITE LIMITEE",
    "PTY LIMITED", "PTY LTD", "PVT LTD", "L L C", "L L P", "L P",
    "INC", "CORP", "LLC", "LTD", "PLC", "LLP", "LP", "SARL", "SAS",
    "GMBH", "AG", "BV", "NV", "SA", "SL", "SRL", "OY", "AB", "AS",
    "KG", "KK", "PTY", "PVT", "CO",
)
SUFFIX_RE = re.compile(r"(?:^|\s)(" + "|".join(re.escape(x) for x in sorted(SUFFIXES, key=len, reverse=True)) + r")\s*[.,]*$", re.I)
ABBREVIATIONS = {
    "INC": "INCORPORATED", "CORP": "CORPORATION", "CO": "COMPANY",
    "LTD": "LIMITED", "PTY": "PROPRIETARY", "PVT": "PRIVATE",
    "INTL": "INTERNATIONAL", "INTERNAT'L": "INTERNATIONAL", "MFG": "MANUFACTURING",
    "IND": "INDUSTRIES", "SVCS": "SERVICES", "ASSOC": "ASSOCIATES",
    "ST": "SAINT/STREET", "MT": "MOUNT", "FT": "FORT", "&": "AND",
}
DATE_FORMATS = (
    ("YYYY-MM-DD", re.compile(r"^\d{4}-\d{1,2}-\d{1,2}$")),
    ("YYYY/MM/DD", re.compile(r"^\d{4}/\d{1,2}/\d{1,2}$")),
    ("MM/DD/YYYY or DD/MM/YYYY (ambiguous)", re.compile(r"^\d{1,2}/\d{1,2}/\d{4}$")),
    ("MM-DD-YYYY or DD-MM-YYYY (ambiguous)", re.compile(r"^\d{1,2}-\d{1,2}-\d{4}$")),
    ("YYYY", re.compile(r"^\d{4}$")),
    ("YYYY-MM", re.compile(r"^\d{4}-\d{1,2}$")),
    ("textual/other", None),
)


def is_missing(value: str | None) -> bool:
    return value is None or value.strip().upper() in NULL_MARKERS


def norm_space(value: str) -> str:
    return " ".join(value.split())


def normalize_name(value: str, *, strip_legal_suffix: bool = False) -> str:
    value = unicodedata.normalize("NFKD", value)
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = value.casefold().replace("&", " and ")
    value = re.sub(r"[^\w]+", " ", value, flags=re.UNICODE)
    value = norm_space(value)
    if strip_legal_suffix:
        tokens = value.upper().split()
        while tokens and " ".join(tokens[-2:]) in {"PRIVATE LIMITED", "PUBLIC LIMITED", "SOCIETE ANONYME"}:
            tokens = tokens[:-2]
        if tokens and tokens[-1] in {re.sub(r"\W", "", x) for x in SUFFIXES}:
            tokens.pop()
        value = " ".join(tokens).casefold()
    return value


def percentile(sorted_values: list[int], p: float) -> int | None:
    if not sorted_values:
        return None
    return sorted_values[round((len(sorted_values) - 1) * p)]


def frequency_top(counter: Counter, limit: int = 20) -> list[dict]:
    return [{"value": key, "count": count} for key, count in counter.most_common(limit)]


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no header")
        rows = list(reader)
        return list(reader.fieldnames), rows


def field_profile(rows: list[dict[str, str]], fields: list[str]) -> dict:
    result = {}
    total = len(rows)
    for field in fields:
        missing = sum(is_missing(row.get(field)) for row in rows)
        markers = Counter()
        for row in rows:
            value = row.get(field)
            if is_missing(value):
                marker = "<null>" if value is None else ("<blank>" if not value.strip() else value.strip().upper())
                markers[marker] += 1
        result[field] = {
            "missing_count": missing,
            "missing_pct": round(missing * 100 / total, 4) if total else None,
            "nonmissing_count": total - missing,
            "missing_marker_counts": dict(markers),
        }
    return result


def name_length_profile(rows: list[dict[str, str]]) -> dict:
    values = [len(row["name"]) for row in rows if not is_missing(row.get("name"))]
    ordered = sorted(values)
    return {
        "count": len(values),
        "min": min(values) if values else None,
        "max": max(values) if values else None,
        "mean": round(statistics.mean(values), 2) if values else None,
        "percentiles_chars": {str(p): percentile(ordered, p / 100) for p in (25, 50, 75, 90, 95)},
    }


def date_profile(rows: list[dict[str, str]]) -> dict:
    counts = Counter()
    examples = defaultdict(list)
    for row in rows:
        value = row.get("incorporated", "")
        if is_missing(value):
            counts["missing"] += 1
            continue
        stripped = value.strip()
        found = "textual/other"
        for label, pattern in DATE_FORMATS:
            if pattern and pattern.fullmatch(stripped):
                found = label
                break
        counts[found] += 1
        if len(examples[found]) < 5 and stripped not in examples[found]:
            examples[found].append(stripped)
    return {"formats": dict(counts.most_common()), "examples": dict(examples)}


def grouped_duplicates(rows: list[dict[str, str]], key_fn) -> dict:
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        key = key_fn(row)
        if key is not None:
            groups[key].append(i)
    repeated = {key: indices for key, indices in groups.items() if len(indices) > 1}
    return {
        "group_count": len(repeated),
        "record_count_in_groups": sum(len(v) for v in repeated.values()),
        "extra_records": sum(len(v) - 1 for v in repeated.values()),
        "largest_group": max((len(v) for v in repeated.values()), default=0),
        "groups": repeated,
    }


def analyze_registry(label: str, rows: list[dict[str, str]], fields: list[str]) -> tuple[dict, dict]:
    total = len(rows)
    ids = [r.get("record_id", "") for r in rows]
    id_counts = Counter(ids)
    null_ref = [r.get("registry_ref", "") for r in rows if not is_missing(r.get("registry_ref"))]
    ref_counts = Counter(null_ref)
    raw_name_counts = Counter(r["name"] for r in rows if not is_missing(r.get("name")))
    norm_name_counts = Counter(normalize_name(r["name"]) for r in rows if not is_missing(r.get("name")))
    name_len_values = [len(r["name"]) for r in rows if not is_missing(r.get("name"))]

    suffix_counts = Counter()
    token_counts = Counter()
    for row in rows:
        name = row.get("name", "")
        if is_missing(name):
            continue
        cleaned = norm_space(name.upper().replace("&", " AND "))
        match = SUFFIX_RE.search(cleaned)
        if match:
            suffix_counts[match.group(1)] += 1
        token_counts.update(re.findall(r"[A-Z]+(?:'[A-Z]+)?", cleaned))

    city_raw_counts = Counter(r["city"] for r in rows if not is_missing(r.get("city")))
    city_norm_forms = defaultdict(Counter)
    for city in city_raw_counts:
        city_norm_forms[norm_space(city).casefold()][city] += city_raw_counts[city]
    city_variants = []
    for norm, forms in city_norm_forms.items():
        if len(forms) > 1:
            city_variants.append({"normalized": norm, "forms": frequency_top(forms, 10), "total_records": sum(forms.values())})
    city_variants.sort(key=lambda x: (-x["total_records"], x["normalized"]))

    address_present = [r.get("address_line", "") for r in rows if not is_missing(r.get("address_line"))]
    address_pattern_counts = Counter()
    for value in address_present:
        if re.search(r"[.,;#/]", value): address_pattern_counts["contains punctuation/separators"] += 1
        if value != value.strip(): address_pattern_counts["leading/trailing whitespace"] += 1
        if re.search(r"\s{2,}", value): address_pattern_counts["repeated whitespace"] += 1
        if value != value.upper() and value != value.lower(): address_pattern_counts["mixed case"] += 1
        if re.search(r"\b(?:ST|STREET|RD|ROAD|AVE|AVENUE|BLVD|BOULEVARD|LN|LANE|APT|UNIT|STE|SUITE)\b", value, re.I):
            address_pattern_counts["contains common street/unit term"] += 1

    raw_dups = grouped_duplicates(rows, lambda r: r.get("name") if not is_missing(r.get("name")) else None)
    normalized_dups = grouped_duplicates(rows, lambda r: normalize_name(r["name"]) if not is_missing(r.get("name")) else None)
    corroborated = grouped_duplicates(
        rows,
        lambda r: "|".join((normalize_name(r["name"]), normalize_name(r.get("jurisdiction", "")),
                           normalize_name(r.get("city", "")), normalize_name(r.get("address_line", ""))))
        if not is_missing(r.get("name")) and not all(is_missing(r.get(c)) for c in ("city", "address_line")) else None,
    )
    full_row_dups = grouped_duplicates(rows, lambda r: tuple(r.get(f, "") for f in fields))
    id_dups = {key: val for key, val in id_counts.items() if val > 1}

    # Compare variants that share the same canonical key after punctuation, spacing,
    # case and diacritics normalization. This is descriptive, not a match decision.
    variant_groups = defaultdict(Counter)
    for raw, count in raw_name_counts.items():
        variant_groups[normalize_name(raw)][raw] += count
    name_variants = [
        {"normalized": key, "forms": frequency_top(forms, 8), "total_records": sum(forms.values())}
        for key, forms in variant_groups.items() if len(forms) > 1
    ]
    name_variants.sort(key=lambda x: (-x["total_records"], x["normalized"]))

    result = {
        "record_count": total,
        "columns": fields,
        "missing_values": field_profile(rows, fields),
        "record_ids": {"unique_count": len(id_counts), "duplicate_id_value_count": len(id_dups),
                       "duplicate_rows_beyond_first": sum(n - 1 for n in id_dups.values()),
                       "duplicate_id_examples": frequency_top(Counter(id_dups), 20)},
        "name_lengths": name_length_profile(rows),
        "legal_suffixes_at_name_end": frequency_top(suffix_counts, 25),
        "name_abbreviation_token_counts": {k: token_counts[k] for k in ABBREVIATIONS if token_counts[k]},
        "top_name_tokens": frequency_top(token_counts, 30),
        "top_name_variation_groups": name_variants[:30],
        "jurisdiction_distribution": frequency_top(Counter(r["jurisdiction"] for r in rows if not is_missing(r.get("jurisdiction"))), 100),
        "city_distribution_top": frequency_top(city_raw_counts, 30),
        "city_case_whitespace_variation_groups": city_variants[:30],
        "city_abbreviation_token_counts": {
            token: sum(len(re.findall(r"(?<![A-Z])" + re.escape(token) + r"(?![A-Z])", city.upper())) * count
                       for city, count in city_raw_counts.items())
            for token in ("ST", "SAINT", "FT", "FORT", "MT", "MOUNT", "NYC")
            if any(re.search(r"(?<![A-Z])" + re.escape(token) + r"(?![A-Z])", city.upper()) for city in city_raw_counts)
        },
        "address_formatting_patterns": {"nonmissing_address_count": len(address_present),
                                         "pattern_counts_may_overlap": dict(address_pattern_counts)},
        "incorporated_date_formats": date_profile(rows),
        "registry_ref": {"nonmissing_count": len(null_ref), "missing_count": total - len(null_ref),
                         "unique_nonmissing_count": len(ref_counts),
                         "duplicate_nonmissing_value_count": sum(1 for n in ref_counts.values() if n > 1),
                         "duplicate_rows_beyond_first": sum(n - 1 for n in ref_counts.values()),
                         "examples": frequency_top(Counter({k: v for k, v in ref_counts.items() if v > 1}), 20)},
        "within_registry_name_repetition": {
            "exact_raw_name": {k: v for k, v in raw_dups.items() if k != "groups"},
            "normalized_name": {k: v for k, v in normalized_dups.items() if k != "groups"},
            "same_normalized_name_jurisdiction_city_address": {k: v for k, v in corroborated.items() if k != "groups"},
            "exact_full_record": {k: v for k, v in full_row_dups.items() if k != "groups"},
        },
    }
    internal = {
        "rows": rows,
        "raw_name_values": set(raw_name_counts),
        "normalized_names": set(norm_name_counts),
        "suffixless_names": {normalize_name(r["name"], strip_legal_suffix=True) for r in rows if not is_missing(r.get("name"))},
        "record_id_set": set(ids),
        "raw_name_counts": raw_name_counts,
        "normalized_name_counts": norm_name_counts,
        "normalized_name_forms": variant_groups,
    }
    return result, internal


def analyze_key(rows: list[dict[str, str]], a: dict, b: dict) -> dict:
    pairs = [(r.get("a_record_id", "").strip(), r.get("b_record_id", "").strip()) for r in rows]
    valid_pairs = [(x, y) for x, y in pairs if not is_missing(x) and not is_missing(y)]
    unmatched_a = [x for x, y in pairs if not is_missing(x) and is_missing(y)]
    unmatched_b = [y for x, y in pairs if is_missing(x) and not is_missing(y)]
    key_a = {x for x, _ in pairs if not is_missing(x)}
    key_b = {y for _, y in pairs if not is_missing(y)}
    pair_counts = Counter(valid_pairs)
    repeated_a = Counter(x for x, _ in valid_pairs)
    repeated_b = Counter(y for _, y in valid_pairs)
    a_rows = {r.get("record_id", ""): r for r in a["rows"]}
    b_rows = {r.get("record_id", ""): r for r in b["rows"]}
    comparison = Counter()
    comparison_examples = defaultdict(list)
    for x, y in valid_pairs:
        aname = a_rows.get(x, {}).get("name", "")
        bname = b_rows.get(y, {}).get("name", "")
        if is_missing(aname) or is_missing(bname):
            category = "one_or_both_names_missing"
        elif aname == bname:
            category = "exact_raw_name"
        elif normalize_name(aname) == normalize_name(bname):
            category = "same_normalized_name"
        elif normalize_name(aname, strip_legal_suffix=True) == normalize_name(bname, strip_legal_suffix=True):
            category = "same_after_legal_suffix_stripping"
        else:
            category = "name_differs_after_normalization"
        comparison[category] += 1
        if len(comparison_examples[category]) < 10:
            comparison_examples[category].append({"a_record_id": x, "a_name": aname, "b_record_id": y, "b_name": bname})

    # Keep pairs sharing an endpoint in one leakage-safe validation group.
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
    for x, y in valid_pairs:
        union("A:" + x, "B:" + y)
    component_edges = Counter(find("A:" + x) for x, _ in valid_pairs)
    component_sizes = sorted(component_edges.values())
    return {
        "row_count": len(pairs),
        "row_count_labeled_matches": len(valid_pairs),
        "row_count_explicit_unmatched_a_records": len(unmatched_a),
        "row_count_explicit_unmatched_b_records": len(unmatched_b),
        "unique_explicit_unmatched_a_records": len(set(unmatched_a)),
        "unique_explicit_unmatched_b_records": len(set(unmatched_b)),
        "fully_missing_rows": sum(is_missing(x) and is_missing(y) for x, y in pairs),
        "columns": list(rows[0].keys()) if rows else [],
        "unique_a_record_ids": len(key_a),
        "unique_b_record_ids": len(key_b),
        "unique_matched_a_record_ids": len({x for x, _ in valid_pairs}),
        "unique_matched_b_record_ids": len({y for _, y in valid_pairs}),
        "duplicate_pair_rows_beyond_first": sum(n - 1 for n in pair_counts.values()),
        "a_ids_in_multiple_pairs": sum(1 for n in repeated_a.values() if n > 1),
        "b_ids_in_multiple_pairs": sum(1 for n in repeated_b.values() if n > 1),
        "a_ids_absent_from_register_a": sorted(key_a - a["record_id_set"])[:50],
        "b_ids_absent_from_register_b": sorted(key_b - b["record_id_set"])[:50],
        "labeled_endpoints_missing_from_register_count": len(key_a - a["record_id_set"]) + len(key_b - b["record_id_set"]),
        "unique_labeled_endpoints": len(key_a) + len(key_b),
        "unmatched_sampled_company_records": len(set(unmatched_a)) + len(set(unmatched_b)),
        "a_sample_partition": {
            "unique_a_records_in_key": len(key_a),
            "unique_a_records_with_at_least_one_match": len({x for x, _ in valid_pairs}),
            "unique_a_records_explicitly_unmatched": len(set(unmatched_a)),
            "all_key_a_records_classified": key_a == {x for x, _ in valid_pairs} | set(unmatched_a),
        },
        "unmatched_sampled_company_records_explanation": "Rows with exactly one populated ID are counted as explicitly unmatched records. This follows the observed one-sided key rows; blank IDs are not treated as record identifiers.",
        "pair_cardinality": {
            "one_to_one_rows": sum(1 for x, y in valid_pairs if repeated_a[x] == 1 and repeated_b[y] == 1),
            "pairs_with_reused_a_id": sum(1 for x, _ in valid_pairs if repeated_a[x] > 1),
            "pairs_with_reused_b_id": sum(1 for _, y in valid_pairs if repeated_b[y] > 1),
        },
        "labeled_match_name_comparison": {"counts": dict(comparison), "examples": dict(comparison_examples)},
        "matched_pair_component_groups": {
            "component_count": len(component_edges),
            "component_size_in_pair_edges": {
                "min": min(component_sizes) if component_sizes else None,
                "median": percentile(component_sizes, 0.5),
                "max": max(component_sizes) if component_sizes else None,
                "components_with_multiple_edges": sum(n > 1 for n in component_sizes),
            },
        },
        "validation_group_count_including_unmatched": len(component_edges) + len(set(unmatched_a)) + len(set(unmatched_b)),
        "sample_pairs": valid_pairs[:10],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parents[1] / "reports")
    args = parser.parse_args()
    paths = {name: args.data_dir / name for name in ("register_a.csv", "register_b.csv", "sample_key.csv")}
    for path in paths.values():
        if not path.is_file():
            raise SystemExit(f"Required input does not exist: {path}")
    fields_a, rows_a = read_csv(paths["register_a.csv"])
    fields_b, rows_b = read_csv(paths["register_b.csv"])
    fields_key, rows_key = read_csv(paths["sample_key.csv"])
    if set(fields_a) != set(fields_b):
        raise SystemExit("Register headers differ")
    profile_a, internal_a = analyze_registry("A", rows_a, fields_a)
    profile_b, internal_b = analyze_registry("B", rows_b, fields_b)

    raw_overlap = internal_a["raw_name_values"] & internal_b["raw_name_values"]
    norm_overlap = internal_a["normalized_names"] & internal_b["normalized_names"]
    suffixless_overlap = internal_a["suffixless_names"] & internal_b["suffixless_names"]
    normalized_pair_examples = []
    for key in sorted(norm_overlap):
        if len(normalized_pair_examples) == 20:
            break
        normalized_pair_examples.append({
            "normalized": key,
            "register_a_forms": frequency_top(internal_a["normalized_name_forms"].get(key, Counter()), 5),
            "register_b_forms": frequency_top(internal_b["normalized_name_forms"].get(key, Counter()), 5),
        })

    key_profile = analyze_key(rows_key, internal_a, internal_b)
    result = {
        "source_files": {k: {"path": str(v), "bytes": v.stat().st_size} for k, v in paths.items()},
        "methodology": {
            "missing_value_rule": "Missing is counted for empty/whitespace-only values and case-insensitive NULL, N/A, NA, NONE, NAN, or <NA> markers; raw CSV strings are otherwise preserved.",
            "name_normalization_rule": "Unicode NFKD and diacritic removal, casefold, ampersand to 'and', punctuation/separators to spaces, and whitespace collapse. Legal suffix is retained for normalized overlap; suffix-stripped overlap is reported separately.",
            "duplicate_interpretation": "Repeated names and composite keys are candidate review groups, not assertions that the rows refer to the same company.",
            "date_formats": "Classifications use string shape. Slash/dash day-month order is reported ambiguous; no locale is assumed.",
        },
        "register_a": profile_a,
        "register_b": profile_b,
        "cross_registry_name_overlap": {
            "exact_raw_nonmissing_name_value_count": len(raw_overlap),
            "exact_raw_name_values_examples": sorted(raw_overlap)[:50],
            "normalized_nonmissing_name_value_count": len(norm_overlap),
            "normalized_overlap_examples": normalized_pair_examples,
            "overlap_after_legal_suffix_stripping_count": len(suffixless_overlap),
            "note": "Overlap counts unique name values, not matched record pairs or unique companies."
        },
        "sample_key": key_profile,
        "evaluation_guidance": {
            "metrics": "Against complete, adjudicated truth: TP is a predicted pair in the gold set; FP is a predicted pair absent from gold; FN is a gold pair not predicted. Precision=TP/(TP+FP), recall=TP/(TP+FN), F1=2PR/(P+R).",
            "limitation": "sample_key.csv has positive pairs plus explicit unmatched A records (one-sided rows). It covers 2,500 A endpoints, each classified as matched or unmatched. Pairwise scores on this A-side sample are valid only if all B links for each sampled A are exhaustive; representativeness is needed to generalize beyond it.",
            "split": "Group matched pairs by connected components of the bipartite graph formed by A/B IDs, so pairs sharing an endpoint remain in one split. Keep explicit unmatched A records as singleton groups. Use a deterministic grouped development/validation split; reserve validation until thresholds/features are frozen.",
            "leakage_risks": ["Same record endpoint or company represented across both splits", "Tuning repeatedly against validation labels", "Using sample_key as a matching feature or input at inference", "Learning normalization/thresholds from held-out records", "Treating unlisted pairs as negatives when the key may be incomplete"],
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "data_profile.json"
    md_path = args.output_dir / "data_profile.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    write_markdown(result, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


def write_markdown(profile: dict, path: Path) -> None:
    a, b = profile["register_a"], profile["register_b"]
    overlap, key = profile["cross_registry_name_overlap"], profile["sample_key"]
    lines = [
        "# Problem A data profile", "", "## Scope and method", "",
        "This report is generated from the supplied register and sample-key CSV files. It describes data patterns; it does not determine company matches.", "",
        f"Missing-value rule: {profile['methodology']['missing_value_rule']}", "",
        f"Name normalization: {profile['methodology']['name_normalization_rule']}", "",
        "## Registry sizes and IDs", "", "| Registry | Rows | Unique IDs | Duplicate ID values | Rows beyond first duplicate ID |", "|---|---:|---:|---:|---:|",
    ]
    for name, item in (("A", a), ("B", b)):
        lines.append(f"| {name} | {item['record_count']:,} | {item['record_ids']['unique_count']:,} | {item['record_ids']['duplicate_id_value_count']:,} | {item['record_ids']['duplicate_rows_beyond_first']:,} |")
    lines += ["", "## Missing values", "", "Missing means empty/whitespace-only or one of the documented null markers; it is not limited to empty strings.", ""]
    all_fields = list(a["columns"])
    lines += ["| Column | A missing | B missing |", "|---|---:|---:|"]
    for f in all_fields:
        lines.append(f"| `{f}` | {a['missing_values'][f]['missing_count']:,} ({a['missing_values'][f]['missing_pct']}%) | {b['missing_values'][f]['missing_count']:,} ({b['missing_values'][f]['missing_pct']}%) |")
    observed_markers = []
    for registry_name, item in (("A", a), ("B", b)):
        for field, stats in item["missing_values"].items():
            for marker, count in stats["missing_marker_counts"].items():
                if marker != "<blank>":
                    observed_markers.append(f"{registry_name}.{field} {marker}={count:,}")
    lines += ["", "Observed explicit null markers (besides blank/whitespace fields): " + (", ".join(observed_markers) or "none") + "."]
    lines += ["", "## Name lengths", "", "Character counts include punctuation and spaces in the raw field.", "", "| Registry | Count | Min | P25 | Median | P75 | P90 | P95 | Max | Mean |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, item in (("A", a["name_lengths"]), ("B", b["name_lengths"])):
        q = item["percentiles_chars"]
        lines.append(f"| {name} | {item['count']:,} | {item['min']} | {q['25']} | {q['50']} | {q['75']} | {q['90']} | {q['95']} | {item['max']} | {item['mean']} |")
    lines += ["", "## Legal suffixes, abbreviations, and observed variants", "", "Suffixes below are detected at the end of a name using a finite descriptive vocabulary. Counts can overlap only where the vocabulary itself contains related spellings; they are not match rules.", ""]
    for name, item in (("A", a), ("B", b)):
        lines.append(f"### Registry {name}")
        lines.append("")
        lines.append("Most frequent legal suffixes: " + (", ".join(f"{x['value']} ({x['count']:,})" for x in item["legal_suffixes_at_name_end"][:15]) or "none detected") + ".")
        lines.append("")
        lines.append("Observed abbreviation tokens: " + (", ".join(f"{k} ({v:,})" for k, v in item["name_abbreviation_token_counts"].items()) or "none from the tracked vocabulary") + ".")
        lines.append("")
        lines.append("Examples of raw name forms collapsing under case/punctuation/diacritic/spacing normalization:")
        lines.append("")
        lines.append("| Normalized value | Observed forms (count) |")
        lines.append("|---|---|")
        for group in item["top_name_variation_groups"][:15]:
            forms = "; ".join(f"{x['value']} ({x['count']})" for x in group["forms"])
            lines.append(f"| {group['normalized']} | {forms} |")
        lines.append("")
    lines += ["## City and jurisdiction patterns", ""]
    for name, item in (("A", a), ("B", b)):
        lines.append(f"### Registry {name}")
        lines.append("")
        lines.append("Jurisdictions: " + (", ".join(f"{x['value']} ({x['count']:,})" for x in item["jurisdiction_distribution"]) or "none") + ".")
        lines.append("")
        lines.append("Top city values: " + (", ".join(f"{x['value']} ({x['count']:,})" for x in item["city_distribution_top"][:20]) or "none") + ".")
        lines.append("")
        lines.append("Tracked city abbreviation-like tokens: " + (", ".join(f"{k} ({v:,})" for k, v in item["city_abbreviation_token_counts"].items()) or "none detected") + ".")
        lines.append("")
        lines.append("Case/whitespace variants among cities (examples):")
        lines.append("")
        for group in item["city_case_whitespace_variation_groups"][:10]:
            lines.append(f"- `{group['normalized']}`: " + "; ".join(f"{x['value']} ({x['count']})" for x in group["forms"]))
        if not item["city_case_whitespace_variation_groups"][:10]: lines.append("- None detected.")
        lines.append("")
    lines += ["## Address and incorporation-date formats", ""]
    for name, item in (("A", a), ("B", b)):
        lines.append(f"### Registry {name}")
        lines.append("")
        lines.append(f"Nonmissing addresses: {item['address_formatting_patterns']['nonmissing_address_count']:,}. Formatting-pattern counts (patterns may overlap): {json.dumps(item['address_formatting_patterns']['pattern_counts_may_overlap'], ensure_ascii=False)}.")
        lines.append("")
        lines.append("Incorporation date shapes: " + "; ".join(f"{fmt}: {count:,}" for fmt, count in item["incorporated_date_formats"]["formats"].items()) + ".")
        lines.append("Examples: " + json.dumps(item["incorporated_date_formats"]["examples"], ensure_ascii=False) + ".")
        lines.append("")
    lines += ["## Registry reference", "", "| Registry | Nonmissing | Missing | Unique nonmissing values | Duplicate values | Extra repeated rows |", "|---|---:|---:|---:|---:|---:|"]
    for name, item in (("A", a["registry_ref"]), ("B", b["registry_ref"])):
        lines.append(f"| {name} | {item['nonmissing_count']:,} | {item['missing_count']:,} | {item['unique_nonmissing_count']:,} | {item['duplicate_nonmissing_value_count']:,} | {item['duplicate_rows_beyond_first']:,} |")
    lines += ["", "Registry references are profiled for within-registry availability and repetition only. Do not presume cross-registry references share a namespace or semantics.", "", "## Cross-registry name overlap", "", f"- Exact raw nonmissing name values shared: **{overlap['exact_raw_nonmissing_name_value_count']:,}** unique strings.", f"- Shared values after case, punctuation, diacritic, ampersand, and whitespace normalization: **{overlap['normalized_nonmissing_name_value_count']:,}** unique normalized strings.", f"- Shared values after additionally stripping a recognized legal suffix: **{overlap['overlap_after_legal_suffix_stripping_count']:,}** unique normalized strings.", "", "These are name-value overlaps, not confirmed entity matches. A name can refer to multiple companies.", "", "## Within-registry duplicate candidates", "", "Repeated name groups are candidates for review only. Same-name records can be distinct companies; corroboration fields may themselves be missing or noisy.", ""]
    for name, item in (("A", a), ("B", b)):
        d = item["within_registry_name_repetition"]
        lines.append(f"### Registry {name}")
        lines.append("")
        for label, key in (("Exact raw name", "exact_raw_name"), ("Normalized name", "normalized_name"), ("Same normalized name + jurisdiction + city + address", "same_normalized_name_jurisdiction_city_address"), ("Exact full row", "exact_full_record")):
            s = d[key]
            lines.append(f"- {label}: {s['group_count']:,} groups, {s['record_count_in_groups']:,} records in those groups, {s['extra_records']:,} rows beyond first; largest group {s['largest_group']:,}.")
        lines.append("")
    lines += ["## Sample key", "", f"`sample_key.csv` has **{key['row_count']:,} rows**: {key['row_count_labeled_matches']:,} labeled match pairs, {key['row_count_explicit_unmatched_a_records']:,} rows with an A ID and blank B ID, and {key['row_count_explicit_unmatched_b_records']:,} rows with a B ID and blank A ID.", "", f"The key references {key['unique_a_record_ids']:,} unique A records and {key['unique_b_record_ids']:,} unique B records. Of the labeled match pairs, {key['a_ids_in_multiple_pairs']:,} A IDs and {key['b_ids_in_multiple_pairs']:,} B IDs are reused; this is not strictly one-to-one.", "", f"Unique explicitly unmatched sampled records: {key['unmatched_sampled_company_records']:,}. Key endpoints absent from their corresponding register: {key['labeled_endpoints_missing_from_register_count']:,}.", "", "Name comparison among labeled pairs: " + "; ".join(f"{k}: {v:,}" for k, v in key["labeled_match_name_comparison"]["counts"].items()) + ".", "", f"The labeled-match graph has {key['matched_pair_component_groups']['component_count']:,} connected components; component size by pair edges ranges from {key['matched_pair_component_groups']['component_size_in_pair_edges']['min']} to {key['matched_pair_component_groups']['component_size_in_pair_edges']['max']}, with median {key['matched_pair_component_groups']['component_size_in_pair_edges']['median']}.", "", "## Measuring precision, recall, and F1", "", "Against complete adjudicated truth for the evaluation population: TP is a predicted pair present in gold; FP is a prediction not present in gold; FN is a gold pair not predicted. Precision = TP/(TP+FP), recall = TP/(TP+FN), and F1 = 2PR/(P+R).", "", "The key provides positive pairs and explicit unmatched A/B records where one endpoint is blank. Those unmatched labels support record-level false-positive checks only if they are representative of the evaluation population. If the key is sampled or positive links are incomplete, unlisted pairs are not automatically negative and pairwise precision/recall may be biased. Confirm label coverage before publishing a score.", "", "## Leakage-safe development and validation", "", "- Split matched pairs by connected components of the bipartite graph over A/B record IDs; keep every edge sharing an endpoint together. Keep explicit unmatched records grouped by their sampled A endpoint. A random row split leaks repeated endpoints.", "- Make a deterministic grouped development/validation split. Tune features and thresholds on development, then use validation once for a final estimate.", "- Keep the key out of inference features and candidate generation. Do not derive rules or blocking keys from validation labels.", "- Check whether the sample is representative and whether all true links for its endpoints are listed. Do not treat absent key pairs as negatives without that guarantee.", "- Components prevent endpoint overlap but do not prove separate components are separate companies; review any non-endpoint leakage when making the split.", "", "## Recommendations for matching design", "", "1. Use multiple complementary candidate signals; exact and normalized name overlap miss spelling, abbreviation, and legal-form variation.", "2. Treat suffix stripping and abbreviation expansion as features or candidate-generation aids, not identity proof. Preserve raw values.", "3. Use jurisdiction, city, address, incorporation date, and registry references as corroborating evidence when present. Missing fields must be neutral, not negative evidence.", "4. Preserve ambiguity in slash/dash dates; year-only values have lower resolution.", "5. Account for one-to-many label structure and within-registry duplicate candidates rather than assuming a one-to-one mapping.", "6. Make claims against a defined, adequately sampled gold set with a leakage-safe split and documented coverage.", "", "## Machine-readable details", "", "See `data_profile.json` for column-level percentages, distributions, variant examples, and cross-registry overlaps.", ""]
    lines = [line for line in lines if not line.startswith("The key provides positive pairs and explicit unmatched A/B records")]
    section = lines.index("## Measuring precision, recall, and F1")
    lines[section:section] = [
        f"The key references {key['unique_a_record_ids']:,} unique A records: {key['unique_matched_a_record_ids']:,} have at least one labeled match and {key['unique_explicit_unmatched_a_records']:,} are explicitly unmatched. All unique A IDs in the file are represented in one of those categories: {key['a_sample_partition']['all_key_a_records_classified']}.",
        "",
    ]
    section = lines.index("## Measuring precision, recall, and F1")
    lines.insert(section + 2, "If the listed links are exhaustive for those sampled A records, pairwise metrics can be measured on this 2,500-record A-side sample. This does not establish performance across all 50,000 registry records. Confirm sample representativeness and link completeness before publishing scores.")
    graph_line = next(i for i, line in enumerate(lines) if line.startswith("The labeled-match graph has "))
    lines.insert(graph_line + 1, f"Including each explicitly unmatched A record as a singleton gives {key['validation_group_count_including_unmatched']:,} endpoint-disjoint validation groups.")
    examples = key["labeled_match_name_comparison"]["examples"].get("name_differs_after_normalization", [])[:5]
    if examples:
        lines += ["", "Examples of differing names in labeled match pairs (descriptive examples, not rules):", "", "| Register A name | Register B name |", "|---|---|"]
        lines.extend(f"| {x['a_name']} | {x['b_name']} |" for x in examples)
    path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
