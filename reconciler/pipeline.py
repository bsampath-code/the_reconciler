"""Label-free production pipeline for Problem A.

This module is the single execution path used by ``run.sh`` and the production
benchmark. It deliberately has no imports from the evaluation package and
never reads ``sample_key.csv``.
"""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import tempfile
import time
from collections.abc import Callable
from collections import Counter
from typing import Any

from .blocking import CandidateGenerator
from .features import FeatureExtractor
from .matching import NAME_FORWARD_WEIGHTS, WeightedScorer


# The selected nested-CV configuration was all:name_forward:all_features:max_f1
# in every outer fold. This is the median of the five inner-selected thresholds
# (3.665513401434742), frozen as a deployment parameter; no labels are loaded at
# inference time.
PRODUCTION_THRESHOLD = 3.665513401434742
PRODUCTION_BLOCKING_STRATEGIES = None  # None means the full STRATEGIES tuple.
MAX_PAIRS_PER_BLOCK = 2000
REQUIRED_COLUMNS = (
    "record_id", "name", "jurisdiction", "city", "address_line",
    "incorporated", "registry_ref",
)


def read_registry(path: str | Path) -> list[dict[str, str | None]]:
    """Read a registry with csv's standard missing-value semantics preserved.

    Empty cells remain empty strings for the existing normalization layer to
    recognize as missing; strings such as ``"NA"`` are not rewritten here.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Registry input is not a file: {source}")

    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, restkey="__extra_columns__")
        headers = reader.fieldnames
        if headers is None:
            raise ValueError(f"Registry CSV has no header row: {source}")
        duplicates = sorted(name for name, count in Counter(headers).items() if count > 1)
        if duplicates:
            raise ValueError(f"Registry CSV has duplicate columns in {source}: {', '.join(duplicates)}")
        missing = [column for column in REQUIRED_COLUMNS if column not in headers]
        if missing:
            raise ValueError(f"Registry CSV is missing required columns in {source}: {', '.join(missing)}")

        rows: list[dict[str, str | None]] = []
        seen_ids: set[str] = set()
        for row in reader:
            if row.pop("__extra_columns__", None) is not None:
                raise ValueError(f"Registry CSV row {reader.line_num} has more values than its header: {source}")
            record_id = row.get("record_id")
            if record_id is None or not record_id.strip():
                raise ValueError(f"Registry CSV row {reader.line_num} has a blank record_id: {source}")
            if record_id in seen_ids:
                raise ValueError(f"Registry CSV has duplicate record_id {record_id!r}: {source}")
            seen_ids.add(record_id)
            rows.append(dict(row))
        return rows


def run_pipeline(
    register_a_path: str | Path,
    register_b_path: str | Path,
    output_path: str | Path,
    *,
    stage_callback: Callable[[str, float], None] | None = None,
) -> dict[str, Any]:
    """Run the full two-registry process and write headerless match pairs.

    Stage callback values are wall seconds. Candidate generation is timed
    separately from pair scoring because CandidateGenerator fully builds its
    deduplicated index before yielding the first pair.
    """
    input_a = Path(register_a_path).resolve()
    input_b = Path(register_b_path).resolve()
    output_resolved = Path(output_path).resolve()
    if output_resolved in (input_a, input_b):
        raise ValueError("Output path must not overwrite either registry input")

    pipeline_started = time.perf_counter()

    def record_stage(name: str, started: float) -> None:
        if stage_callback is not None:
            stage_callback(name, time.perf_counter() - started)

    started = time.perf_counter()
    a_rows = read_registry(register_a_path)
    b_rows = read_registry(register_b_path)
    record_stage("csv_loading", started)

    started = time.perf_counter()
    extractor = FeatureExtractor(a_rows, b_rows)
    record_stage("feature_preparation", started)

    generator = CandidateGenerator(
        max_pairs_per_block=MAX_PAIRS_PER_BLOCK,
        strategies=PRODUCTION_BLOCKING_STRATEGIES,
        candidate_storage="memory",
    )
    candidates = iter(generator.generate(a_rows, b_rows))
    started = time.perf_counter()
    first_candidate = next(candidates, None)
    record_stage("candidate_generation_and_deduplication", started)
    candidate_count = generator.last_candidate_count

    scorer = WeightedScorer(
        threshold=PRODUCTION_THRESHOLD,
        weights=NAME_FORWARD_WEIGHTS,
        require_independent_evidence=True,
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    scored_count = 0
    match_count = 0
    started = time.perf_counter()
    with tempfile.SpooledTemporaryFile(
        max_size=2 * 1024 * 1024, mode="w+", encoding="utf-8", newline=""
    ) as staged_matches:
        writer = csv.writer(staged_matches, lineterminator="\n")
        candidate = first_candidate
        while candidate is not None:
            scored = scorer.score_candidate(candidate, extractor)
            scored_count += 1
            if scored.is_match:
                writer.writerow((candidate.a_record_id, candidate.b_record_id))
                match_count += 1
            candidate = next(candidates, None)
        record_stage("feature_extraction_and_scoring", started)
        started = time.perf_counter()
        staged_matches.seek(0)
        with output.open("w", encoding="utf-8", newline="") as stream:
            shutil.copyfileobj(staged_matches, stream, length=1024 * 1024)
        record_stage("csv_writing", started)

    return {
        "a_records": len(a_rows),
        "b_records": len(b_rows),
        "candidate_pairs": candidate_count,
        "candidate_pairs_by_strategy": {
            name: stats["pairs_generated"] for name, stats in generator.last_stats.items()
        },
        "candidate_generation_seconds_by_strategy": generator.last_stage_seconds,
        "scored_pairs": scored_count,
        "output_records": match_count,
        "output_path": str(output.resolve()),
        "threshold": PRODUCTION_THRESHOLD,
        "blocking_strategies": "all",
        "weight_set": "name_forward",
        "feature_set": "all_features",
        "sample_key_read": False,
        "labeled_a_filter": False,
        "all_a_records_processed": True,
        "all_b_records_indexed": True,
        "total_pipeline_seconds": time.perf_counter() - pipeline_started,
    }
