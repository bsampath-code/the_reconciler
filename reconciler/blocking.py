"""Deterministic, multi-strategy candidate generation for company records.

Blocking only proposes record pairs. It does not score or decide matches.
Blocks are processed one strategy at a time, common blocks are bounded, and
candidate provenance is retained after pairs are deduplicated.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import hashlib
import re
import sqlite3
import tempfile
import time
from typing import Any

from .normalization import (
    core_company_name,
    is_missing_value,
    normalize_address,
    normalize_city,
    normalize_company_name,
    normalize_jurisdiction,
)


STRATEGIES = (
    "exact_name",
    "core_name",
    "token",
    "char_ngram",
    "prefix",
    "phonetic",
    "city_token",
    "jurisdiction_token",
    "city_jurisdiction_name",
    "city_jurisdiction",
    "city_jurisdiction_year",
    "city_year",
    "jurisdiction_year",
    "incorporation_year",
    "year_suffix",
    "city_suffix",
    "jurisdiction_suffix",
    "city_jurisdiction_suffix",
    "address_exact",
    "address_bigram",
    "address_token",
    "abbreviation_signature",
    "first_last_token",
)

_SOUNDEX_CODES = {
    **dict.fromkeys("BFPV", "1"),
    **dict.fromkeys("CGJKQSXZ", "2"),
    **dict.fromkeys("DT", "3"),
    "L": "4",
    **dict.fromkeys("MN", "5"),
    "R": "6",
}
_NON_ASCII_LETTERS = re.compile(r"[^A-Z]")
_COMMON_SHORT_TOKENS = {"and", "for", "the", "of"}
_STRATEGY_CAP_FACTORS = {
    "exact_name": 4.0,
    "core_name": 4.0,
    "token": 1.0,
    "char_ngram": 0.08,
    "prefix": 0.5,
    "phonetic": 0.25,
    "city_token": 0.25,
    "jurisdiction_token": 0.5,
    "city_jurisdiction_name": 0.25,
    "city_jurisdiction": 20.0,
    "city_jurisdiction_year": 2.0,
    "city_year": 4.0,
    "jurisdiction_year": 4.0,
    "incorporation_year": 0.5,
    "year_suffix": 2.0,
    "city_suffix": 10.0,
    "jurisdiction_suffix": 10.0,
    "city_jurisdiction_suffix": 40.0,
    "address_exact": 4.0,
    "address_bigram": 0.5,
    "address_token": 0.25,
    "abbreviation_signature": 0.5,
    "first_last_token": 0.5,
}


@dataclass(frozen=True, slots=True)
class CandidatePair:
    """A proposed A/B pair and the strategies that emitted it."""

    a_record_id: str
    b_record_id: str
    provenance: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _PreparedRecord:
    record_id: str
    normalized_name: str | None
    core_name: str | None
    core_tokens: tuple[str, ...]
    city: str | None
    jurisdiction: str | None
    address: str | None
    address_tokens: tuple[str, ...]
    incorporated_year: str | None
    legal_suffix: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class LabelSplit:
    """Development/validation partitions with endpoint-disjoint groups."""

    development_pairs: tuple[tuple[str, str], ...]
    validation_pairs: tuple[tuple[str, str], ...]
    development_unmatched_a: tuple[str, ...]
    validation_unmatched_a: tuple[str, ...]
    development_unmatched_b: tuple[str, ...]
    validation_unmatched_b: tuple[str, ...]
    development_group_count: int
    validation_group_count: int


def _soundex(token: str) -> str | None:
    """Small, deterministic English Soundex key for one normalized token."""
    letters = _NON_ASCII_LETTERS.sub("", token.upper())
    if len(letters) < 4:
        return None
    first = letters[0]
    previous = _SOUNDEX_CODES.get(first, "")
    digits = []
    for letter in letters[1:]:
        code = _SOUNDEX_CODES.get(letter, "")
        if code and code != previous:
            digits.append(code)
        previous = code
    return (first + "".join(digits) + "000")[:4]


def _resolve_city(value: Any, address: Any, city_vocabulary: set[str]) -> str | None:
    """Use known city values to recover a city embedded in a noisy field."""
    for source in (value, address):
        normalized = normalize_city(source)
        if not normalized:
            continue
        if normalized in city_vocabulary:
            return normalized
        # Fields sometimes contain a street/address followed by the city.
        # Only accept a suffix from the observed city vocabulary.
        # Check only suffixes at word boundaries. Scanning the whole observed
        # city vocabulary here made preparation O(records × unique cities).
        words = normalized.split()
        for start in range(1, len(words)):
            suffix = " ".join(words[start:])
            if suffix in city_vocabulary:
                return suffix
    return None


def _prepare(record: Mapping[str, Any], city_vocabulary: set[str]) -> _PreparedRecord:
    raw_id = record.get("record_id")
    if raw_id is None or not str(raw_id).strip():
        raise ValueError("Every record must have a nonmissing record_id")
    # IDs are opaque identifiers: retain their CSV text exactly for output.
    record_id = str(raw_id)
    norm_name = normalize_company_name(record.get("name"))
    core = core_company_name(record.get("name"))
    core_tokens = tuple(core.split()) if core else ()
    address = normalize_address(record.get("address_line"))
    incorporated = record.get("incorporated")
    year_match = re.search(r"(?<!\d)(\d{4})(?!\d)", str(incorporated)) if not is_missing_value(incorporated) else None
    year = year_match.group(1) if year_match and 1 <= int(year_match.group(1)) <= 9999 else None
    name_tokens = tuple(norm_name.split()) if norm_name else ()
    core_tokens = tuple(core.split()) if core else ()
    suffix = name_tokens[len(core_tokens):] if core_tokens and name_tokens[:len(core_tokens)] == core_tokens else ()
    return _PreparedRecord(
        record_id=record_id,
        normalized_name=norm_name,
        core_name=core,
        core_tokens=core_tokens,
        city=_resolve_city(record.get("city"), record.get("address_line"), city_vocabulary),
        jurisdiction=normalize_jurisdiction(record.get("jurisdiction")),
        address=address,
        address_tokens=tuple(address.split()) if address else (),
        incorporated_year=year,
        legal_suffix=suffix,
    )


def _block_keys(record: _PreparedRecord, strategy: str, ngram_size: int) -> set[tuple[str, ...]]:
    tokens = tuple(t for t in record.core_tokens if len(t) >= 2 and t not in _COMMON_SHORT_TOKENS)
    if strategy == "exact_name":
        return {("name", record.normalized_name)} if record.normalized_name else set()
    if strategy == "core_name":
        return {("core", record.core_name)} if record.core_name else set()
    if strategy == "token":
        return {("token", token) for token in tokens}
    if strategy == "char_ngram":
        keys = set()
        for token in tokens:
            if len(token) < ngram_size:
                continue
            keys.update(("ngram", token[i:i + ngram_size]) for i in range(len(token) - ngram_size + 1))
        return keys
    if strategy == "prefix":
        if not tokens:
            return set()
        first, last = tokens[0], tokens[-1]
        keys = {("first_prefix", first[:4])}
        if first != last:
            keys.add(("edge_prefix", first[:4], last[:4]))
        return keys
    if strategy == "phonetic":
        return {("soundex", code) for token in tokens if (code := _soundex(token))}
    if strategy == "city_token":
        return {("city_token", record.city, token) for token in tokens} if record.city else set()
    if strategy == "jurisdiction_token":
        return {("jurisdiction_token", record.jurisdiction, token) for token in tokens} if record.jurisdiction else set()
    if strategy == "city_jurisdiction_name":
        if not (record.city and record.jurisdiction and tokens):
            return set()
        return {("city_jurisdiction", record.city, record.jurisdiction, token) for token in tokens}
    if strategy == "city_jurisdiction":
        if not (record.city and record.jurisdiction):
            return set()
        return {("city_jurisdiction_only", record.city, record.jurisdiction)}
    if strategy == "city_jurisdiction_year":
        if not (record.city and record.jurisdiction and record.incorporated_year):
            return set()
        return {("city_jurisdiction_year", record.city, record.jurisdiction, record.incorporated_year)}
    if strategy == "city_year":
        if not (record.city and record.incorporated_year):
            return set()
        return {("city_year", record.city, record.incorporated_year)}
    if strategy == "jurisdiction_year":
        if not (record.jurisdiction and record.incorporated_year):
            return set()
        return {("jurisdiction_year", record.jurisdiction, record.incorporated_year)}
    if strategy == "incorporation_year":
        return {("incorporation_year", record.incorporated_year)} if record.incorporated_year else set()
    if strategy == "year_suffix":
        if not (record.incorporated_year and record.legal_suffix):
            return set()
        return {("year_suffix", record.incorporated_year, *record.legal_suffix)}
    if strategy == "city_suffix":
        if not (record.city and record.legal_suffix):
            return set()
        return {("city_suffix", record.city, *record.legal_suffix)}
    if strategy == "jurisdiction_suffix":
        if not (record.jurisdiction and record.legal_suffix):
            return set()
        return {("jurisdiction_suffix", record.jurisdiction, *record.legal_suffix)}
    if strategy == "city_jurisdiction_suffix":
        if not (record.city and record.jurisdiction and record.legal_suffix):
            return set()
        return {("city_jurisdiction_suffix", record.city, record.jurisdiction, *record.legal_suffix)}
    if strategy == "address_exact":
        return {("address_exact", record.address)} if record.address else set()
    if strategy == "address_bigram":
        return {
            ("address_bigram", left, right)
            for left, right in zip(record.address_tokens, record.address_tokens[1:])
            if (len(left) >= 3 or any(ch.isdigit() for ch in left))
            and (len(right) >= 3 or any(ch.isdigit() for ch in right))
        }
    if strategy == "address_token":
        return {
            ("address_token", token)
            for token in record.address_tokens
            if len(token) >= 4 or any(ch.isdigit() for ch in token)
        }
    if strategy == "abbreviation_signature":
        if len(tokens) < 2:
            return set()
        initials = "".join(token[0] for token in tokens)
        return {("initials", initials)}
    if strategy == "first_last_token":
        if len(tokens) < 2:
            return set()
        return {("first_last", tokens[0], tokens[-1])}
    raise ValueError(f"Unknown blocking strategy: {strategy}")


class CandidateGenerator:
    """Generate deduplicated candidates from independent bounded blocks.

    Args:
        max_pairs_per_block: Base fanout used to derive each strategy's block
            limit. Exact/core-name blocks receive a larger allowance; noisy
            character/phonetic blocks receive a smaller one. Other blocks
            remain eligible when any single block is skipped.
        ngram_size: Character n-gram width used for the spelling-variation
            block. Three is a useful default for short company-name tokens.
        strategies: Optional subset of known block strategies. Defaults to all
            strategies in their stable declared order.
        candidate_storage: ``"memory"`` uses a Python dictionary; ``"sqlite"``
            uses a temporary disk-backed table to lower peak RSS. The returned
            candidate contract is identical.
        strategy_cap_factors: Optional per-strategy overrides for the base
            fanout multiplier. Overrides are tuning controls, not match rules.
    """

    def __init__(
        self,
        max_pairs_per_block: int = 1000,
        ngram_size: int = 3,
        strategies: Iterable[str] | None = None,
        candidate_storage: str = "memory",
        strategy_cap_factors: Mapping[str, float] | None = None,
    ) -> None:
        if max_pairs_per_block < 1:
            raise ValueError("max_pairs_per_block must be at least 1")
        if ngram_size < 2:
            raise ValueError("ngram_size must be at least 2")
        self.max_pairs_per_block = max_pairs_per_block
        self.ngram_size = ngram_size
        chosen = tuple(STRATEGIES if strategies is None else strategies)
        unknown = set(chosen) - set(STRATEGIES)
        if unknown:
            raise ValueError(f"Unknown blocking strategies: {', '.join(sorted(unknown))}")
        if len(chosen) != len(set(chosen)):
            raise ValueError("Blocking strategies must not contain duplicates")
        if candidate_storage not in {"memory", "sqlite"}:
            raise ValueError("candidate_storage must be 'memory' or 'sqlite'")
        factors = dict(_STRATEGY_CAP_FACTORS)
        if strategy_cap_factors:
            unknown_factors = set(strategy_cap_factors) - set(STRATEGIES)
            if unknown_factors:
                raise ValueError(f"Unknown strategy cap factors: {', '.join(sorted(unknown_factors))}")
            if any(value <= 0 for value in strategy_cap_factors.values()):
                raise ValueError("Strategy cap factors must be positive")
            factors.update(strategy_cap_factors)
        self.strategies = chosen
        self.candidate_storage = candidate_storage
        self.strategy_cap_factors = factors
        self.last_stats: dict[str, dict[str, int]] = {}
        self.last_stage_seconds: dict[str, float] = {}
        self.last_candidate_count = 0

    def _block_limit(self, strategy: str) -> int:
        """Give exact identity blocks more room than noisy fuzzy blocks."""
        return max(1, int(self.max_pairs_per_block * self.strategy_cap_factors[strategy]))

    @staticmethod
    def _prepare_side(records: Iterable[Mapping[str, Any]], side: str, city_vocabulary: set[str]) -> list[_PreparedRecord]:
        prepared = [_prepare(record, city_vocabulary) for record in records]
        ids = [r.record_id for r in prepared]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate record_id found in register {side}")
        return prepared

    def _combined_index(
        self,
        records_a: list[_PreparedRecord],
        records_b: list[_PreparedRecord],
        strategy: str,
    ) -> dict[tuple[str, ...], tuple[list[int], list[int]]]:
        """Build one inverted index with side-specific postings in one pass."""
        index: dict[tuple[str, ...], tuple[list[int], list[int]]] = {}
        for side, records in enumerate((records_a, records_b)):
            for record_index, record in enumerate(records):
                for key in _block_keys(record, strategy, self.ngram_size):
                    postings = index.get(key)
                    if postings is None:
                        postings = ([], [])
                        index[key] = postings
                    postings[side].append(record_index)
        return index

    def generate(
        self,
        records_a: Iterable[Mapping[str, Any]],
        records_b: Iterable[Mapping[str, Any]],
        *,
        city_vocabulary: set[str] | None = None,
        target_a_ids: set[str] | None = None,
    ) -> Iterator[CandidatePair]:
        """Yield stable, deduplicated candidates with provenance.

        Consume the iterator to completion before reading ``last_stats`` or
        ``last_candidate_count``. Candidate pairs are yielded in record-ID order.
        """
        records_a, records_b = list(records_a), list(records_b)
        if city_vocabulary is None:
            city_vocabulary = {
                city
                for record in (*records_a, *records_b)
                if not is_missing_value(record.get("city"))
                and not any(ch.isdigit() for ch in str(record.get("city")))
                if (city := normalize_city(record.get("city"))) and len(city.split()) <= 5
            }
        prepared_a = sorted(self._prepare_side(records_a, "A", city_vocabulary), key=lambda item: item.record_id)
        prepared_b = sorted(self._prepare_side(records_b, "B", city_vocabulary), key=lambda item: item.record_id)
        a_record_ids = [record.record_id for record in prepared_a]
        b_record_ids = [record.record_id for record in prepared_b]
        b_count = len(b_record_ids)
        allowed_a_indices = None if target_a_ids is None else {
            i for i, record_id in enumerate(a_record_ids) if record_id in target_a_ids
        }
        # A bit mask avoids storing a set of strategy strings for every pair.
        strategy_bits = {name: 1 << i for i, name in enumerate(self.strategies)}
        pair_provenance: dict[int, int] = {}
        temp_directory = None
        connection = None
        if self.candidate_storage == "sqlite":
            temp_directory = tempfile.TemporaryDirectory(prefix="solvendo-blocking-")
            connection = sqlite3.connect(f"{temp_directory.name}/pairs.sqlite3")
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute("PRAGMA cache_size=-16384")
            connection.execute("CREATE TABLE candidates (pair_code INTEGER PRIMARY KEY, provenance INTEGER NOT NULL)")
        self.last_stats = {
            name: {"block_pair_limit": self._block_limit(name), "shared_blocks": 0, "skipped_blocks": 0,
                  "potential_pairs": 0, "pairs_generated": 0}
            for name in self.strategies
        }
        self.last_stage_seconds = {}

        for strategy in self.strategies:
            strategy_started = time.perf_counter()
            index = self._combined_index(prepared_a, prepared_b, strategy)
            stats = self.last_stats[strategy]
            shared_keys = sorted(key for key, (left, right) in index.items() if left and right)
            stats["shared_blocks"] = len(shared_keys)
            bit = strategy_bits[strategy]
            for key in shared_keys:
                block_a_indices, block_b_indices = index[key]
                block_pairs = len(block_a_indices) * len(block_b_indices)
                stats["potential_pairs"] += block_pairs
                if block_pairs > stats["block_pair_limit"]:
                    stats["skipped_blocks"] += 1
                    continue
                batch = []
                for a_index in block_a_indices:
                    if allowed_a_indices is not None and a_index not in allowed_a_indices:
                        continue
                    for b_index in block_b_indices:
                        pair_code = a_index * b_count + b_index
                        if connection is not None:
                            batch.append((pair_code, bit))
                            if len(batch) >= 8192:
                                cursor = connection.executemany(
                                    "INSERT INTO candidates VALUES (?, ?) "
                                    "ON CONFLICT(pair_code) DO UPDATE SET "
                                    "provenance = provenance | excluded.provenance "
                                    "WHERE (provenance & excluded.provenance) = 0",
                                    batch,
                                )
                                stats["pairs_generated"] += cursor.rowcount
                                batch.clear()
                            continue
                        old = pair_provenance.get(pair_code, 0)
                        if not old & bit:
                            stats["pairs_generated"] += 1
                        pair_provenance[pair_code] = old | bit
                if connection is not None and batch:
                    cursor = connection.executemany(
                        "INSERT INTO candidates VALUES (?, ?) "
                        "ON CONFLICT(pair_code) DO UPDATE SET "
                        "provenance = provenance | excluded.provenance "
                        "WHERE (provenance & excluded.provenance) = 0",
                        batch,
                    )
                    stats["pairs_generated"] += cursor.rowcount
                if connection is not None:
                    connection.commit()
            # The per-strategy inverted indices can be released before building
            # the next set, keeping peak memory below an all-strategies index.
            del index
            self.last_stage_seconds[strategy] = time.perf_counter() - strategy_started

        self.last_candidate_count = (
            connection.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
            if connection is not None else len(pair_provenance)
        )
        try:
            if connection is None:
                pair_iterator = ((code, pair_provenance[code]) for code in sorted(pair_provenance))
            else:
                pair_iterator = connection.execute("SELECT pair_code, provenance FROM candidates ORDER BY pair_code")
            for pair_code, mask in pair_iterator:
                a_index, b_index = divmod(pair_code, b_count)
                yield CandidatePair(
                    a_record_ids[a_index], b_record_ids[b_index],
                    tuple(name for name in self.strategies if mask & strategy_bits[name]),
                )
        finally:
            if connection is not None:
                connection.close()
            if temp_directory is not None:
                temp_directory.cleanup()


def split_sample_key(
    rows: Iterable[Mapping[str, Any]],
    validation_fraction: float = 0.2,
    seed: str = "solvendo-problem-a-v1",
) -> LabelSplit:
    """Split labeled pairs by connected component, keeping endpoints disjoint.

    Rows with exactly one populated endpoint are explicit unmatched labels and
    are assigned with that endpoint's connected component (or a singleton
    component). The same endpoint can therefore never appear in both splits.
    """
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    pairs: list[tuple[str, str]] = []
    unmatched_a: list[str] = []
    unmatched_b: list[str] = []
    parent: dict[str, str] = {}

    def find(node: str) -> str:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            # A stable root independent of CSV row order.
            low, high = sorted((root_left, root_right))
            parent[high] = low

    for row in rows:
        a_raw, b_raw = row.get("a_record_id"), row.get("b_record_id")
        a_id = None if is_missing_value(a_raw) else str(a_raw).strip()
        b_id = None if is_missing_value(b_raw) else str(b_raw).strip()
        if a_id and b_id:
            pairs.append((a_id, b_id))
            union("A:" + a_id, "B:" + b_id)
        elif a_id:
            unmatched_a.append(a_id)
            find("A:" + a_id)
        elif b_id:
            unmatched_b.append(b_id)
            find("B:" + b_id)

    nodes_by_root: dict[str, list[str]] = defaultdict(list)
    for node in sorted(parent):
        nodes_by_root[find(node)].append(node)
    group_key_by_root = {root: min(nodes) for root, nodes in nodes_by_root.items()}
    root_split = {}
    for root, group_key in group_key_by_root.items():
        digest = hashlib.sha256(f"{seed}:{group_key}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") / (2**64)
        root_split[root] = "validation" if bucket < validation_fraction else "development"

    def partition(node: str) -> str:
        return root_split[find(node)]

    dev_pairs, val_pairs = [], []
    for a_id, b_id in sorted(pairs):
        (val_pairs if partition("A:" + a_id) == "validation" else dev_pairs).append((a_id, b_id))
    dev_a = sorted({item for item in unmatched_a if partition("A:" + item) == "development"})
    val_a = sorted({item for item in unmatched_a if partition("A:" + item) == "validation"})
    dev_b = sorted({item for item in unmatched_b if partition("B:" + item) == "development"})
    val_b = sorted({item for item in unmatched_b if partition("B:" + item) == "validation"})

    dev_endpoints = {"A:" + a for a, _ in dev_pairs} | {"B:" + b for _, b in dev_pairs} | {"A:" + a for a in dev_a} | {"B:" + b for b in dev_b}
    val_endpoints = {"A:" + a for a, _ in val_pairs} | {"B:" + b for _, b in val_pairs} | {"A:" + a for a in val_a} | {"B:" + b for b in val_b}
    if dev_endpoints & val_endpoints:
        raise RuntimeError("Endpoint leakage detected between development and validation splits")

    return LabelSplit(
        tuple(dev_pairs), tuple(val_pairs), tuple(dev_a), tuple(val_a), tuple(dev_b), tuple(val_b),
        sum(1 for value in root_split.values() if value == "development"),
        sum(1 for value in root_split.values() if value == "validation"),
    )


def recall_against_pairs(candidates: Iterable[CandidatePair], gold_pairs: Iterable[tuple[str, str]]) -> dict[str, int | float]:
    """Calculate candidate recall against known positive pairs."""
    result, _ = recall_against_pair_sets(candidates, {"gold": gold_pairs})
    return result["gold"]


def recall_against_pair_sets(
    candidates: Iterable[CandidatePair],
    pair_sets: Mapping[str, Iterable[tuple[str, str]]],
) -> tuple[dict[str, dict[str, int | float]], int]:
    """Stream candidates once to score recall against several positive sets."""
    gold_sets = {name: set(pairs) for name, pairs in pair_sets.items()}
    found = {name: set() for name in gold_sets}
    candidate_count = 0
    for candidate in candidates:
        candidate_count += 1
        pair = (candidate.a_record_id, candidate.b_record_id)
        for name, gold in gold_sets.items():
            if pair in gold:
                found[name].add(pair)
    result = {}
    for name, gold in gold_sets.items():
        covered = len(found[name])
        result[name] = {
            "gold_pairs": len(gold),
            "covered_pairs": covered,
            "missed_pairs": len(gold) - covered,
            "recall": covered / len(gold) if gold else 0.0,
        }
    return result, candidate_count
