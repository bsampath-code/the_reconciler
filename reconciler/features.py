"""Pairwise company comparison features for entity resolution.

The feature layer is deterministic and label-free. It keeps missing fields
explicit, computes corpus rarity from the supplied registries, and records the
blocking provenance that made a pair eligible for scoring.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
import math
from typing import Any

from .blocking import CandidatePair
from .normalization import (
    core_company_name,
    is_missing_value,
    normalize_address,
    normalize_city,
    normalize_company_name,
    normalize_jurisdiction,
    ParsedDate,
    parse_incorporated_date,
)

_NAME_BLOCKS = frozenset({"exact_name", "core_name", "token", "prefix", "phonetic", "char_ngram",
                          "abbreviation_signature", "first_last_token", "city_jurisdiction_name",
                          "city_token", "jurisdiction_token"})
_GEOGRAPHY_BLOCKS = frozenset({"city_jurisdiction", "city_jurisdiction_year", "city_year",
                               "jurisdiction_year", "city_suffix", "jurisdiction_suffix",
                               "city_jurisdiction_suffix"})
_ADDRESS_BLOCKS = frozenset({"address_exact", "address_bigram", "address_token"})
_FUZZY_NAME_BLOCKS = frozenset({"token", "prefix", "phonetic", "char_ngram", "abbreviation_signature",
                                "first_last_token"})


def _char_ngrams(value: str | None, size: int = 3) -> frozenset[str]:
    if not value:
        return frozenset()
    text = " ".join(value.split())
    if len(text) < size:
        return frozenset((text,)) if text else frozenset()
    return frozenset(text[i:i + size] for i in range(len(text) - size + 1))


def _levenshtein_similarity(left: str | None, right: str | None) -> float:
    """Normalized Levenshtein similarity using Myers bit-parallel distance."""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if len(left) < len(right):
        left, right = right, left
    pattern_length = len(right)
    equality_masks: dict[str, int] = {}
    for index, char in enumerate(right):
        equality_masks[char] = equality_masks.get(char, 0) | (1 << index)
    pv, mv = ~0, 0
    distance = pattern_length
    high_bit = 1 << (pattern_length - 1)
    for char in left:
        eq = equality_masks.get(char, 0)
        xv = eq | mv
        xh = (((eq & pv) + pv) ^ pv) | eq
        ph = mv | ~(xh | pv)
        mh = pv & xh
        if ph & high_bit:
            distance += 1
        elif mh & high_bit:
            distance -= 1
        ph = (ph << 1) | 1
        mh <<= 1
        pv = mh | ~(xv | ph)
        mv = ph & xv
    return 1.0 - distance / max(len(left), len(right))


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    if not left or not right:
        return 0.0
    intersection = len(left & right)
    union_size = len(left) + len(right) - intersection
    return intersection / union_size if union_size else 0.0


def _date_relation(a: ParsedDate, b: ParsedDate) -> tuple[float, float, float]:
    """Return exact agreement, year agreement, and known incompatibility."""
    if not a.value or not b.value:
        return 0.0, 0.0, 0.0
    year_a, year_b = a.value[:4], b.value[:4]
    exact = float(a.precision == b.precision == "day" and a.value == b.value)
    year_agreement = float(year_a == year_b)
    incompatible = 0.0
    if year_a != year_b:
        incompatible = 1.0
    elif len(a.value) >= 7 and len(b.value) >= 7 and a.value[:7] != b.value[:7]:
        incompatible = 1.0
    elif len(a.value) == len(b.value) == 10 and a.value != b.value:
        incompatible = 1.0
    return exact, year_agreement, incompatible


def _abbreviation_compatible(left: tuple[str, ...], right: tuple[str, ...]) -> float:
    """Recognize initialisms aligned with a token or contiguous word sequence."""
    if not left or not right:
        return 0.0
    left_initials = "".join(token[0] for token in left if token)
    right_initials = "".join(token[0] for token in right if token)
    if left_initials and (left_initials in right or right_initials in left):
        return 1.0
    for short_tokens, long_tokens in ((left, right), (right, left)):
        for short in short_tokens:
            if len(short) < 2:
                continue
            for start in range(len(long_tokens)):
                initials = ""
                for token in long_tokens[start:start + len(short)]:
                    initials += token[0]
                    if initials == short:
                        return 1.0
                    if not short.startswith(initials):
                        break
    return 0.0


@dataclass(frozen=True, slots=True)
class PairFeatures:
    """Numeric comparison features plus explicit missing/provenance metadata."""

    exact_normalized_name: float
    core_name_equality: float
    token_similarity: float
    token_containment: float
    character_similarity: float
    edit_distance_similarity: float
    abbreviation_compatibility: float
    rare_token_overlap: float
    common_name: float
    city_similarity: float
    jurisdiction_agreement: float
    jurisdiction_conflict: float
    address_similarity: float
    exact_incorporation_date: float
    incorporation_year_agreement: float
    incompatible_incorporation_dates: float
    name_missing_a: float
    name_missing_b: float
    city_missing_a: float
    city_missing_b: float
    jurisdiction_missing_a: float
    jurisdiction_missing_b: float
    address_missing_a: float
    address_missing_b: float
    date_missing_a: float
    date_missing_b: float
    date_unusable_a: float
    date_unusable_b: float
    provenance_count: int
    has_name_block: float
    has_geography_block: float
    has_address_block: float
    has_fuzzy_name_block: float
    blocking_provenance: tuple[str, ...]

    def numeric(self) -> dict[str, float]:
        """Return numeric fields only, suitable for transparent model scoring."""
        return {key: float(value) for key, value in asdict(self).items()
                if key != "blocking_provenance"}


@dataclass(frozen=True, slots=True)
class _Entity:
    record_id: str
    normalized_name: str | None
    normalized_tokens: tuple[str, ...]
    core_name: str | None
    core_tokens: tuple[str, ...]
    token_set: frozenset[str]
    char_grams: frozenset[str]
    city: str | None
    city_tokens: frozenset[str]
    jurisdiction: str | None
    address: str | None
    address_tokens: frozenset[str]
    incorporated: Any
    parsed_incorporated: ParsedDate
    incorporated_missing: bool


class FeatureExtractor:
    """Precompute record-level values and emit pair features on demand."""

    def __init__(
        self,
        records_a: Iterable[Mapping[str, Any]],
        records_b: Iterable[Mapping[str, Any]],
        *,
        rare_document_frequency: int = 10,
        fit_record_ids_a: set[str] | None = None,
        fit_record_ids_b: set[str] | None = None,
    ) -> None:
        if rare_document_frequency < 1:
            raise ValueError("rare_document_frequency must be positive")
        self.records_a = self._prepare(records_a)
        self.records_b = self._prepare(records_b)
        # Feature values are prepared for all supplied records so candidates
        # can be scored. Corpus-derived rarity/common-name statistics can be
        # restricted to training-fold endpoints for leakage-safe evaluation.
        fit_a = self.records_a.values() if fit_record_ids_a is None else (
            entity for record_id, entity in self.records_a.items() if record_id in fit_record_ids_a
        )
        fit_b = self.records_b.values() if fit_record_ids_b is None else (
            entity for record_id, entity in self.records_b.items() if record_id in fit_record_ids_b
        )
        all_entities = tuple(fit_a) + tuple(fit_b)
        self.document_count = len(all_entities)
        self.token_df: Counter[str] = Counter()
        self.core_name_frequency: Counter[str] = Counter()
        for entity in all_entities:
            self.token_df.update(entity.token_set)
            if entity.core_name:
                self.core_name_frequency[entity.core_name] += 1
        self.token_weight = {
            token: math.log((self.document_count + 1) / (frequency + 1)) + 1.0
            for token, frequency in self.token_df.items()
        }
        self.unseen_token_weight = math.log(self.document_count + 1) + 1.0
        self.rare_document_frequency = rare_document_frequency

    @staticmethod
    def _prepare(records: Iterable[Mapping[str, Any]]) -> dict[str, _Entity]:
        prepared = {}
        for record in records:
            raw_id = record.get("record_id")
            if raw_id is None or not str(raw_id).strip():
                raise ValueError("Every feature record must have a nonmissing record_id")
            # Keep ID keys byte-for-byte consistent with the source CSV text.
            record_id = str(raw_id)
            if record_id in prepared:
                raise ValueError(f"Duplicate record_id in feature context: {record_id}")
            normalized = normalize_company_name(record.get("name"))
            core = core_company_name(record.get("name"))
            tokens = tuple(core.split()) if core else ()
            city = normalize_city(record.get("city"))
            address = normalize_address(record.get("address_line"))
            prepared[record_id] = _Entity(
                record_id=record_id,
                normalized_name=normalized,
                normalized_tokens=tuple(normalized.split()) if normalized else (),
                core_name=core,
                core_tokens=tokens,
                token_set=frozenset(tokens),
                char_grams=_char_ngrams(core),
                city=city,
                city_tokens=frozenset(city.split()) if city else frozenset(),
                jurisdiction=normalize_jurisdiction(record.get("jurisdiction")),
                address=address,
                address_tokens=frozenset(address.split()) if address else frozenset(),
                incorporated=record.get("incorporated"),
                parsed_incorporated=parse_incorporated_date(record.get("incorporated")),
                incorporated_missing=is_missing_value(record.get("incorporated")),
            )
        return prepared

    def _weighted_token_jaccard(self, left: _Entity, right: _Entity) -> float:
        if not left.token_set or not right.token_set:
            return 0.0

        shared = left.token_set & right.token_set
        numerator = sum(self.token_weight.get(token, self.unseen_token_weight) for token in shared)
        denominator = sum(self.token_weight.get(token, self.unseen_token_weight) for token in left.token_set)
        denominator += sum(self.token_weight.get(token, self.unseen_token_weight) for token in right.token_set) - numerator
        return numerator / denominator if denominator else 0.0

    def extract(self, candidate: CandidatePair) -> PairFeatures:
        """Build features for one candidate pair; unknown IDs fail explicitly."""
        try:
            left, right = self.records_a[candidate.a_record_id], self.records_b[candidate.b_record_id]
        except KeyError as exc:
            raise KeyError(f"Candidate refers to an unknown record: {exc.args[0]}") from exc

        shared_tokens = left.token_set & right.token_set
        shorter = min(len(left.token_set), len(right.token_set))
        containment = len(shared_tokens) / shorter if shorter else 0.0
        rare_overlap = min(1.0, sum(
            1.0 for token in shared_tokens
            if self.token_df[token] <= self.rare_document_frequency
        ) / 2.0)
        norm_equal = float(bool(left.normalized_name and left.normalized_name == right.normalized_name))
        core_equal = float(bool(left.core_name and left.core_name == right.core_name))
        city_sim = float(bool(left.city and left.city == right.city))
        if not city_sim and left.city_tokens and right.city_tokens:
            city_sim = _jaccard(left.city_tokens, right.city_tokens)
        jurisdiction_both = bool(left.jurisdiction and right.jurisdiction)
        jurisdiction_equal = float(jurisdiction_both and left.jurisdiction == right.jurisdiction)
        exact_date, year_agreement, date_incompatible = _date_relation(
            left.parsed_incorporated, right.parsed_incorporated
        )

        provenance = tuple(dict.fromkeys(candidate.provenance))
        provenance_set = set(provenance)
        return PairFeatures(
            exact_normalized_name=norm_equal,
            core_name_equality=core_equal,
            token_similarity=self._weighted_token_jaccard(left, right),
            token_containment=containment,
            character_similarity=_jaccard(left.char_grams, right.char_grams),
            edit_distance_similarity=_levenshtein_similarity(left.core_name, right.core_name),
            abbreviation_compatibility=_abbreviation_compatible(left.normalized_tokens, right.normalized_tokens),
            rare_token_overlap=rare_overlap,
            common_name=float(bool(left.core_name and self.core_name_frequency[left.core_name] >= 4)
                              or bool(right.core_name and self.core_name_frequency[right.core_name] >= 4)),
            city_similarity=city_sim,
            jurisdiction_agreement=jurisdiction_equal,
            jurisdiction_conflict=float(jurisdiction_both and left.jurisdiction != right.jurisdiction),
            address_similarity=_jaccard(left.address_tokens, right.address_tokens),
            exact_incorporation_date=exact_date,
            incorporation_year_agreement=year_agreement,
            incompatible_incorporation_dates=date_incompatible,
            name_missing_a=float(left.normalized_name is None),
            name_missing_b=float(right.normalized_name is None),
            city_missing_a=float(left.city is None),
            city_missing_b=float(right.city is None),
            jurisdiction_missing_a=float(left.jurisdiction is None),
            jurisdiction_missing_b=float(right.jurisdiction is None),
            address_missing_a=float(left.address is None),
            address_missing_b=float(right.address is None),
            date_missing_a=float(left.incorporated_missing),
            date_missing_b=float(right.incorporated_missing),
            date_unusable_a=float(left.parsed_incorporated.value is None
                                  and not left.incorporated_missing),
            date_unusable_b=float(right.parsed_incorporated.value is None
                                  and not right.incorporated_missing),
            provenance_count=len(provenance),
            has_name_block=float(bool(provenance_set & _NAME_BLOCKS)),
            has_geography_block=float(bool(provenance_set & _GEOGRAPHY_BLOCKS)),
            has_address_block=float(bool(provenance_set & _ADDRESS_BLOCKS)),
            has_fuzzy_name_block=float(bool(provenance_set & _FUZZY_NAME_BLOCKS)),
            blocking_provenance=provenance,
        )
