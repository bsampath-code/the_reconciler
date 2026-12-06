"""Transparent, evidence-combining company matching models.

This module scores only pairs emitted by :mod:`reconciler.blocking`. Scores are
ranking margins, not calibrated probabilities. Match decisions require at least
one non-name corroborating field so a name alone can never establish identity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

from .blocking import CandidatePair
from .features import FeatureExtractor, PairFeatures


BALANCED_WEIGHTS: Mapping[str, float] = MappingProxyType({
    "bias": -3.2,
    "exact_normalized_name": 2.1,
    "core_name_equality": 1.5,
    "token_similarity": 2.2,
    "token_containment": 0.5,
    "character_similarity": 1.0,
    "edit_distance_similarity": 1.4,
    "abbreviation_compatibility": 0.8,
    "rare_token_overlap": 1.2,
    "common_name": -0.8,
    "city_similarity": 1.3,
    "jurisdiction_agreement": 0.9,
    "jurisdiction_conflict": -2.7,
    "address_similarity": 2.1,
    "exact_incorporation_date": 1.2,
    "incorporation_year_agreement": 0.5,
    "incompatible_incorporation_dates": -1.8,
    "provenance_count": 0.08,
    "has_name_block": 0.04,
    "has_geography_block": 0.04,
    "has_address_block": 0.04,
    "has_fuzzy_name_block": 0.02,
})

NAME_FORWARD_WEIGHTS: Mapping[str, float] = MappingProxyType({
    **BALANCED_WEIGHTS,
    "exact_normalized_name": 2.9,
    "core_name_equality": 2.0,
    "token_similarity": 2.8,
    "character_similarity": 1.4,
    "edit_distance_similarity": 1.9,
    "rare_token_overlap": 1.5,
    "city_similarity": 0.9,
    "jurisdiction_agreement": 0.6,
    "address_similarity": 1.4,
})

CONTEXT_FORWARD_WEIGHTS: Mapping[str, float] = MappingProxyType({
    **BALANCED_WEIGHTS,
    "exact_normalized_name": 1.6,
    "core_name_equality": 1.2,
    "token_similarity": 1.5,
    "character_similarity": 0.7,
    "edit_distance_similarity": 1.0,
    "abbreviation_compatibility": 1.1,
    "city_similarity": 1.8,
    "jurisdiction_agreement": 1.3,
    "address_similarity": 2.5,
    "exact_incorporation_date": 1.7,
    "incorporation_year_agreement": 0.7,
})

WEIGHTED_APPROACHES: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "balanced": BALANCED_WEIGHTS,
    "name_forward": NAME_FORWARD_WEIGHTS,
    "context_forward": CONTEXT_FORWARD_WEIGHTS,
})


@dataclass(frozen=True, slots=True)
class ScoredPair:
    """A candidate, its interpretable features, score, and threshold decision."""

    candidate: CandidatePair
    features: PairFeatures
    score: float
    independent_evidence: bool
    is_match: bool


class WeightedScorer:
    """Additive evidence model with a hard non-name evidence requirement."""

    def __init__(
        self,
        threshold: float = 1.0,
        weights: Mapping[str, float] = BALANCED_WEIGHTS,
        *,
        require_independent_evidence: bool = True,
    ) -> None:
        self.threshold = float(threshold)
        self.weights = dict(weights)
        self.require_independent_evidence = require_independent_evidence

    @staticmethod
    def has_independent_evidence(features: PairFeatures) -> bool:
        """Names and blocking provenance do not count as independent evidence."""
        return bool(
            features.city_similarity >= 0.5
            or features.jurisdiction_agreement
            or features.address_similarity >= 0.25
            or features.exact_incorporation_date
            or features.incorporation_year_agreement
        )

    def score(self, features: PairFeatures) -> float:
        return self.weights.get("bias", 0.0) + sum(
            weight * float(getattr(features, feature, 0.0))
            for feature, weight in self.weights.items()
            if feature != "bias"
        )

    def decide(self, candidate: CandidatePair, features: PairFeatures) -> ScoredPair:
        score = self.score(features)
        independent = self.has_independent_evidence(features)
        accepted = score >= self.threshold and (
            independent or not self.require_independent_evidence
        )
        return ScoredPair(candidate, features, score, independent, accepted)

    def score_candidate(self, candidate: CandidatePair, extractor: FeatureExtractor) -> ScoredPair:
        """Extract and score one candidate without changing its provenance."""
        return self.decide(candidate, extractor.extract(candidate))
