"""Unit tests for feature extraction and evidence-weighted matching."""

import unittest

from reconciler.blocking import CandidatePair
from reconciler.features import FeatureExtractor
from reconciler.matching import WeightedScorer


def record(record_id, name=None, *, city=None, jurisdiction=None, address=None, incorporated=None,
           registry_ref=None):
    return {
        "record_id": record_id,
        "name": name,
        "city": city,
        "jurisdiction": jurisdiction,
        "address_line": address,
        "incorporated": incorporated,
        "registry_ref": registry_ref,
    }


def pair(a="A1", b="B1", *provenance):
    return CandidatePair(a, b, tuple(provenance) or ("exact_name",))


class PairFeatureTests(unittest.TestCase):
    def test_synthetic_spelling_variant_features_are_available(self):
        a = [record("A_TEST_003", "SampleZeta and Sons Infrastructure Private Limited",
                    city="London", jurisdiction="GB")]
        b = [record("B_TEST_583", "SampleZeta & Sons Infrastruucture Pvt Limited",
                    city="London", jurisdiction="UK")]
        features = FeatureExtractor(a, b).extract(pair("A_TEST_003", "B_TEST_583", "prefix"))
        self.assertFalse(features.exact_normalized_name)
        self.assertGreater(features.token_similarity, 0.4)
        self.assertGreater(features.character_similarity, 0.4)
        self.assertGreater(features.edit_distance_similarity, 0.7)
        self.assertEqual(features.jurisdiction_agreement, 1.0)

    def test_name_location_date_and_provenance_features(self):
        a = [record("A1", "SyntheticFixture Marine Ltd", city="São Paulo", jurisdiction="BR",
                    address="12 Harbor Street", incorporated="2020-06-15")]
        b = [record("B1", "SyntheticFixture Marine Limited", city="Sao Paulo", jurisdiction="BRA",
                    address="12 Harbor St.", incorporated="2020-06-15")]
        features = FeatureExtractor(a, b).extract(
            pair("A1", "B1", "core_name", "address_exact", "city_jurisdiction")
        )
        self.assertEqual(features.core_name_equality, 1.0)
        self.assertGreater(features.token_similarity, 0.99)
        self.assertEqual(features.exact_incorporation_date, 1.0)
        self.assertEqual(features.incorporation_year_agreement, 1.0)
        self.assertEqual(features.city_similarity, 1.0)
        self.assertEqual(features.jurisdiction_agreement, 1.0)
        self.assertGreaterEqual(features.address_similarity, 0.5)
        self.assertIn("address_exact", features.blocking_provenance)
        self.assertEqual(features.provenance_count, 3)

    def test_abbreviation_and_rare_token_overlap(self):
        a = [record("A1", "Alpha Industrial Logistics Limited")]
        b = [record("B1", "AIL Logistics Ltd")]
        background = [record(f"A{i}", f"Common Trading Company {i}") for i in range(2, 32)]
        extractor = FeatureExtractor(a + background, b)
        features = extractor.extract(pair())
        self.assertEqual(features.abbreviation_compatibility, 1.0)
        self.assertGreater(features.rare_token_overlap, 0.0)

    def test_exact_and_year_only_date_precision_and_conflict(self):
        a = [record("A1", "One Company", incorporated="2020-04-03")]
        b = [record("B1", "One Company", incorporated="2020")]
        features = FeatureExtractor(a, b).extract(pair())
        self.assertEqual(features.incorporation_year_agreement, 1.0)
        self.assertEqual(features.exact_incorporation_date, 0.0)
        self.assertEqual(features.incompatible_incorporation_dates, 0.0)

        b = [record("B1", "One Company", incorporated="2018-04-03")]
        features = FeatureExtractor(a, b).extract(pair())
        self.assertEqual(features.incompatible_incorporation_dates, 1.0)

    def test_bit_parallel_edit_distance_matches_known_distance(self):
        a = [record("A1", "Kitten Company")]
        b = [record("B1", "Sitting Company")]
        features = FeatureExtractor(a, b).extract(pair())
        self.assertAlmostEqual(features.edit_distance_similarity, 4 / 7)

    def test_missing_fields_are_explicit_and_registry_ref_is_not_a_feature(self):
        a = [record("A1", "Same Name Ltd", registry_ref="R123")]
        b = [record("B1", "Same Name Limited", registry_ref="R123")]
        features = FeatureExtractor(a, b).extract(pair())
        self.assertEqual(features.city_missing_a, 1.0)
        self.assertEqual(features.jurisdiction_missing_b, 1.0)
        self.assertEqual(features.address_missing_a, 1.0)
        self.assertEqual(features.date_missing_b, 1.0)
        self.assertNotIn("registry_ref", features.numeric())

    def test_common_name_flag_uses_corpus_frequency(self):
        a = [record("A1", "Common Trading Group Ltd")]
        b = [record("B1", "Common Trading Group Limited")]
        background = [record(f"A{i}", "Common Trading Group Ltd") for i in range(2, 6)]
        features = FeatureExtractor(a + background, b).extract(pair())
        self.assertEqual(features.common_name, 1.0)


class WeightedScorerTests(unittest.TestCase):
    def test_name_alone_never_accepts_a_match(self):
        a = [record("A1", "Unique Meridian Holdings Ltd")]
        b = [record("B1", "Unique Meridian Holdings Limited")]
        features = FeatureExtractor(a, b).extract(pair())
        result = WeightedScorer(threshold=-100).decide(pair(), features)
        self.assertFalse(result.independent_evidence)
        self.assertFalse(result.is_match)

    def test_corroborated_abbreviated_name_can_match(self):
        a = [record("A1", "Alpha Industrial Logistics Limited", city="Boston", jurisdiction="US")]
        b = [record("B1", "AIL Logistics Ltd", city="Boston", jurisdiction="USA")]
        candidate = pair("A1", "B1", "abbreviation_signature", "city_jurisdiction")
        features = FeatureExtractor(a, b).extract(candidate)
        result = WeightedScorer(threshold=0.5).decide(candidate, features)
        self.assertEqual(features.abbreviation_compatibility, 1.0)
        self.assertTrue(result.independent_evidence)
        self.assertTrue(result.is_match)

    def test_conflicting_jurisdiction_and_dates_reduce_score_and_reject(self):
        a = [record("A1", "Same Distinctive Company Ltd", city="Boston", jurisdiction="US",
                    incorporated="2020-01-01")]
        good_b = [record("B1", "Same Distinctive Company Limited", city="Boston", jurisdiction="US",
                         incorporated="2020-01-01")]
        bad_b = [record("B1", "Same Distinctive Company Limited", city="Paris", jurisdiction="FR",
                        incorporated="2015-02-01")]
        good_ext = FeatureExtractor(a, good_b)
        bad_ext = FeatureExtractor(a, bad_b)
        candidate = pair("A1", "B1", "exact_name", "city_jurisdiction")
        good = WeightedScorer(threshold=2.0).decide(candidate, good_ext.extract(candidate))
        bad = WeightedScorer(threshold=2.0).decide(candidate, bad_ext.extract(candidate))
        self.assertGreater(good.score, bad.score)
        self.assertTrue(good.is_match)
        self.assertFalse(bad.is_match)

    def test_missing_values_are_neutral_while_conflicts_are_negative(self):
        missing_a = [record("A1", "Amber Holdings Ltd")]
        missing_b = [record("B1", "Amber Holdings Limited")]
        conflict_a = [record("A1", "Amber Holdings Ltd", jurisdiction="US")]
        conflict_b = [record("B1", "Amber Holdings Limited", jurisdiction="FR")]
        missing = FeatureExtractor(missing_a, missing_b).extract(pair())
        conflict = FeatureExtractor(conflict_a, conflict_b).extract(pair())
        scorer = WeightedScorer()
        self.assertEqual(missing.jurisdiction_conflict, 0.0)
        self.assertLess(scorer.score(conflict), scorer.score(missing))


if __name__ == "__main__":
    unittest.main()
