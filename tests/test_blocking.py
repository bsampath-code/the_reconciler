"""Unit tests for deterministic, multi-strategy candidate generation."""

import unittest

from reconciler.blocking import (
    CandidateGenerator,
    recall_against_pairs,
    split_sample_key,
)


def record(record_id, name=None, city=None, jurisdiction=None, address=None):
    return {
        "record_id": record_id,
        "name": name,
        "city": city,
        "jurisdiction": jurisdiction,
        "address_line": address,
    }


class CandidateGenerationTests(unittest.TestCase):
    def test_deduplicates_pairs_and_preserves_all_provenance(self):
        a = [record("A1", "Bright Orion Holdings Limited")]
        b = [record("B1", "Bright Orion Holdings Ltd.")]
        candidates = list(CandidateGenerator().generate(a, b))
        self.assertEqual(len(candidates), 1)
        self.assertEqual((candidates[0].a_record_id, candidates[0].b_record_id), ("A1", "B1"))
        self.assertIn("exact_name", candidates[0].provenance)
        self.assertIn("core_name", candidates[0].provenance)
        self.assertIn("token", candidates[0].provenance)

    def test_missing_fields_do_not_block_name_candidates(self):
        a = [record("A1", "Cedar Harbor Manufacturing")]
        b = [record("B1", "Cedar Harbour Manufacturing", city=None, jurisdiction=None, address=None)]
        candidates = list(CandidateGenerator().generate(a, b))
        self.assertEqual([(p.a_record_id, p.b_record_id) for p in candidates], [("A1", "B1")])
        self.assertIn("phonetic", candidates[0].provenance)

    def test_address_can_generate_candidates_when_names_are_missing(self):
        a = [record("A1", name=None, city="Osaka", address="Building 14, Riverside Avenue")]
        b = [record("B1", name="N/A", city="Tokyo", address="14 Riverside Ave")]
        candidates = list(CandidateGenerator().generate(a, b))
        self.assertEqual(len(candidates), 1)
        self.assertIn("address_token", candidates[0].provenance)

    def test_exact_address_is_a_selective_independent_block(self):
        a = [record("A1", name=None, jurisdiction="GB", address="266 Works, Manchester")]
        b = [record("B1", name=None, jurisdiction=None, address="266 Works, Manchester")]
        candidates = list(CandidateGenerator().generate(a, b))
        self.assertEqual(len(candidates), 1)
        self.assertIn("address_exact", candidates[0].provenance)

    def test_city_and_jurisdiction_can_recover_different_names(self):
        a = [record("A1", "Amber Ceramics", city="Osaka", jurisdiction="JP")]
        b = [record("B1", "Blue Logistics", city="Osaka", jurisdiction="JP")]
        candidates = list(CandidateGenerator().generate(a, b))
        self.assertEqual(len(candidates), 1)
        self.assertIn("city_jurisdiction", candidates[0].provenance)

    def test_geography_assists_without_being_a_required_condition(self):
        a = [record("A1", "Amber Ceramics", city="Sao Paulo", jurisdiction="BR")]
        b = [record("B1", "Amber Ceramics", city=None, jurisdiction=None)]
        self.assertEqual(len(list(CandidateGenerator().generate(a, b))), 1)

    def test_broad_blocks_are_bounded_and_reported(self):
        a = [record(f"A{i}", "Common Trading Group") for i in range(4)]
        b = [record(f"B{i}", "Common Trading Group") for i in range(4)]
        generator = CandidateGenerator(max_pairs_per_block=2)
        candidates = list(generator.generate(a, b))
        self.assertEqual(candidates, [])
        self.assertGreater(generator.last_stats["exact_name"]["skipped_blocks"], 0)
        self.assertEqual(generator.last_stats["exact_name"]["potential_pairs"], 16)

    def test_candidate_output_is_deterministic_under_input_reordering(self):
        a = [record("A2", "Cedar Maritime"), record("A1", "Amber Industrial")]
        b = [record("B2", "Cedar Marine"), record("B1", "Amber Industries")]
        first = list(CandidateGenerator().generate(a, b))
        second = list(CandidateGenerator().generate(list(reversed(a)), list(reversed(b))))
        self.assertEqual(first, second)

    def test_sqlite_candidate_storage_preserves_pairs_and_provenance(self):
        a = [record("A2", "Cedar Maritime"), record("A1", "Amber Industrial")]
        b = [record("B2", "Cedar Marine"), record("B1", "Amber Industries")]
        memory = list(CandidateGenerator().generate(a, b))
        sqlite = list(CandidateGenerator(candidate_storage="sqlite").generate(a, b))
        self.assertEqual(memory, sqlite)

    def test_strategy_cap_overrides_are_validated(self):
        with self.assertRaisesRegex(ValueError, "Unknown strategy cap"):
            CandidateGenerator(strategy_cap_factors={"made_up": 2})
        with self.assertRaisesRegex(ValueError, "must be positive"):
            CandidateGenerator(strategy_cap_factors={"city_jurisdiction": 0})

    def test_duplicate_ids_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Duplicate record_id"):
            list(CandidateGenerator().generate(
                [record("A1", "One"), record("A1", "Two")],
                [record("B1", "One")],
            ))

    def test_candidate_recall_metric(self):
        candidates = list(CandidateGenerator().generate(
            [record("A1", "Amber Industrial"), record("A2", "Blue Harbor")],
            [record("B1", "Amber Industries"), record("B2", "Other Company")],
        ))
        result = recall_against_pairs(candidates, [("A1", "B1"), ("A2", "B2")])
        self.assertEqual(result["gold_pairs"], 2)
        self.assertEqual(result["covered_pairs"], 1)
        self.assertEqual(result["missed_pairs"], 1)
        self.assertEqual(result["recall"], 0.5)


class LeakageSafeSplitTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            {"a_record_id": "A1", "b_record_id": "B1"},
            {"a_record_id": "A1", "b_record_id": "B2"},
            {"a_record_id": "A2", "b_record_id": ""},
            {"a_record_id": "A3", "b_record_id": "B3"},
            {"a_record_id": "", "b_record_id": "B4"},
        ]

    def test_shared_endpoints_and_unmatched_rows_stay_together(self):
        split = split_sample_key(self.rows, validation_fraction=0.5, seed="test")
        dev_a = {a for a, _ in split.development_pairs} | set(split.development_unmatched_a)
        val_a = {a for a, _ in split.validation_pairs} | set(split.validation_unmatched_a)
        dev_b = {b for _, b in split.development_pairs} | set(split.development_unmatched_b)
        val_b = {b for _, b in split.validation_pairs} | set(split.validation_unmatched_b)
        self.assertFalse(dev_a & val_a)
        self.assertFalse(dev_b & val_b)
        self.assertEqual(
            {("A1", "B1"), ("A1", "B2")},
            set(split.development_pairs) & {("A1", "B1"), ("A1", "B2")} |
            set(split.validation_pairs) & {("A1", "B1"), ("A1", "B2")},
        )
        self.assertIn("A2", set(split.development_unmatched_a) | set(split.validation_unmatched_a))
        self.assertIn("B4", set(split.development_unmatched_b) | set(split.validation_unmatched_b))

    def test_split_is_deterministic_and_rejects_invalid_fraction(self):
        self.assertEqual(split_sample_key(self.rows, seed="same"), split_sample_key(self.rows, seed="same"))
        with self.assertRaises(ValueError):
            split_sample_key(self.rows, validation_fraction=1)


if __name__ == "__main__":
    unittest.main()
