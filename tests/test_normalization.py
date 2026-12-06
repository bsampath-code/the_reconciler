"""Unit tests for the Problem A field normalization engine."""

from datetime import date
import math
import unittest

from reconciler.normalization import (
    core_company_name,
    is_missing_value,
    normalize_address,
    normalize_city,
    normalize_company_name,
    normalize_jurisdiction,
    normalize_record,
    normalize_records,
    parse_incorporated_date,
)


class MissingValueTests(unittest.TestCase):
    def test_known_null_representations_are_missing(self):
        for value in (None, "", " \t ", float("nan"), "NAN", "N/A", "NULL", "<NA>"):
            with self.subTest(value=value):
                self.assertTrue(is_missing_value(value))

    def test_real_text_is_not_missing(self):
        for value in ("SyntheticFixture", "NA Holdings", 0, False):
            with self.subTest(value=value):
                self.assertFalse(is_missing_value(value))

    def test_unexpected_objects_do_not_raise_or_become_company_text(self):
        class Unprintable:
            def __str__(self):
                raise RuntimeError("cannot stringify")

        self.assertIsNone(normalize_company_name(["Acme"]))
        self.assertIsNone(normalize_address({"street": "Main"}))
        self.assertIsNone(normalize_jurisdiction(Unprintable()))
        self.assertEqual(parse_incorporated_date(Unprintable()).precision, "invalid")


class CompanyNameTests(unittest.TestCase):
    def test_observed_abbreviation_variants_normalize_together(self):
        pairs = (
            ("SampleAlpha International Glass SA", "SampleAlpha Intl. Glass SA"),
            ("SampleBeta INTERNATIONAL CABLES KK", "SampleBeta INTL. CABLES KK"),
            ("SampleGamma Bros. Timber Pte. Ltd.", "SampleGamma Brothers Timber Pte Ltd"),
            ("SampleDelta & Sons Rubber PLC", "SampleDelta and Sons Rubber PLC"),
            ("SampleEpsilon United Cement Co Ltd", "SampleEpsilon United Cement Company Limited"),
        )
        for left, right in pairs:
            with self.subTest(left=left, right=right):
                self.assertEqual(normalize_company_name(left), normalize_company_name(right))

    def test_legal_forms_are_retained_canonically_and_removed_in_core(self):
        examples = (
            ("SyntheticFixture Industries Ltd.", "syntheticfixture industries limited", "syntheticfixture industries"),
            ("SyntheticFixture Industries Limited", "syntheticfixture industries limited", "syntheticfixture industries"),
            ("SyntheticFixture Industries Incorporated", "syntheticfixture industries incorporated", "syntheticfixture industries"),
            ("SyntheticFixture Industries Inc", "syntheticfixture industries incorporated", "syntheticfixture industries"),
            ("SyntheticFixture Industries Corp.", "syntheticfixture industries corporation", "syntheticfixture industries"),
            ("SyntheticFixture Industries Corporation", "syntheticfixture industries corporation", "syntheticfixture industries"),
            ("SyntheticFixture Holdings Pvt Ltd", "syntheticfixture holdings private limited", "syntheticfixture holdings"),
            ("SyntheticFixture Holdings Pte. Ltd.", "syntheticfixture holdings private limited", "syntheticfixture holdings"),
            ("SyntheticFixture Holdings Aktiengesellschaft", "syntheticfixture holdings ag", "syntheticfixture holdings"),
            ("SyntheticFixture Holdings Ltda", "syntheticfixture holdings limited", "syntheticfixture holdings"),
        )
        for raw, normalized, core in examples:
            with self.subTest(raw=raw):
                self.assertEqual(normalize_company_name(raw), normalized)
                self.assertEqual(core_company_name(raw), core)

    def test_unicode_case_punctuation_and_whitespace(self):
        self.assertEqual(
            normalize_company_name("  ＡCME， São   Paulo & Sons  GmbH "),
            "acme sao paulo and sons gmbh",
        )
        self.assertEqual(normalize_company_name("Straße S.A."), "strasse sa")

    def test_preserves_meaningful_words_and_does_not_fuzzy_correct_typos(self):
        self.assertEqual(core_company_name("SyntheticFixture Holdings Limited"), "syntheticfixture holdings")
        self.assertNotEqual(
            core_company_name("SampleZeta Sons Infrastructure Limited"),
            core_company_name("SampleZeta Sons Infrastruucture Pvt Limited"),
        )
        self.assertEqual(normalize_company_name("Limited Products Group"), "limited products group")

    def test_missing_name_stays_missing(self):
        for value in (None, "", "NAN", float("nan")):
            with self.subTest(value=value):
                self.assertIsNone(normalize_company_name(value))
                self.assertIsNone(core_company_name(value))


class OtherFieldTests(unittest.TestCase):
    def test_city_normalization_and_common_abbreviations(self):
        self.assertEqual(normalize_city("  SÃO   PAULO "), "sao paulo")
        self.assertEqual(normalize_city("St. Louis"), "saint louis")
        self.assertEqual(normalize_city("Mt. Pleasant"), "mount pleasant")
        self.assertEqual(normalize_city("SAO"), "sao paulo")
        self.assertEqual(normalize_city("PAR"), "paris")
        self.assertEqual(normalize_city("FUK"), "fukuoka")
        self.assertEqual(normalize_city(None), None)

    def test_jurisdiction_aliases_and_unknown_codes(self):
        self.assertEqual(normalize_jurisdiction(" uk "), "GB")
        self.assertEqual(normalize_jurisdiction("U.S.A."), "US")
        self.assertEqual(normalize_jurisdiction("in"), "IN")
        self.assertEqual(normalize_jurisdiction("XZ"), "XZ")
        self.assertIsNone(normalize_jurisdiction("NAN"))

    def test_address_normalization_is_conservative(self):
        self.assertEqual(
            normalize_address("  12B, Rue de l'Église Apt. #4 "),
            "12b rue de l eglise apt 4",
        )
        self.assertEqual(normalize_address("Unit 5 / 10-12 Main St."), "unit 5 10 12 main st")
        self.assertIsNone(normalize_address("  "))


class IncorporatedDateTests(unittest.TestCase):
    def assertParsed(self, raw, precision, value):
        parsed = parse_incorporated_date(raw)
        self.assertEqual(parsed.precision, precision)
        self.assertEqual(parsed.value, value)
        if isinstance(raw, float) and math.isnan(raw):
            self.assertIs(parsed.original, raw)
        else:
            self.assertEqual(parsed.original, raw)

    def test_full_dates_and_profile_examples(self):
        self.assertParsed("1980-04-04", "day", "1980-04-04")
        self.assertParsed("19/09/1954", "day", "1954-09-19")
        self.assertParsed("02/24/1972", "day", "1972-02-24")
        self.assertParsed("21 Jun 1956", "day", "1956-06-21")
        self.assertParsed("4 November 1959", "day", "1959-11-04")
        self.assertParsed(date(2001, 2, 3), "day", "2001-02-03")

    def test_month_and_year_precision(self):
        self.assertParsed("2020-07", "month", "2020-07")
        self.assertParsed("2020/7", "month", "2020-07")
        self.assertParsed("Feb 2020", "month", "2020-02")
        self.assertParsed("1957", "year", "1957")

    def test_ambiguous_slash_or_dash_dates_are_not_guessed(self):
        self.assertParsed("02/03/1955", "ambiguous", None)
        self.assertParsed("02-03-1955", "ambiguous", None)

    def test_invalid_and_missing_dates_are_distinguished(self):
        self.assertParsed("31/02/2000", "invalid", None)
        self.assertParsed("2020-13-01", "invalid", None)
        self.assertParsed("not a date", "invalid", None)
        self.assertParsed("N/A", "missing", None)
        self.assertParsed(float("nan"), "missing", None)
        self.assertEqual(parse_incorporated_date(["2020"]).precision, "invalid")

    def test_leap_year_validation(self):
        self.assertParsed("29/02/2000", "day", "2000-02-29")
        self.assertParsed("29/02/1900", "invalid", None)


class RecordAPItests(unittest.TestCase):
    def test_original_fields_are_preserved_and_input_is_not_mutated(self):
        raw = {
            "record_id": "A_TEST_001",
            "name": "SampleAlpha Intl. Glass SA",
            "city": None,
            "jurisdiction": "uk",
            "address_line": "12 Main St.",
            "incorporated": "1957",
        }
        before = dict(raw)
        result = normalize_record(raw)
        self.assertEqual(raw, before)
        self.assertEqual(result["original_values"], before)
        self.assertEqual(result["name"], raw["name"])
        self.assertEqual(result["normalized_name"], "samplealpha international glass sa")
        self.assertEqual(result["core_name"], "samplealpha international glass")
        self.assertIsNone(result["normalized_city"])
        self.assertEqual(result["normalized_jurisdiction"], "GB")
        self.assertEqual(result["incorporated_date"].value, "1957")

    def test_batch_api_is_lazy_and_streamable(self):
        rows = ({"name": name} for name in ("A Ltd", "B Inc"))
        normalized = normalize_records(rows)
        self.assertEqual(next(normalized)["core_name"], "a")
        self.assertEqual(next(normalized)["core_name"], "b")
        with self.assertRaises(StopIteration):
            next(normalized)


if __name__ == "__main__":
    unittest.main()
