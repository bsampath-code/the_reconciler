"""Dataset-free tests for the production CSV pipeline."""

import csv
import io
from pathlib import Path
import tempfile
import unittest

from reconciler.pipeline import REQUIRED_COLUMNS, read_registry, run_pipeline


def write_registry(path: Path, rows: list[dict[str, str]]) -> bytes:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=REQUIRED_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path.read_bytes()


def record(record_id: str, *, name: str = "Synthetic Harbor Logistics Ltd") -> dict[str, str]:
    return {
        "record_id": record_id,
        "name": name,
        "jurisdiction": "US",
        "city": "Boston",
        "address_line": "12 Example Harbor Road",
        "incorporated": "2020-05-14",
        "registry_ref": "",
    }


class ProductionPipelineTests(unittest.TestCase):
    def test_headerless_two_column_output_preserves_ids_and_allows_multiple_links(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a_path, b_path, out_path = root / "a.csv", root / "b.csv", root / "matches.csv"
            a_bytes = write_registry(a_path, [record(" A-001 ")])
            b_bytes = write_registry(b_path, [record("B-002"), record("B-003")])

            result = run_pipeline(a_path, b_path, out_path)

            output_bytes = out_path.read_bytes()
            parsed = list(csv.reader(io.StringIO(output_bytes.decode("utf-8"), newline="")))
            self.assertEqual(parsed, [[" A-001 ", "B-002"], [" A-001 ", "B-003"]])
            self.assertEqual(result["output_records"], 2)
            self.assertEqual(result["scored_pairs"], result["candidate_pairs"])
            self.assertEqual(a_path.read_bytes(), a_bytes)
            self.assertEqual(b_path.read_bytes(), b_bytes)

    def test_deterministic_output_under_input_row_reordering(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a1, b1, out1 = root / "a1.csv", root / "b1.csv", root / "out1.csv"
            a2, b2, out2 = root / "a2.csv", root / "b2.csv", root / "out2.csv"
            a_rows = [record("A-02", name="Synthetic Cedar Marine Ltd"), record("A-01")]
            b_rows = [record("B-02", name="Synthetic Cedar Marine Limited"), record("B-01")]
            write_registry(a1, a_rows)
            write_registry(b1, b_rows)
            write_registry(a2, list(reversed(a_rows)))
            write_registry(b2, list(reversed(b_rows)))

            run_pipeline(a1, b1, out1)
            run_pipeline(a2, b2, out2)

            self.assertEqual(out1.read_bytes(), out2.read_bytes())

    def test_required_columns_are_checked_and_no_output_is_created_on_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bad = root / "bad.csv"
            other = root / "other.csv"
            output = root / "matches.csv"
            bad.write_text("record_id,name\nA1,Example\n", encoding="utf-8")
            write_registry(other, [record("B1")])

            with self.assertRaisesRegex(ValueError, "missing required columns"):
                run_pipeline(bad, other, output)
            self.assertFalse(output.exists())

    def test_duplicate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.csv"
            write_registry(path, [record("A1"), record("A1")])
            with self.assertRaisesRegex(ValueError, "duplicate record_id"):
                read_registry(path)

    def test_output_cannot_overwrite_an_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            a_path, b_path = root / "a.csv", root / "b.csv"
            original = write_registry(a_path, [record("A1")])
            write_registry(b_path, [record("B1")])
            with self.assertRaisesRegex(ValueError, "must not overwrite"):
                run_pipeline(a_path, b_path, a_path)
            self.assertEqual(a_path.read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
