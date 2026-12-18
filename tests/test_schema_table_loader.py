from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from ragkb.ingest.loaders import load_records_from_csv


class SchemaTableLoaderTests(unittest.TestCase):
    def test_unknown_schema_table_rows_keep_all_fields_and_table_name(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            csv_path = Path(temp_dir) / "proteins.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=["protein_id", "canonical_name", "organism", "description"],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        "protein_id": "PROT-00001",
                        "canonical_name": "ITI-D2",
                        "organism": "Homo sapiens",
                        "description": "Engineered kunitz domain",
                    }
                )

            records = list(load_records_from_csv(csv_path))

        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["source"], "proteins.csv")
        self.assertEqual(record["metadata"]["table_name"], "proteins")
        self.assertIn("protein_id: PROT-00001", record["content"])
        self.assertIn("canonical_name: ITI-D2", record["content"])


if __name__ == "__main__":
    unittest.main()
