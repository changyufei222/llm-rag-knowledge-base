from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


from ragkb.ingest.loaders import load_records_from_jsonl


class JsonlLoaderTests(unittest.TestCase):
    def test_jsonl_loader_preserves_content_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            jsonl_path = Path(temp_dir) / "cards.jsonl"
            rows = [
                {
                    "source": "protein_cards.jsonl",
                    "chunk_id": "protein:PROT-1",
                    "content": "Protein card body",
                    "metadata": {"card_type": "protein_card", "protein_id": "PROT-1"},
                }
            ]
            jsonl_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")

            records = list(load_records_from_jsonl(jsonl_path))

        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertEqual(record["source"], "protein_cards.jsonl")
        self.assertEqual(record["chunk_id"], "protein:PROT-1")
        self.assertEqual(record["content"], "Protein card body")
        self.assertEqual(record["metadata"]["card_type"], "protein_card")

    def test_jsonl_loader_sanitizes_nan_metadata_values(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            jsonl_path = Path(temp_dir) / "cards.jsonl"
            rows = [
                {
                    "source": "raw_records.jsonl",
                    "chunk_id": "raw:1",
                    "content": "Row body",
                    "metadata": {"primary_key_value": float("nan"), "score": 1.5},
                }
            ]
            jsonl_path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")

            records = list(load_records_from_jsonl(jsonl_path))

        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertIsNone(record["metadata"]["primary_key_value"])
        self.assertEqual(record["metadata"]["score"], 1.5)


if __name__ == "__main__":
    unittest.main()
