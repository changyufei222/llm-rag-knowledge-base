from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sys
from importlib import import_module


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class OfflineEvalOutputTests(unittest.TestCase):
    def test_write_outputs_creates_png_and_uses_repo_relative_paths(self) -> None:
        reporting = import_module("ragkb.eval.reporting")
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "reports" / "latest"
            output_dir.mkdir(parents=True, exist_ok=True)

            dataset_path = REPO_ROOT / "data" / "eval_template.jsonl"
            results = [
                {
                    "id": 1,
                    "question": "What is a knottin?",
                    "record_type": "csv",
                    "tags": "structured",
                    "answer_found": True,
                    "context_count": 2,
                    "top_score": 0.91,
                    "latency_ms": 12.4,
                    "gt_char_f1": 0.5,
                    "answer_keyword_hit_rate": 1.0,
                    "source_hit_rate": 1.0,
                    "error": "",
                    "answer_preview": "Answer (extractive): knottin",
                    "answer": "Answer (extractive): knottin",
                    "sources": ["sample.csv | Set_1"],
                }
            ]
            summary = {
                "samples": 1,
                "answer_rate": 1.0,
                "error_rate": 0.0,
                "dataset_path": str(dataset_path),
                "output_dir": str(output_dir),
                "routes": {"csv": 1},
                "avg_context_count": 2.0,
                "avg_top_score": 0.91,
            }

            reporting.write_offline_eval_outputs(
                results=results,
                summary=summary,
                dataset_path=dataset_path,
                output_dir=output_dir,
            )

            summary_md = (output_dir / "offline_eval_summary.md").read_text(encoding="utf-8")
            self.assertIn("Dataset: `data/eval_template.jsonl`", summary_md)
            self.assertNotIn(str(dataset_path), summary_md)
            self.assertTrue((output_dir / "offline_eval_summary.png").exists())


if __name__ == "__main__":
    unittest.main()
