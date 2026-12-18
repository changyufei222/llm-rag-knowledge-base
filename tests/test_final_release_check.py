from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sys


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from build_formal_eval_pack import build_formal_eval_pack
from build_eval_slice_summary import build_eval_slice_summary
from final_release_check import check_data_governance_doc, check_formal_eval_outputs, check_quickstart_assets


class FinalReleaseCheckTests(unittest.TestCase):
    def test_build_formal_eval_pack_writes_smoke_and_formal_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_root = Path(temp_dir) / "eval_packs"
            outputs = build_formal_eval_pack(output_root=output_root)

            smoke_rows = [json.loads(line) for line in Path(outputs["smoke_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            formal_rows = [json.loads(line) for line in Path(outputs["formal_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            extended_rows = [json.loads(line) for line in Path(outputs["extended_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            combined_rows = [json.loads(line) for line in Path(outputs["combined_jsonl"]).read_text(encoding="utf-8").splitlines() if line.strip()]
            manifest = json.loads(Path(outputs["manifest_json"]).read_text(encoding="utf-8"))

        self.assertEqual(len(smoke_rows), 25)
        self.assertEqual(len(formal_rows), 120)
        self.assertEqual(len(extended_rows), 300)
        self.assertGreater(len(combined_rows), len(formal_rows))
        self.assertEqual(manifest["smoke_samples"], 25)
        self.assertEqual(manifest["formal_samples"], 120)
        self.assertEqual(manifest["extended_samples"], 300)
        self.assertIn("fbbp_formal", manifest["formal_tags"])
        self.assertIn("interaction_card_v2", manifest["formal_tags"])
        self.assertIn("protein_organism", manifest["extended_tags"])

    def test_run_formal_eval_script_bootstraps_src_path(self) -> None:
        script = (REPO_ROOT / "scripts" / "run_formal_eval.py").read_text(encoding="utf-8")

        self.assertIn("run_eval_config", script)
        self.assertIn('FORMAL_CONFIG = REPO_ROOT / "configs" / "formal_eval.yaml"', script)

    def test_run_extended_eval_script_targets_extended_config(self) -> None:
        script = (REPO_ROOT / "scripts" / "run_extended_eval.py").read_text(encoding="utf-8")

        self.assertIn("run_eval_config", script)
        self.assertIn('EXTENDED_CONFIG = REPO_ROOT / "configs" / "extended_eval.yaml"', script)

    def test_common_python_helper_is_used_by_demo_and_eval_scripts(self) -> None:
        helper = (REPO_ROOT / "scripts" / "common_python.ps1").read_text(encoding="utf-8")
        bootstrap_script = (REPO_ROOT / "scripts" / "bootstrap_sample_demo.ps1").read_text(encoding="utf-8")
        default_eval_script = (REPO_ROOT / "scripts" / "run_default_eval.ps1").read_text(encoding="utf-8")
        formal_eval_script = (REPO_ROOT / "scripts" / "run_formal_eval.ps1").read_text(encoding="utf-8")
        extended_eval_script = (REPO_ROOT / "scripts" / "run_extended_eval.ps1").read_text(encoding="utf-8")

        self.assertIn("Resolve-RepoPython", helper)
        self.assertIn("common_python.ps1", bootstrap_script)
        self.assertIn("Resolve-RepoPython", bootstrap_script)
        self.assertIn("common_python.ps1", default_eval_script)
        self.assertIn("Resolve-RepoPython", default_eval_script)
        self.assertIn("common_python.ps1", formal_eval_script)
        self.assertIn("Resolve-RepoPython", formal_eval_script)
        self.assertIn('$env:PGHOST = "127.0.0.1"', formal_eval_script)
        self.assertIn('$env:RERANKER_ENABLED = "0"', formal_eval_script)
        self.assertIn('$env:ANSWER_MODE = "extractive"', formal_eval_script)
        self.assertIn("common_python.ps1", extended_eval_script)
        self.assertIn("Resolve-RepoPython", extended_eval_script)

    def test_build_eval_slice_summary_groups_record_types_and_tags(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            results_path = Path(temp_dir) / "offline_eval_results.jsonl"
            results_path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "record_type": "csv",
                                "tags": "csv, interaction",
                                "answer_found": True,
                                "error": "",
                                "context_count": 3,
                                "top_score": 0.6,
                                "latency_ms": 12.0,
                                "answer_keyword_hit_rate": 1.0,
                                "source_hit_rate": 1.0,
                            },
                            ensure_ascii=False,
                        ),
                        json.dumps(
                            {
                                "record_type": "docx",
                                "tags": "docx, methodology",
                                "answer_found": True,
                                "error": "",
                                "context_count": 2,
                                "top_score": 0.5,
                                "latency_ms": 18.0,
                                "answer_keyword_hit_rate": 0.9,
                                "source_hit_rate": 1.0,
                            },
                            ensure_ascii=False,
                        ),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            output_root = Path(temp_dir) / "reports"
            outputs = build_eval_slice_summary(results_path=results_path, output_root=output_root)
            payload = json.loads(Path(outputs["summary_json"]).read_text(encoding="utf-8"))

        self.assertIn("csv", payload["by_record_type"])
        self.assertIn("docx", payload["by_record_type"])
        self.assertIn("interaction", payload["by_tag"])
        self.assertIn("methodology", payload["by_tag"])

    def test_quickstart_assets_exist(self) -> None:
        result = check_quickstart_assets()
        self.assertTrue(result["ok"])

    def test_data_governance_mentions_ci_release_gate(self) -> None:
        result = check_data_governance_doc()
        self.assertTrue(result["ok"])

    def test_formal_eval_outputs_exist(self) -> None:
        result = check_formal_eval_outputs()
        self.assertTrue(result["ok"])


if __name__ == "__main__":
    unittest.main()
