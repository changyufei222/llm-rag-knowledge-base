from __future__ import annotations

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_reasoning_quality_gate.py"

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _load_script_module():
    spec = importlib.util.spec_from_file_location("run_reasoning_quality_gate", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load run_reasoning_quality_gate.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("psycopg", types.SimpleNamespace(Connection=object))
    sys.modules.setdefault("pgvector", types.SimpleNamespace())
    sys.modules.setdefault(
        "pgvector.psycopg",
        types.SimpleNamespace(
            Vector=lambda value: value,
            register_vector=lambda conn: None,
        ),
    )
    sys.modules.setdefault("psycopg.types", types.SimpleNamespace())
    sys.modules.setdefault("psycopg.types.json", types.SimpleNamespace(Json=lambda value: value))
    spec.loader.exec_module(module)
    return module


class QualityGateScriptTests(unittest.TestCase):
    def test_build_settings_loads_dotenv_and_applies_rerank_override(self) -> None:
        module = _load_script_module()

        settings = types.SimpleNamespace(reranker_enabled=True, pg_table="rag_documents_bge_m3")
        with (
            mock.patch.object(module, "load_dotenv") as load_dotenv,
            mock.patch.object(module, "Settings", return_value=settings),
        ):
            result = module._build_settings({"retrieval": {"rerank": False}})

        load_dotenv.assert_called_once()
        self.assertIs(result, settings)
        self.assertFalse(result.reranker_enabled)

    def test_build_settings_applies_pg_table_override(self) -> None:
        module = _load_script_module()

        settings = types.SimpleNamespace(reranker_enabled=True, pg_table="rag_documents_bge_m3")
        with (
            mock.patch.object(module, "load_dotenv"),
            mock.patch.object(module, "Settings", return_value=settings),
        ):
            result = module._build_settings({"database": {"pg_table": "rag_documents_smoke_bge_m3"}})

        self.assertIs(result, settings)
        self.assertEqual(result.pg_table, "rag_documents_smoke_bge_m3")

    def test_offline_eval_import_does_not_require_reporting_module_until_outputs_are_written(self) -> None:
        sys.modules.pop("ragkb.eval.offline_eval", None)

        with mock.patch.dict(sys.modules, {"ragkb.eval.reporting": None}):
            module = importlib.import_module("ragkb.eval.offline_eval")

        self.assertTrue(hasattr(module, "_parse_eval_config"))
        self.assertTrue(hasattr(module, "_write_outputs"))

    def test_run_quality_gate_returns_stage_timings_in_summary(self) -> None:
        module = _load_script_module()

        fake_eval_cfg = types.SimpleNamespace(
            dataset_path=Path("fake.jsonl"),
            top_k=3,
            answer_mode="openai",
            fail_on_error=False,
            max_rows=None,
        )
        fake_rows = [
            {
                "question": "What is the methodology?",
                "record_type": "docx",
            }
        ]
        fake_response = {
            "answer": "Method answer",
            "evidence": {},
            "reasoning_steps": [
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
        }
        fake_quality = {"passed": True, "failed_checks": [], "checks": []}

        with (
            mock.patch.object(module, "_load_yaml", return_value={}),
            mock.patch.object(module, "_parse_eval_config", return_value=fake_eval_cfg),
            mock.patch.object(module, "_build_settings", return_value=types.SimpleNamespace()),
            mock.patch.object(module, "_load_jsonl", return_value=fake_rows),
            mock.patch.object(
                module,
                "warm_runtime",
                return_value={"ok": True, "cached": False, "steps": [], "errors": [], "timings_ms": {}, "total_ms": 0.0},
            ),
            mock.patch.object(module, "query_knowledge", return_value=fake_response),
            mock.patch.object(module, "run_answer_quality_checks", return_value=fake_quality),
        ):
            summary = module.run_quality_gate(Path("configs/default.yaml"))

        self.assertEqual(summary["samples"], 1)
        self.assertIn("stage_timings_ms", summary)
        self.assertIn("query_knowledge", summary["stage_timings_ms"])
        self.assertIn("quality_checks", summary["stage_timings_ms"])

    def test_run_quality_gate_records_row_errors_and_continues_when_fail_on_error_is_false(self) -> None:
        module = _load_script_module()

        fake_eval_cfg = types.SimpleNamespace(
            dataset_path=Path("fake.jsonl"),
            top_k=3,
            answer_mode="openai",
            fail_on_error=False,
            max_rows=None,
        )
        fake_rows = [
            {"question": "Question 1", "record_type": "docx"},
            {"question": "Question 2", "record_type": "docx"},
        ]
        fake_response = {
            "answer": "Method answer",
            "evidence": {},
            "reasoning_steps": [
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
            "quality_checks": {"passed": True, "failed_checks": [], "checks": []},
        }

        with (
            mock.patch.object(module, "_load_yaml", return_value={}),
            mock.patch.object(module, "_parse_eval_config", return_value=fake_eval_cfg),
            mock.patch.object(module, "_build_settings", return_value=types.SimpleNamespace()),
            mock.patch.object(module, "_load_jsonl", return_value=fake_rows),
            mock.patch.object(
                module,
                "warm_runtime",
                return_value={"ok": True, "cached": False, "steps": [], "errors": [], "timings_ms": {}, "total_ms": 0.0},
            ),
            mock.patch.object(module, "query_knowledge", side_effect=[TimeoutError("row timeout"), fake_response]),
        ):
            summary = module.run_quality_gate(Path("configs/default.yaml"))

        self.assertEqual(summary["samples"], 2)
        self.assertFalse(summary["passed"])
        self.assertEqual(summary["failure_count"], 0)
        self.assertEqual(summary["error_count"], 1)
        self.assertEqual(len(summary["errors"]), 1)
        self.assertEqual(summary["errors"][0]["row"], 1)
        self.assertIn("row timeout", summary["errors"][0]["error"])

    def test_run_quality_gate_performs_runtime_warmup_before_row_processing(self) -> None:
        module = _load_script_module()

        fake_eval_cfg = types.SimpleNamespace(
            dataset_path=Path("fake.jsonl"),
            top_k=3,
            answer_mode="openai",
            fail_on_error=False,
            max_rows=None,
        )
        fake_rows = [{"question": "Question 1", "record_type": "docx"}]
        fake_response = {
            "answer": "Method answer",
            "evidence": {},
            "reasoning_steps": [],
            "quality_checks": {"passed": True, "failed_checks": [], "checks": []},
        }
        call_order: list[str] = []

        def warm_runtime_side_effect(*args, **kwargs):
            call_order.append("warmup")
            return {"ok": True, "cached": False, "steps": [], "errors": [], "timings_ms": {}, "total_ms": 12.3}

        def query_knowledge_side_effect(*args, **kwargs):
            call_order.append("query")
            return fake_response

        with (
            mock.patch.object(module, "_load_yaml", return_value={}),
            mock.patch.object(module, "_parse_eval_config", return_value=fake_eval_cfg),
            mock.patch.object(module, "_build_settings", return_value=types.SimpleNamespace()),
            mock.patch.object(module, "_load_jsonl", return_value=fake_rows),
            mock.patch.object(module, "warm_runtime", side_effect=warm_runtime_side_effect) as warm_runtime,
            mock.patch.object(module, "query_knowledge", side_effect=query_knowledge_side_effect),
        ):
            summary = module.run_quality_gate(Path("configs/default.yaml"))

        warm_runtime.assert_called_once()
        self.assertTrue(warm_runtime.call_args.kwargs["include_reranker"])
        self.assertTrue(warm_runtime.call_args.kwargs["include_llm"])
        self.assertEqual(call_order, ["warmup", "query"])
        self.assertIn("warmup", summary)
        self.assertTrue(summary["warmup"]["ok"])


if __name__ == "__main__":
    unittest.main()
