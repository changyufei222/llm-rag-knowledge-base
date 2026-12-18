from __future__ import annotations

import sys
import unittest
from importlib import import_module
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class ReasoningStepTests(unittest.TestCase):
    def test_make_reasoning_step_defaults_to_ok_with_empty_data(self) -> None:
        steps = import_module("ragkb.reasoning.steps")

        record = steps.make_reasoning_step("planner", "planned")

        self.assertEqual(
            record,
            {
                "step_type": "planner",
                "status": "ok",
                "summary": "planned",
                "data": {},
            },
        )

    def test_invoke_graph_returns_reasoning_steps_for_langgraph_path(self) -> None:
        from ragkb.config import Settings
        from ragkb.graph.workflow import invoke_graph

        with (
            mock.patch(
                "ragkb.graph.workflow.retrieve_query_contexts",
                return_value={
                    "contexts": [
                        {
                            "source": "methodology.docx",
                            "chunk_id": "doc:001",
                            "content": "Methodology section",
                            "metadata": {"record_type": "doc"},
                            "score": 0.88,
                        }
                    ],
                    "evidence_bundle": None,
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                    ],
                },
            ),
            mock.patch(
                "ragkb.graph.workflow.generate_query_answer",
                return_value={
                    "answer": "Method answer",
                    "compression_stats": {"used": False, "status": "skipped"},
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                        {"step_type": "solver_synthesis", "status": "ok", "summary": "answered", "data": {}},
                    ],
                },
            ),
            mock.patch(
                "ragkb.graph.workflow.evaluate_query_quality",
                return_value={
                    "quality_checks": {"passed": True, "failed_checks": [], "checks": []},
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                        {"step_type": "solver_synthesis", "status": "ok", "summary": "answered", "data": {}},
                        {"step_type": "quality_checks", "status": "ok", "summary": "checked", "data": {"passed": True, "failed_checks": [], "checks": []}},
                    ],
                },
            ),
        ):
            state = invoke_graph(
                query="What is the methodology?",
                settings=Settings(),
                top_k=3,
                forced_route="doc",
            )

        self.assertIn("reasoning_steps", state)
        self.assertEqual(
            [step["step_type"] for step in state["reasoning_steps"]],
            [
                "planner",
                "anchor_resolution",
                "worker_evidence_fetch",
                "solver_synthesis",
                "quality_checks",
            ],
        )

    def test_invoke_graph_quality_checks_use_real_check_payload(self) -> None:
        from ragkb.config import Settings
        from ragkb.graph.workflow import invoke_graph

        with (
            mock.patch(
                "ragkb.graph.workflow.retrieve_query_contexts",
                return_value={
                    "contexts": [
                        {
                            "source": "methodology.docx",
                            "chunk_id": "doc:001",
                            "content": "Methodology section",
                            "metadata": {"record_type": "docx"},
                            "score": 0.88,
                        }
                    ],
                    "evidence_bundle": None,
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                    ],
                },
            ),
            mock.patch(
                "ragkb.graph.workflow.generate_query_answer",
                return_value={
                    "answer": "Method answer",
                    "compression_stats": {"used": False, "status": "skipped"},
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                        {"step_type": "solver_synthesis", "status": "ok", "summary": "answered", "data": {}},
                    ],
                },
            ),
            mock.patch(
                "ragkb.graph.workflow.evaluate_query_quality",
                return_value={
                    "quality_checks": {
                        "passed": True,
                        "failed_checks": [],
                        "checks": [
                            {"name": "human_readable_entity_name", "passed": True, "details": {}},
                            {"name": "reasoning_trace_complete", "passed": True, "details": {}},
                            {"name": "answer_evidence_alignment", "passed": True, "details": {}},
                            {"name": "compression_preservation", "passed": True, "details": {"status": "skipped"}},
                            {"name": "document_constraint_alignment", "passed": True, "details": {"required_terms": []}},
                            {"name": "citation_field_correctness", "passed": True, "details": {"required": False, "required_terms": []}},
                            {"name": "cross_table_join_consistency", "passed": True, "details": {"mismatch_count": 0, "mismatches": []}},
                            {"name": "multi_hop_anchor_alignment", "passed": True, "details": {"required_tokens": []}},
                            {"name": "conflicting_evidence_handling", "passed": True, "details": {"conflict_count": 0, "conflicts": []}},
                        ],
                    },
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                        {"step_type": "solver_synthesis", "status": "ok", "summary": "answered", "data": {}},
                        {"step_type": "quality_checks", "status": "ok", "summary": "checked", "data": {
                            "passed": True,
                            "failed_checks": [],
                            "checks": [
                                {"name": "human_readable_entity_name", "passed": True, "details": {}},
                                {"name": "reasoning_trace_complete", "passed": True, "details": {}},
                                {"name": "answer_evidence_alignment", "passed": True, "details": {}},
                                {"name": "compression_preservation", "passed": True, "details": {"status": "skipped"}},
                                {"name": "document_constraint_alignment", "passed": True, "details": {"required_terms": []}},
                                {"name": "citation_field_correctness", "passed": True, "details": {"required": False, "required_terms": []}},
                                {"name": "cross_table_join_consistency", "passed": True, "details": {"mismatch_count": 0, "mismatches": []}},
                                {"name": "multi_hop_anchor_alignment", "passed": True, "details": {"required_tokens": []}},
                                {"name": "conflicting_evidence_handling", "passed": True, "details": {"conflict_count": 0, "conflicts": []}},
                            ],
                        }},
                    ],
                },
            ),
        ):
            state = invoke_graph(
                query="What is the methodology?",
                settings=Settings(),
                top_k=3,
                forced_route="docx",
            )

        quality = state["reasoning_steps"][-1]["data"]
        self.assertIn("checks", quality)
        self.assertIn("failed_checks", quality)
        self.assertEqual(
            [check["name"] for check in quality["checks"]],
            [
                "human_readable_entity_name",
                "reasoning_trace_complete",
                "answer_evidence_alignment",
                "compression_preservation",
                "document_constraint_alignment",
                "citation_field_correctness",
                "cross_table_join_consistency",
                "multi_hop_anchor_alignment",
                "conflicting_evidence_handling",
            ],
        )

    def test_compress_prompt_preserves_numbered_contexts_and_key_tokens(self) -> None:
        compression = import_module("ragkb.reasoning.compression")

        payload = compression.assemble_solver_prompt(
            query="What is the affinity of INT-00001 for ITI-D2?",
            evidence_bundle={
                "anchor": {
                    "interaction_id": "INT-00001",
                    "protein_display_name": "ITI-D2",
                },
                "tables": {
                    "affinity_data": [
                        {
                            "fields": {
                                "value": "6.2",
                                "unit": "nM",
                                "determination_method": "Experimental",
                            }
                        }
                    ]
                },
            },
            contexts=[
                {
                    "source": "ragppi_ingest.csv",
                    "content": "KLK7 directly cleaves CDSN during desquamation.",
                    "metadata": {
                        "Sources_title": "RAGPPI interaction abstract: KLK7>CDSN",
                        "Sources_identifier": "Set_1",
                    },
                }
            ],
        )

        result = compression.compress_prompt(payload, enabled=True)

        self.assertTrue(result["used"])
        self.assertIn("[1]", result["compressed_prompt"])
        self.assertIn("6.2", result["compressed_prompt"])
        self.assertIn("nM", result["compressed_prompt"])

    def test_compress_prompt_skips_when_prompt_is_below_threshold(self) -> None:
        compression = import_module("ragkb.reasoning.compression")

        payload = compression.assemble_solver_prompt(
            query="Short question?",
            evidence_bundle=None,
            contexts=[
                {
                    "source": "tiny.txt",
                    "content": "brief context",
                    "metadata": {"File_Name": "tiny.txt"},
                }
            ],
        )

        result = compression.compress_prompt(payload, enabled=True, min_tokens=999)

        self.assertFalse(result["used"])
        self.assertEqual(result["stats"]["status"], "below_threshold")
        self.assertEqual(result["stats"]["threshold_tokens"], 999)

    def test_assemble_solver_prompt_preserves_grounded_csv_fact_from_metadata(self) -> None:
        compression = import_module("ragkb.reasoning.compression")

        payload = compression.assemble_solver_prompt(
            query="What is reported about the interaction between KLK7 and CDSN?",
            evidence_bundle=None,
            contexts=[
                {
                    "source": "ragppi_ingest.csv",
                    "content": "File_Name: RAGPPI_Set_1\nProteins_canonical_name: KLK7\nTargets_gene_name: CDSN",
                    "metadata": {
                        "record_type": "csv",
                        "GT_answer": "KLK7 directly cleaves CDSN and supports desquamation.",
                        "Sources_title": "RAGPPI interaction abstract: KLK7>CDSN",
                        "Sources_identifier": "Set_1",
                    },
                }
            ],
        )

        self.assertIn("Grounded Evidence Facts:", payload["prompt_text"])
        self.assertIn("KLK7 directly cleaves CDSN and supports desquamation.", payload["prompt_text"])

    def test_compress_prompt_keeps_grounded_csv_fact_from_metadata(self) -> None:
        compression = import_module("ragkb.reasoning.compression")

        payload = compression.assemble_solver_prompt(
            query="What is reported about the interaction between KLK7 and CDSN? Summarize the biological significance concisely.",
            evidence_bundle=None,
            contexts=[
                {
                    "source": "ragppi_ingest.csv",
                    "content": (
                        "File_Name: RAGPPI_Set_1\n"
                        "Proteins_canonical_name: KLK7\n"
                        "Targets_gene_name: CDSN\n"
                        "Proteins_description: Corneodesmosin is involved in skin desquamation."
                    ),
                    "metadata": {
                        "record_type": "csv",
                        "GT_answer": "KLK7 directly cleaves CDSN and supports desquamation.",
                        "Sources_title": "RAGPPI interaction abstract: KLK7>CDSN",
                        "Sources_identifier": "Set_1",
                    },
                },
                {
                    "source": "interaction_cards_v2.jsonl",
                    "content": "Interaction Centered Card: INT-00001\nProtein Context: unrelated background",
                    "metadata": {"record_type": "jsonl"},
                },
            ],
        )

        result = compression.compress_prompt(payload, enabled=True)

        self.assertTrue(result["used"])
        self.assertIn("Grounded Evidence Facts:", result["compressed_prompt"])
        self.assertIn("KLK7 directly cleaves CDSN and supports desquamation.", result["compressed_prompt"])


if __name__ == "__main__":
    unittest.main()
