from __future__ import annotations

import os
import sys
import tempfile
import unittest
from importlib import import_module
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


class QualityCheckTests(unittest.TestCase):
    def test_quality_checks_fail_when_internal_id_is_shown_despite_display_name(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            answer="Protein PROT-00007 developability summary: expression=CHO",
            evidence_bundle={
                "anchor": {
                    "protein_id": "PROT-00007",
                    "protein_display_name": "ITI-D2",
                },
                "tables": {
                    "cmc_data": [
                        {
                            "fields": {
                                "expression_system": "CHO",
                            }
                        }
                    ]
                },
            },
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
        )

        self.assertFalse(result["passed"])
        self.assertIn("human_readable_entity_name", result["failed_checks"])

    def test_quality_checks_fail_when_reasoning_trace_is_incomplete(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            answer="Interaction INT-00001 for protein ITI-D2 has affinity 6.2 nM.",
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
                            }
                        }
                    ]
                },
            },
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "worker_evidence_fetch"},
            ],
        )

        self.assertFalse(result["passed"])
        self.assertIn("reasoning_trace_complete", result["failed_checks"])

    def test_quality_checks_pass_with_complete_trace_and_display_name(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            answer="Interaction INT-00001 for protein ITI-D2 has affinity 6.2 nM.",
            evidence_bundle={
                "anchor": {
                    "interaction_id": "INT-00001",
                    "protein_id": "PROT-00007",
                    "protein_display_name": "ITI-D2",
                },
                "tables": {
                    "affinity_data": [
                        {
                            "fields": {
                                "value": "6.2",
                                "unit": "nM",
                            }
                        }
                    ]
                },
            },
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
        )

        self.assertTrue(result["passed"])
        self.assertEqual(result["failed_checks"], [])

    def test_quality_checks_fail_when_compression_drops_preserved_tokens(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            answer="Compressed answer omitted the critical affinity value.",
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
                            }
                        }
                    ]
                },
            },
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
            compression_stats={
                "used": True,
                "preserved_tokens": ["6.2", "nM"],
            },
        )

        self.assertFalse(result["passed"])
        self.assertIn("compression_preservation", result["failed_checks"])

    def test_build_deepchecks_event_contains_reasoning_and_compression_metadata(self) -> None:
        deepchecks = import_module("ragkb.quality.deepchecks")

        event = deepchecks.build_monitoring_event(
            query="What is the affinity of INT-00001 for ITI-D2?",
            response={"answer": "Interaction INT-00001 for protein ITI-D2 has affinity 6.2 nM."},
            reasoning_steps=[
                {"step_type": "planner", "summary": "..."},
                {"step_type": "prompt_compression", "summary": "..."},
            ],
            quality_checks={"passed": True, "failed_checks": []},
            diagnostics={"stage_timings_ms": {"retrieval": 12.0}},
            compression_stats={"used": True, "post_tokens": 42},
        )

        self.assertIn("reasoning_steps", event["properties"])
        self.assertIn("quality_checks", event["properties"])
        self.assertIn("diagnostics", event["properties"])
        self.assertEqual(event["properties"]["compression"]["post_tokens"], 42)

    def test_monitoring_result_writes_event_alert_and_summary(self) -> None:
        deepchecks = import_module("ragkb.quality.deepchecks")

        with tempfile.TemporaryDirectory() as temp_dir:
            event_sink = Path(temp_dir) / "events.jsonl"
            alert_sink = Path(temp_dir) / "alerts.jsonl"
            with (
                unittest.mock.patch.dict(
                    os.environ,
                    {
                        "DEEPCHECKS_EVENT_SINK": str(event_sink),
                        "DEEPCHECKS_ALERT_SINK": str(alert_sink),
                    },
                    clear=False,
                ),
            ):
                summary = deepchecks.record_monitoring_result(
                    query="What is the affinity of INT-00001 for ITI-D2?",
                    response={
                        "route": "interaction-centered",
                        "engine": "direct",
                        "answer_mode": "openai",
                        "answer": "Interaction INT-00001 for protein ITI-D2 has affinity 6.2 nM.",
                    },
                    reasoning_steps=[{"step_type": "planner"}],
                    quality_checks={"passed": False, "failed_checks": ["answer_evidence_alignment"]},
                    diagnostics={"stage_timings_ms": {"retrieval": 10_000.0}, "failures": [], "degradations": []},
                    compression_stats={"used": False},
                    latency_alert_ms=1000,
                )
                monitor = deepchecks.summarize_monitoring_activity()

        self.assertTrue(summary["event_emitted"])
        self.assertEqual(summary["alert_count"], 2)
        self.assertEqual(monitor["event_count"], 1)
        self.assertEqual(monitor["alert_count"], 2)
        self.assertIn("quality_failure", monitor["alert_types"])
        self.assertIn("latency", monitor["alert_types"])

    def test_monitoring_summary_uses_high_tail_for_p95(self) -> None:
        deepchecks = import_module("ragkb.quality.deepchecks")

        with tempfile.TemporaryDirectory() as temp_dir:
            event_sink = Path(temp_dir) / "events.jsonl"
            event_sink.write_text(
                "\n".join(
                    [
                        '{"properties":{"route":"interaction-centered","total_latency_ms":0.15,"quality_checks":{"passed":true},"diagnostics":{"cache":{"query":"hit"}}}}',
                        '{"properties":{"route":"interaction-centered","total_latency_ms":144274.4,"quality_checks":{"passed":true},"diagnostics":{"cache":{"query":"miss"}}}}',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            with unittest.mock.patch.dict(
                os.environ,
                {"DEEPCHECKS_EVENT_SINK": str(event_sink)},
                clear=False,
            ):
                monitor = deepchecks.summarize_monitoring_activity()

        self.assertEqual(monitor["event_count"], 2)
        self.assertEqual(monitor["query_cache_hit_count"], 1)
        self.assertEqual(monitor["latency_ms"]["p95"], 144274.4)

    def test_quality_checks_fail_when_cross_table_join_is_inconsistent(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            query="What is the affinity of INT-00001 for ITI-D2?",
            answer="Interaction INT-00001 for protein ITI-D2 has affinity 6.2 nM.",
            contexts=[],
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
                            },
                            "foreign_keys": {
                                "interaction_id": "INT-99999",
                            },
                        }
                    ]
                },
            },
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
        )

        self.assertFalse(result["passed"])
        self.assertIn("cross_table_join_consistency", result["failed_checks"])

    def test_quality_checks_fail_when_document_constraint_terms_are_missing(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            query="Which citation field refers to the source itself?",
            answer="Use the source identifier field.",
            contexts=[
                {
                    "source": "methodology.docx",
                    "chunk_id": "doc:1",
                    "content": "Citation tracing fields in the schema: source title, source identifier, publication date.",
                    "metadata": {"record_type": "docx"},
                }
            ],
            evidence_bundle=None,
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
        )

        self.assertFalse(result["passed"])
        self.assertIn("document_constraint_alignment", result["failed_checks"])
        self.assertIn("citation_field_correctness", result["failed_checks"])

    def test_quality_checks_fail_when_conflicting_evidence_is_not_acknowledged(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            query="What is the affinity of INT-00001 for ITI-D2?",
            answer="Interaction INT-00001 for protein ITI-D2 has affinity 6.2 nM.",
            contexts=[],
            evidence_bundle={
                "anchor": {
                    "interaction_id": "INT-00001",
                    "protein_display_name": "ITI-D2",
                },
                "tables": {
                    "affinity_data": [
                        {"fields": {"value": "6.2", "unit": "nM"}},
                        {"fields": {"value": "8.4", "unit": "nM"}},
                    ]
                },
            },
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
        )

        self.assertFalse(result["passed"])
        self.assertIn("conflicting_evidence_handling", result["failed_checks"])

    def test_quality_checks_fail_when_no_retrieved_evidence_is_available(self) -> None:
        checks = import_module("ragkb.quality.checks")

        result = checks.run_answer_quality_checks(
            query="What is reported about the interaction between KLK7 and CDSN?",
            answer="Insufficient evidence to answer confidently.",
            contexts=[],
            evidence_bundle=None,
            reasoning_steps=[
                {"step_type": "planner"},
                {"step_type": "anchor_resolution"},
                {"step_type": "worker_evidence_fetch"},
                {"step_type": "solver_synthesis"},
                {"step_type": "quality_checks"},
            ],
        )

        self.assertFalse(result["passed"])
        self.assertIn("retrieval_evidence_available", result["failed_checks"])


if __name__ == "__main__":
    unittest.main()
