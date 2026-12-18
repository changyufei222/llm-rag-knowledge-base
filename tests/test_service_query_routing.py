from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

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

from ragkb.config import Settings
from ragkb.runtime_cache import clear_all_runtime_caches
from ragkb.service import query_knowledge


class ServiceQueryRoutingTests(unittest.TestCase):
    def setUp(self) -> None:
        clear_all_runtime_caches()

    def test_query_knowledge_returns_reasoning_steps_when_requested(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"

        contexts = [
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00001",
                "content": "Interaction Centered Card: INT-00001",
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                    "query_center": "interaction",
                    "interaction_id": "INT-00001",
                    "protein_id": "PROT-00007",
                    "canonical_name": "ITI-D2",
                    "domain_id": "DOM-001",
                    "target_variant_id": "TV-001",
                },
                "score": 0.92,
            }
        ]
        related_rows = [
            {
                "source": "affinity_data.csv",
                "chunk_id": "affinity_data:AFF-001",
                "content": "Table: affinity_data\nPrimary Key: affinity_id = AFF-001\nInteraction Id: INT-00001\nValue: 6.2\nUnit: nM\nDetermination Method: Experimental",
                "metadata": {
                    "card_type": "raw_row",
                    "table_name": "affinity_data",
                    "primary_key_field": "affinity_id",
                    "primary_key_value": "AFF-001",
                    "foreign_keys": {"interaction_id": "INT-00001"},
                },
            },
        ]

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "interaction-centered",
                    "query_center": "interaction",
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                },
            ),
            mock.patch("ragkb.service.retrieve", return_value=contexts),
            mock.patch("ragkb.service.fetch_related_rows", return_value=related_rows),
            mock.patch("ragkb.service.build_answer", return_value="Structured answer"),
        ):
            response = query_knowledge(
                settings=settings,
                query="What is the affinity of INT-00001 for ITI-D2?",
                top_k=3,
                include_answer=True,
                include_evidence=True,
                include_reasoning_steps=True,
                engine="direct",
            )

        self.assertEqual(
            [step["step_type"] for step in response["reasoning_steps"]],
            [
                "planner",
                "anchor_resolution",
                "worker_evidence_fetch",
                "solver_synthesis",
                "quality_checks",
            ],
        )
        self.assertEqual(response["reasoning_steps"][1]["data"]["protein_display_name"], "ITI-D2")

    def test_query_knowledge_uses_langgraph_reasoning_steps_when_requested(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "doc",
                    "query_center": "doc",
                    "record_type": "doc",
                },
            ),
            mock.patch(
                "ragkb.graph.workflow.invoke_graph",
                return_value={
                    "route": "doc",
                    "contexts": [
                        {
                            "source": "methodology.docx",
                            "chunk_id": "doc:001",
                            "content": "Methodology section",
                            "metadata": {"record_type": "doc"},
                            "score": 0.88,
                        }
                    ],
                    "answer": "Method answer",
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                        {"step_type": "solver_synthesis", "status": "ok", "summary": "answered", "data": {}},
                        {
                            "step_type": "quality_checks",
                            "status": "ok",
                            "summary": "checked",
                            "data": {
                                "passed": True,
                                "failed_checks": [],
                                "checks": [
                                    {"name": "human_readable_entity_name", "passed": True, "details": {}},
                                    {"name": "reasoning_trace_complete", "passed": True, "details": {}},
                                    {"name": "answer_evidence_alignment", "passed": True, "details": {}},
                                    {"name": "compression_preservation", "passed": True, "details": {"status": "skipped"}},
                                ],
                            },
                        },
                    ],
                },
            ),
        ):
            response = query_knowledge(
                settings=settings,
                query="What is the methodology?",
                top_k=3,
                include_answer=True,
                include_reasoning_steps=True,
                engine="langgraph",
            )

        self.assertEqual(response["answer"], "Method answer")
        self.assertEqual(response["reasoning_steps"][0]["step_type"], "planner")
        self.assertEqual(response["reasoning_steps"][-1]["step_type"], "quality_checks")
        self.assertIn("quality_checks", response)
        self.assertIn("checks", response["quality_checks"])
        self.assertEqual(
            [check["name"] for check in response["quality_checks"]["checks"]],
            [
                "human_readable_entity_name",
                "reasoning_trace_complete",
                "answer_evidence_alignment",
                "compression_preservation",
            ],
        )

    def test_query_knowledge_preserves_docx_record_type_for_langgraph_doc_queries(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"

        def retrieve_side_effect(query, top_k, settings, record_type=None, filters=None):
            if record_type == "docx":
                return [
                    {
                        "source": "methodology.docx",
                        "chunk_id": "doc:001",
                        "content": "Methodology section",
                        "metadata": {"record_type": "docx"},
                        "score": 0.88,
                    }
                ]
            return []

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "doc",
                    "query_center": None,
                    "record_type": "docx",
                    "card_type": None,
                },
            ),
            mock.patch(
                "ragkb.graph.workflow.retrieve_query_contexts",
                return_value={
                    "contexts": retrieve_side_effect(None, None, None, record_type="docx"),
                    "evidence_bundle": None,
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "anchor_resolution", "status": "ok", "summary": "no structured anchor", "data": {}},
                        {"step_type": "worker_evidence_fetch", "status": "ok", "summary": "retrieved docs", "data": {}},
                    ],
                },
            ) as retrieve_mock,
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
            response = query_knowledge(
                settings=settings,
                query="Why was the FBTP sample workflow created?",
                top_k=3,
                record_type="docx",
                include_answer=True,
                include_reasoning_steps=True,
                engine="langgraph",
            )

        self.assertEqual(response["result_count"], 1)
        self.assertEqual(response["results"][0]["metadata"]["record_type"], "docx")
        self.assertEqual(retrieve_mock.call_args.kwargs["record_type"], "docx")

    def test_query_knowledge_includes_prompt_compression_step_when_enabled(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"

        contexts = [
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00001",
                "content": "Interaction Centered Card: INT-00001",
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                    "query_center": "interaction",
                    "interaction_id": "INT-00001",
                    "protein_id": "PROT-00007",
                    "canonical_name": "ITI-D2",
                },
                "score": 0.92,
            }
        ]
        related_rows = [
            {
                "source": "affinity_data.csv",
                "chunk_id": "affinity_data:AFF-001",
                "content": "Table: affinity_data\nPrimary Key: affinity_id = AFF-001\nInteraction Id: INT-00001\nValue: 6.2\nUnit: nM",
                "metadata": {
                    "card_type": "raw_row",
                    "table_name": "affinity_data",
                    "primary_key_field": "affinity_id",
                    "primary_key_value": "AFF-001",
                    "foreign_keys": {"interaction_id": "INT-00001"},
                },
            }
        ]

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "interaction-centered",
                    "query_center": "interaction",
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                },
            ),
            mock.patch("ragkb.service.retrieve", return_value=contexts),
            mock.patch("ragkb.service.fetch_related_rows", return_value=related_rows),
            mock.patch("ragkb.service.build_answer", return_value="Structured answer"),
        ):
            response = query_knowledge(
                settings=settings,
                query="What is the affinity of INT-00001 for ITI-D2?",
                top_k=3,
                include_answer=True,
                include_reasoning_steps=True,
                enable_prompt_compression=True,
                engine="direct",
            )

        self.assertEqual(response["reasoning_steps"][-2]["step_type"], "prompt_compression")

    def test_query_knowledge_reuses_query_cache_for_identical_requests(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"
        settings.query_cache_enabled = True

        contexts = [
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00001",
                "content": "Interaction Centered Card: INT-00001",
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                    "query_center": "interaction",
                    "interaction_id": "INT-00001",
                    "protein_id": "PROT-00007",
                    "canonical_name": "ITI-D2",
                },
                "score": 0.92,
            }
        ]
        related_rows = [
            {
                "source": "affinity_data.csv",
                "chunk_id": "affinity_data:AFF-001",
                "content": "Table: affinity_data\nInteraction Id: INT-00001\nValue: 6.2\nUnit: nM",
                "metadata": {
                    "card_type": "raw_row",
                    "table_name": "affinity_data",
                    "primary_key_field": "affinity_id",
                    "primary_key_value": "AFF-001",
                    "foreign_keys": {"interaction_id": "INT-00001"},
                },
            }
        ]

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "interaction-centered",
                    "query_center": "interaction",
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                },
            ),
            mock.patch("ragkb.service.retrieve", return_value=contexts) as retrieve_mock,
            mock.patch("ragkb.service.fetch_related_rows", return_value=related_rows),
            mock.patch("ragkb.service.build_answer", return_value="Structured answer") as build_answer_mock,
        ):
            first = query_knowledge(
                settings=settings,
                query="What is the affinity of INT-00001 for ITI-D2?",
                top_k=3,
                include_answer=True,
                include_reasoning_steps=True,
                engine="direct",
            )
            second = query_knowledge(
                settings=settings,
                query="What is the affinity of INT-00001 for ITI-D2?",
                top_k=3,
                include_answer=True,
                include_reasoning_steps=True,
                engine="direct",
            )

        self.assertEqual(retrieve_mock.call_count, 1)
        self.assertEqual(build_answer_mock.call_count, 1)
        self.assertEqual(first["answer"], second["answer"])
        self.assertTrue(second["diagnostics"]["served_from_cache"])
        self.assertEqual(second["diagnostics"]["cache"]["query"], "hit")

    def test_query_knowledge_passes_compressed_prompt_to_build_answer(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.prompt_compression_min_tokens = 1

        contexts = [
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00001",
                "content": "Interaction Centered Card: INT-00001",
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                    "query_center": "interaction",
                    "interaction_id": "INT-00001",
                    "protein_id": "PROT-00007",
                    "canonical_name": "ITI-D2",
                },
                "score": 0.92,
            }
        ]
        related_rows = [
            {
                "source": "affinity_data.csv",
                "chunk_id": "affinity_data:AFF-001",
                "content": "Table: affinity_data\nPrimary Key: affinity_id = AFF-001\nInteraction Id: INT-00001\nValue: 6.2\nUnit: nM",
                "metadata": {
                    "card_type": "raw_row",
                    "table_name": "affinity_data",
                    "primary_key_field": "affinity_id",
                    "primary_key_value": "AFF-001",
                    "foreign_keys": {"interaction_id": "INT-00001"},
                },
            }
        ]

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "interaction-centered",
                    "query_center": "interaction",
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                },
            ),
            mock.patch("ragkb.service.retrieve", return_value=contexts),
            mock.patch("ragkb.service.fetch_related_rows", return_value=related_rows),
            mock.patch("ragkb.service.build_answer", return_value="Compressed answer") as build_answer,
        ):
            response = query_knowledge(
                settings=settings,
                query="What is the affinity of INT-00001 for ITI-D2?",
                top_k=3,
                include_answer=True,
                include_reasoning_steps=True,
                enable_prompt_compression=True,
                engine="direct",
            )

        self.assertEqual(response["answer"], "Compressed answer")
        self.assertTrue(build_answer.call_args.kwargs["compression_result"]["used"])
        self.assertIn("[1]", build_answer.call_args.kwargs["compression_result"]["compressed_prompt"])

    def test_query_knowledge_skips_compression_below_threshold(self) -> None:
        settings = Settings()
        settings.answer_mode = "openai"
        settings.prompt_compression_min_tokens = 999

        contexts = [
            {
                "source": "tiny.txt",
                "chunk_id": "tiny:001",
                "content": "brief context",
                "metadata": {"record_type": "text"},
                "score": 0.92,
            }
        ]

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "fallback-generic",
                    "query_center": None,
                    "record_type": "text",
                    "card_type": None,
                },
            ),
            mock.patch("ragkb.service.retrieve", return_value=contexts),
            mock.patch("ragkb.service.build_answer", return_value="Short answer") as build_answer,
        ):
            response = query_knowledge(
                settings=settings,
                query="Short question?",
                top_k=1,
                record_type="text",
                include_answer=True,
                include_reasoning_steps=True,
                enable_prompt_compression=True,
                engine="direct",
                answer_mode="openai",
            )

        self.assertEqual(response["answer"], "Short answer")
        self.assertFalse(build_answer.call_args.kwargs["compression_result"]["used"])
        self.assertEqual(build_answer.call_args.kwargs["compression_result"]["stats"]["status"], "below_threshold")

    def test_query_knowledge_emits_online_monitoring_event_when_enabled(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"

        contexts = [
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00001",
                "content": "Interaction Centered Card: INT-00001",
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                    "query_center": "interaction",
                    "interaction_id": "INT-00001",
                    "protein_id": "PROT-00007",
                    "canonical_name": "ITI-D2",
                },
                "score": 0.92,
            }
        ]
        related_rows = [
            {
                "source": "affinity_data.csv",
                "chunk_id": "affinity_data:AFF-001",
                "content": "Table: affinity_data\nPrimary Key: affinity_id = AFF-001\nInteraction Id: INT-00001\nValue: 6.2\nUnit: nM",
                "metadata": {
                    "card_type": "raw_row",
                    "table_name": "affinity_data",
                    "primary_key_field": "affinity_id",
                    "primary_key_value": "AFF-001",
                    "foreign_keys": {"interaction_id": "INT-00001"},
                },
            }
        ]

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "interaction-centered",
                    "query_center": "interaction",
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                },
            ),
            mock.patch("ragkb.service.retrieve", return_value=contexts),
            mock.patch("ragkb.service.fetch_related_rows", return_value=related_rows),
            mock.patch("ragkb.service.build_answer", return_value="Structured answer"),
            mock.patch("ragkb.quality.deepchecks.emit_monitoring_event") as emit_monitoring_event,
        ):
            query_knowledge(
                settings=settings,
                query="What is the affinity of INT-00001 for ITI-D2?",
                top_k=3,
                include_answer=True,
                include_reasoning_steps=True,
                enable_online_quality_monitoring=True,
                engine="direct",
            )

        emit_monitoring_event.assert_called_once()

    def test_query_knowledge_builds_structured_interaction_evidence_bundle(self) -> None:
        settings = Settings()
        settings.answer_mode = "extractive"

        contexts = [
            {
                "source": "interaction_cards_v2.jsonl",
                "chunk_id": "interaction-v2:INT-00001",
                "content": "Interaction Centered Card: INT-00001",
                "metadata": {
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                    "query_center": "interaction",
                    "interaction_id": "INT-00001",
                    "protein_id": "ITI-D2",
                    "domain_id": "DOM-001",
                    "target_variant_id": "TV-001",
                },
                "score": 0.92,
            }
        ]
        related_rows = [
            {
                "source": "interactions.csv",
                "chunk_id": "interactions:INT-00001",
                "content": "Table: interactions\nPrimary Key: interaction_id = INT-00001\nInteraction Class: binder",
                "metadata": {
                    "card_type": "raw_row",
                    "table_name": "interactions",
                    "primary_key_field": "interaction_id",
                    "primary_key_value": "INT-00001",
                    "foreign_keys": {"domain_id": "DOM-001"},
                },
            },
            {
                "source": "affinity_data.csv",
                "chunk_id": "affinity_data:AFF-001",
                "content": "Table: affinity_data\nPrimary Key: affinity_id = AFF-001\nInteraction Id: INT-00001\nValue: 6.2\nUnit: nM\nDetermination Method: Experimental",
                "metadata": {
                    "card_type": "raw_row",
                    "table_name": "affinity_data",
                    "primary_key_field": "affinity_id",
                    "primary_key_value": "AFF-001",
                    "foreign_keys": {"interaction_id": "INT-00001"},
                },
            },
        ]
        captured: dict[str, object] = {}

        def fake_build_answer(query, passed_contexts, passed_settings, evidence_bundle=None):
            captured["bundle"] = evidence_bundle
            return "Structured answer"

        with (
            mock.patch(
                "ragkb.service.classify_query_route",
                return_value={
                    "route": "interaction-centered",
                    "query_center": "interaction",
                    "record_type": "jsonl",
                    "card_type": "interaction_card_v2",
                },
            ),
            mock.patch("ragkb.service.retrieve", return_value=contexts),
            mock.patch("ragkb.service.fetch_related_rows", return_value=related_rows),
            mock.patch("ragkb.service.build_answer", side_effect=fake_build_answer),
        ):
            response = query_knowledge(
                settings=settings,
                query="这个 interaction 的 affinity 是多少",
                top_k=3,
                include_answer=True,
                include_evidence=True,
                engine="direct",
            )

        self.assertEqual(response["route"], "interaction-centered")
        self.assertEqual(response["answer"], "Structured answer")
        self.assertIn("evidence", response)
        self.assertEqual(response["evidence"]["query_center"], "interaction")
        self.assertEqual(response["evidence"]["anchor"]["interaction_id"], "INT-00001")
        self.assertIn("affinity_data", response["evidence"]["tables"])
        self.assertEqual(response["evidence"]["tables"]["affinity_data"][0]["fields"]["value"], "6.2")
        self.assertEqual(captured["bundle"]["anchor"]["protein_id"], "ITI-D2")
        self.assertNotIn("reasoning_steps", response)


if __name__ == "__main__":
    unittest.main()
