from __future__ import annotations

import os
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

from fastapi.testclient import TestClient

from ragkb.api import QueryRequest, _api_token, create_app


class ApiReasoningTests(unittest.TestCase):
    def test_query_request_accepts_reasoning_and_compression_flags(self) -> None:
        payload = QueryRequest(
            query="How is ITI-D2?",
            include_reasoning_steps=True,
            enable_prompt_compression=True,
            enable_online_quality_monitoring=True,
        )

        self.assertTrue(payload.include_reasoning_steps)
        self.assertTrue(payload.enable_prompt_compression)
        self.assertTrue(payload.enable_online_quality_monitoring)

    def test_query_endpoint_returns_reasoning_steps_when_present(self) -> None:
        with (
            mock.patch(
                "ragkb.api.warm_runtime",
                return_value={"ok": True, "cached": False, "steps": [], "errors": [], "timings_ms": {}, "total_ms": 0.0},
            ),
            mock.patch(
                "ragkb.api.query_knowledge",
                return_value={
                    "query": "How is ITI-D2?",
                    "record_type": None,
                    "route": "protein-centered",
                    "filters": [],
                    "top_k": 5,
                    "engine": "direct",
                    "answer_mode": "extractive",
                    "answer": "Protein ITI-D2 developability summary: expression=P. pastoris.",
                    "result_count": 1,
                    "results": [],
                    "evidence": {},
                    "reasoning_steps": [
                        {"step_type": "planner", "status": "ok", "summary": "planned", "data": {}},
                        {"step_type": "quality_checks", "status": "ok", "summary": "checked", "data": {"passed": True}},
                    ],
                    "quality_checks": {"passed": True, "failed_checks": []},
                },
            ),
        ):
            app = create_app()
            with TestClient(app) as client:
                headers = {}
                token = _api_token()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                response = client.post(
                    "/query",
                    json={
                        "query": "How is ITI-D2?",
                        "include_reasoning_steps": True,
                        "enable_prompt_compression": True,
                    },
                    headers=headers,
                )

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertIn("reasoning_steps", payload)
        self.assertEqual(payload["reasoning_steps"][0]["step_type"], "planner")
        self.assertIn("quality_checks", payload)

    def test_app_startup_runs_runtime_warmup_with_real_flags(self) -> None:
        warmup_summary = {
            "ok": True,
            "cached": False,
            "steps": [{"name": "embeddings", "status": "ok", "elapsed_ms": 1.0, "details": {}}],
            "errors": [],
            "timings_ms": {"embeddings": 1.0},
            "total_ms": 1.0,
        }

        with mock.patch("ragkb.api.warm_runtime", return_value=warmup_summary) as warm_runtime:
            app = create_app()
            with TestClient(app):
                pass

        warm_runtime.assert_called_once()
        self.assertTrue(warm_runtime.call_args.kwargs["force"])
        self.assertTrue(warm_runtime.call_args.kwargs["include_reranker"])
        self.assertTrue(warm_runtime.call_args.kwargs["include_llm"])
        self.assertEqual(app.state.runtime_warmup, warmup_summary)

    def test_app_startup_warmup_failure_does_not_block_query_requests(self) -> None:
        warmup_summary = {
            "ok": False,
            "cached": False,
            "steps": [{"name": "llm", "status": "error", "elapsed_ms": 1.0, "details": {"error": "timeout"}}],
            "errors": [{"name": "llm", "error": "timeout"}],
            "timings_ms": {"llm": 1.0},
            "total_ms": 1.0,
        }

        with (
            mock.patch("ragkb.api.warm_runtime", return_value=warmup_summary),
            mock.patch(
                "ragkb.api.query_knowledge",
                return_value={
                    "query": "How is ITI-D2?",
                    "record_type": None,
                    "route": "protein-centered",
                    "filters": [],
                    "top_k": 5,
                    "engine": "direct",
                    "answer_mode": "extractive",
                    "answer": "Protein ITI-D2 developability summary: expression=P. pastoris.",
                    "result_count": 1,
                    "results": [],
                    "evidence": {},
                    "reasoning_steps": [],
                    "quality_checks": {"passed": True, "failed_checks": []},
                },
            ),
        ):
            app = create_app()
            with TestClient(app) as client:
                headers = {}
                token = _api_token()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                response = client.post("/query", json={"query": "How is ITI-D2?"}, headers=headers)

        self.assertEqual(response.status_code, 200)
        self.assertFalse(app.state.runtime_warmup["ok"])

    def test_ready_endpoint_returns_readiness_payload(self) -> None:
        with (
            mock.patch(
                "ragkb.api.warm_runtime",
                return_value={"ok": True, "cached": False, "steps": [], "errors": [], "timings_ms": {}, "total_ms": 0.0},
            ),
            mock.patch(
                "ragkb.api.readiness_report",
                return_value={
                    "ok": True,
                    "db_probe": {"ok": True},
                    "bootstrap": {"ok": True},
                    "indexes": {"ok": True},
                    "runtime_warmup": {"ok": True},
                },
            ),
        ):
            app = create_app()
            with TestClient(app) as client:
                response = client.get("/ready")

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["ok"])

    def test_health_endpoint_exposes_heat_state_and_monitoring(self) -> None:
        with (
            mock.patch(
                "ragkb.api.warm_runtime",
                return_value={"ok": True, "cached": False, "steps": [], "errors": [], "timings_ms": {}, "total_ms": 0.0},
            ),
            mock.patch(
                "ragkb.api.server_status",
                return_value={
                    "status": "ok",
                    "pg_host": "localhost",
                    "pg_port": 5432,
                    "pg_db": "ragkb",
                    "pg_table": "rag_documents",
                    "llm_provider": "openai",
                    "llm_model": "gpt-test",
                    "embedding_provider": "bge_m3",
                    "embedding_model": "bge-m3",
                    "answer_mode": "openai",
                    "auth_enabled": False,
                    "db_probe": {"ok": True},
                    "bootstrap": {"ok": True},
                    "indexes": {"ok": True},
                    "runtime_warmup": {"ok": True},
                    "ready": {"ok": True},
                    "heat_state": {"state": "hot", "is_hot": True, "cache": {"query": {"entry_count": 1}}},
                    "monitoring": {"event_count": 2, "alert_count": 1},
                },
            ),
        ):
            app = create_app()
            with TestClient(app) as client:
                response = client.get("/health")

        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["heat_state"]["state"], "hot")
        self.assertEqual(payload["monitoring"]["event_count"], 2)

    def test_batch_query_endpoint_returns_parallel_results(self) -> None:
        with (
            mock.patch(
                "ragkb.api.warm_runtime",
                return_value={"ok": True, "cached": False, "steps": [], "errors": [], "timings_ms": {}, "total_ms": 0.0},
            ),
            mock.patch(
                "ragkb.api.batch_query_knowledge_async",
                return_value={
                    "count": 2,
                    "completed": 2,
                    "error_count": 0,
                    "max_concurrency": 2,
                    "results": [
                        {
                            "index": 0,
                            "ok": True,
                            "elapsed_ms": 12.4,
                            "request": {"query": "Q1"},
                            "response": {"answer": "A1"},
                            "error": None,
                        },
                        {
                            "index": 1,
                            "ok": True,
                            "elapsed_ms": 9.5,
                            "request": {"query": "Q2"},
                            "response": {"answer": "A2"},
                            "error": None,
                        },
                    ],
                },
            ) as batch_query,
        ):
            app = create_app()
            with TestClient(app) as client:
                headers = {}
                token = _api_token()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
                response = client.post(
                    "/query/batch",
                    json={
                        "max_concurrency": 2,
                        "requests": [
                            {"query": "Q1"},
                            {"query": "Q2", "include_reasoning_steps": True},
                        ],
                    },
                    headers=headers,
                )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["completed"], 2)
        batch_query.assert_called_once()


if __name__ == "__main__":
    unittest.main()
