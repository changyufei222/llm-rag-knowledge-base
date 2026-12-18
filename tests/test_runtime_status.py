from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
from ragkb.runtime_status import bootstrap_status, index_status, readiness_status


class RuntimeStatusTests(unittest.TestCase):
    def test_bootstrap_status_reports_missing_flagembedding_for_bge(self) -> None:
        settings = Settings()
        settings.embedding_provider = "bge_m3"
        settings.reranker_enabled = True
        settings.reranker_provider = "flagembedding"

        with mock.patch("ragkb.runtime_status._module_ready", side_effect=lambda name: name != "FlagEmbedding"):
            status = bootstrap_status(settings)

        self.assertFalse(status["ok"])
        self.assertIn("FlagEmbedding for embedding provider bge_m3", status["missing_requirements"])
        self.assertIn("FlagEmbedding for reranker provider flagembedding", status["missing_requirements"])

    def test_index_status_can_include_plan(self) -> None:
        settings = Settings()
        with (
            mock.patch(
                "ragkb.runtime_status.get_index_status",
                return_value={"ok": True, "tables": [{"table": settings.pg_table, "ann_index_present": True}]},
            ),
            mock.patch("ragkb.runtime_status.embed_texts", return_value=[[0.1, 0.2]]),
            mock.patch(
                "ragkb.runtime_status.explain_search_plan",
                return_value={"ann_index_used": True, "plan_lines": ["Index Scan using rag_documents_embedding_hnsw_idx"]},
            ),
        ):
            status = index_status(settings, include_plan=True)

        self.assertTrue(status["ok"])
        self.assertTrue(status["plan"]["ann_index_used"])

    def test_readiness_status_requires_db_bootstrap_indexes_and_warmup(self) -> None:
        settings = Settings()
        with (
            mock.patch("ragkb.runtime_status.bootstrap_status", return_value={"ok": True}),
            mock.patch("ragkb.runtime_status.index_status", return_value={"ok": True}),
        ):
            ready = readiness_status(
                settings,
                db_probe={"ok": True},
                runtime_warmup={"ok": True, "steps": []},
            )

        self.assertTrue(ready["ok"])


if __name__ == "__main__":
    unittest.main()
