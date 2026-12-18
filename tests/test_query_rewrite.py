from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.retrieval.query_rewrite import primary_retrieval_query, rewrite_query  # noqa: E402
from ragkb.config import Settings  # noqa: E402
from ragkb.retrieval.retriever import retrieve_rewritten_queries  # noqa: E402


class QueryRewriteTests(unittest.TestCase):
    def test_multi_query_retrieval_fuses_views_before_one_rerank(self) -> None:
        settings = Settings()
        settings.reranker_enabled = True
        rows_a = [{"source": "a", "chunk_id": "1", "content": "A", "score": 0.8}]
        rows_b = [{"source": "b", "chunk_id": "2", "content": "B", "score": 0.7}]
        with (
            mock.patch("ragkb.retrieval.retriever.retrieve", side_effect=[rows_a, rows_b]) as retrieve_mock,
            mock.patch("ragkb.retrieval.retriever.rerank_results", side_effect=lambda _q, rows, _s: rows) as rerank_mock,
        ):
            results = retrieve_rewritten_queries(["protein affinity", "binding evidence"], 2, settings)
        self.assertEqual([row["chunk_id"] for row in results], ["1", "2"])
        self.assertEqual(retrieve_mock.call_count, 2)
        rerank_mock.assert_called_once()

    def test_single_rewrite_preserves_domain_identifier(self) -> None:
        result = rewrite_query("  Find affinity for int-42  ", mode="single_rewrite")
        self.assertIn("INT-42", primary_retrieval_query(result))
        self.assertIn("binding affinity", primary_retrieval_query(result))

    def test_multi_query_retains_original_and_identifier_view(self) -> None:
        result = rewrite_query("PROT-7 bind evidence", mode="multi_query")
        self.assertGreaterEqual(len(result["rewritten_queries"]), 2)
        self.assertIn("PROT-7", result["rewritten_queries"])

    def test_off_mode_does_not_transform_query(self) -> None:
        result = rewrite_query("unchanged", mode="off")
        self.assertEqual(result["rewritten_queries"], ["unchanged"])


if __name__ == "__main__":
    unittest.main()
