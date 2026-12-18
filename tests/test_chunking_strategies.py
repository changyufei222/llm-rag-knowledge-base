from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.ingest.chunking import CHUNKING_STRATEGIES, chunk_document, chunking_strategy_spec  # noqa: E402


class ChunkingStrategyTests(unittest.TestCase):
    def test_strategy_registry_describes_all_supported_modes(self) -> None:
        self.assertEqual(set(CHUNKING_STRATEGIES), {"fixed_char", "sentence_window", "parent_child", "semantic_breakpoint"})
        self.assertTrue(chunking_strategy_spec("parent_child")["requires_embeddings"] is False)
        self.assertTrue(chunking_strategy_spec("semantic_breakpoint")["requires_embeddings"])

    def test_parent_child_keeps_child_retrieval_text_and_parent_context(self) -> None:
        text = "A" * 150 + "B" * 150
        chunks = chunk_document(
            text,
            strategy="parent_child",
            chunk_size=100,
            chunk_overlap=20,
            parent_chunk_size=220,
            parent_chunk_overlap=20,
        )
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(item["strategy"] == "parent_child" for item in chunks))
        self.assertTrue(all(item["parent_content"] for item in chunks))
        self.assertTrue(all(len(item["content"]) <= 100 for item in chunks))

    def test_sentence_window_preserves_neighboring_context(self) -> None:
        chunks = chunk_document(
            "First sentence. Second sentence. Third sentence.",
            strategy="sentence_window",
            chunk_size=18,
            chunk_overlap=0,
            parent_chunk_size=100,
            parent_chunk_overlap=0,
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertIn("Second sentence.", chunks[0]["content"])

    def test_semantic_breakpoint_uses_sentence_embedding_boundaries(self) -> None:
        vectors = [[1.0, 0.0], [0.99, 0.01], [0.0, 1.0]]
        chunks = chunk_document(
            "Alpha topic. Alpha continuation. Beta topic.",
            strategy="semantic_breakpoint",
            chunk_size=200,
            chunk_overlap=0,
            parent_chunk_size=200,
            parent_chunk_overlap=0,
            embed_sentences=lambda _sentences: vectors,
        )
        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0]["strategy"], "semantic_breakpoint")


if __name__ == "__main__":
    unittest.main()
