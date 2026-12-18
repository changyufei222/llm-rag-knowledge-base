from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.retrieval.strategies import reciprocal_rank_fusion, retrieval_strategy_spec  # noqa: E402


class RetrievalStrategiesTests(unittest.TestCase):
    def test_rrf_fuses_and_retains_rank_diagnostics(self) -> None:
        fused = reciprocal_rank_fusion(
            {
                "dense_bge_m3": [{"source": "a", "chunk_id": "1", "score": 0.9}, {"source": "a", "chunk_id": "2", "score": 0.8}],
                "ilike_lexical": [{"source": "a", "chunk_id": "2", "score": 1.0}],
            }
        )
        self.assertEqual(fused[0]["chunk_id"], "2")
        self.assertEqual(len(fused[0]["retrieval_sources"]), 2)

    def test_rrf_rejects_invalid_k(self) -> None:
        with self.assertRaises(ValueError):
            reciprocal_rank_fusion({}, k=0)

    def test_registry_rejects_unknown_strategy(self) -> None:
        self.assertEqual(retrieval_strategy_spec("fts")["fusion"], "none")
        with self.assertRaises(ValueError):
            retrieval_strategy_spec("made_up_strategy")


if __name__ == "__main__":
    unittest.main()
