from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings  # noqa: E402
from ragkb.service import build_evidence_gate_response, evaluate_pre_generation_evidence  # noqa: E402


class ServiceEvidenceGateTests(unittest.TestCase):
    def test_empty_contexts_block_generation(self) -> None:
        diagnostics: dict = {}
        result = evaluate_pre_generation_evidence(
            "Find INT-42 evidence",
            contexts=[],
            settings=Settings(evidence_gate_min_rerank_score=0.1),
            diagnostics=diagnostics,
        )
        self.assertFalse(result["passed"])
        self.assertEqual(result["action"], "query_rewrite")
        self.assertIn("no_evidence", build_evidence_gate_response(result))

    def test_matching_identifier_and_score_pass(self) -> None:
        diagnostics: dict = {}
        result = evaluate_pre_generation_evidence(
            "Find INT-42 evidence",
            contexts=[{"content": "Interaction INT-42", "metadata": {}, "rerank_score": 0.9}],
            settings=Settings(evidence_gate_min_rerank_score=0.1),
            diagnostics=diagnostics,
        )
        self.assertTrue(result["passed"])
        self.assertEqual(diagnostics["pre_generation_evidence_gate"]["entity_match_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
