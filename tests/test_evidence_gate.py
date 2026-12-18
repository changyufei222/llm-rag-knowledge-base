from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.quality.evidence_gate import EvidenceGatePolicy, evaluate_evidence_gate  # noqa: E402


class EvidenceGateTests(unittest.TestCase):
    def test_gate_rewrites_when_context_is_empty(self) -> None:
        self.assertEqual(evaluate_evidence_gate([], policy=EvidenceGatePolicy())["action"], "query_rewrite")

    def test_gate_prioritizes_entity_mismatch(self) -> None:
        result = evaluate_evidence_gate([{"score": 0.9}], policy=EvidenceGatePolicy(min_entity_match_rate=1.0), entity_match_rate=0.5)
        self.assertEqual(result["reason"], "entity_mismatch")

    def test_gate_abstention_path_is_triggerable_from_low_scores(self) -> None:
        result = evaluate_evidence_gate([{"rerank_score": 0.2}], policy=EvidenceGatePolicy(min_rerank_score=0.5))
        self.assertEqual(result["action"], "strategy_switch")


if __name__ == "__main__":
    unittest.main()
