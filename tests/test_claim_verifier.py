from __future__ import annotations

import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.quality.claim_verifier import verify_claim_evidence  # noqa: E402


class ClaimVerifierTests(unittest.TestCase):
    def test_maps_each_cited_claim_to_context(self) -> None:
        result = verify_claim_evidence("First fact [1]. Second fact [2].", [{}, {}])
        self.assertEqual(result["citation_coverage"], 1.0)
        self.assertEqual(result["unsupported_claim_rate"], 0.0)

    def test_reports_out_of_range_citation(self) -> None:
        result = verify_claim_evidence("Unsupported reference [3].", [{}])
        self.assertEqual(result["invalid_citation_refs"], [3])
        self.assertEqual(result["citation_coverage"], 0.0)


if __name__ == "__main__":
    unittest.main()
