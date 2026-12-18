from __future__ import annotations

import re
from typing import Any


_CLAIM_SPLIT = re.compile(r"(?<=[.!?。！？])\s+|\n+")
_CITATION = re.compile(r"\[(\d+)]")


def verify_claim_evidence(answer: str, contexts: list[dict[str, Any]]) -> dict[str, Any]:
    """Map answer clauses to numbered retrieval contexts without inferring factual support."""
    source_count = len(contexts)
    claims: list[dict[str, Any]] = []
    for index, raw_clause in enumerate(_CLAIM_SPLIT.split(str(answer or "")), start=1):
        text = raw_clause.strip()
        if not text or text.startswith("Evidence (Top-K):") or text.startswith("|"):
            continue
        refs = [int(value) for value in _CITATION.findall(text)]
        valid_refs = [value for value in refs if 1 <= value <= source_count]
        claims.append(
            {
                "id": f"claim_{index}",
                "text": text,
                "citation_refs": refs,
                "evidence_refs": [f"context_{value}" for value in valid_refs],
                "support_status": "supported" if valid_refs else "uncertain",
            }
        )
    supported = sum(1 for item in claims if item["support_status"] == "supported")
    coverage = supported / len(claims) if claims else 1.0
    invalid_refs = [ref for item in claims for ref in item["citation_refs"] if ref < 1 or ref > source_count]
    return {
        "claims": claims,
        "claim_count": len(claims),
        "supported_claim_count": supported,
        "citation_coverage": round(coverage, 4),
        "unsupported_claim_rate": round(1.0 - coverage, 4),
        "invalid_citation_refs": sorted(set(invalid_refs)),
    }
