from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


@dataclass(frozen=True)
class EvidenceGatePolicy:
    min_evidence_items: int = 1
    min_rerank_score: float = 0.0
    min_score_margin: float = 0.0
    min_entity_match_rate: float = 0.0
    min_required_field_coverage: float = 1.0


def evaluate_query_evidence_gate(
    query: str,
    contexts: list[dict[str, Any]],
    *,
    policy: EvidenceGatePolicy,
) -> dict[str, Any]:
    raw_identifiers = set(re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{2,}\b", query))
    domain_identifiers = {
        item.casefold()
        for item in raw_identifiers
        if any(char.isdigit() for char in item) or item.isupper()
    }
    if not domain_identifiers:
        entity_match_rate = 1.0
    else:
        matched = 0
        rendered_contexts = [
            " ".join((str(item.get("content", "")), str(item.get("metadata", {})))).casefold()
            for item in contexts
        ]
        for identifier in domain_identifiers:
            if any(identifier in context for context in rendered_contexts):
                matched += 1
        entity_match_rate = matched / len(domain_identifiers)
    result = evaluate_evidence_gate(contexts, policy=policy, entity_match_rate=entity_match_rate)
    return {**result, "entity_match_rate": round(entity_match_rate, 4), "identifier_count": len(domain_identifiers)}


def evaluate_evidence_gate(
    contexts: list[dict[str, Any]],
    *,
    policy: EvidenceGatePolicy = EvidenceGatePolicy(),
    entity_match_rate: float = 1.0,
    required_field_coverage: float = 1.0,
) -> dict[str, Any]:
    """Apply deterministic pre-generation evidence checks in policy order."""
    if len(contexts) < policy.min_evidence_items:
        return {"passed": False, "reason": "no_evidence", "action": "query_rewrite"}
    if entity_match_rate < policy.min_entity_match_rate:
        return {"passed": False, "reason": "entity_mismatch", "action": "structured_filter"}
    if required_field_coverage < policy.min_required_field_coverage:
        return {"passed": False, "reason": "missing_required_fields", "action": "clarify"}
    top_score = float(contexts[0].get("rerank_score", contexts[0].get("score", 0.0)) or 0.0)
    if top_score < policy.min_rerank_score:
        return {"passed": False, "reason": "low_rerank_score", "action": "strategy_switch", "top_score": top_score}
    second_score = float(contexts[1].get("rerank_score", contexts[1].get("score", 0.0)) or 0.0) if len(contexts) > 1 else 0.0
    margin = top_score - second_score
    if len(contexts) > 1 and margin < policy.min_score_margin:
        return {"passed": False, "reason": "low_score_margin", "action": "public_validation", "score_margin": margin}
    return {"passed": True, "reason": None, "action": "answer", "top_score": top_score, "score_margin": margin}
