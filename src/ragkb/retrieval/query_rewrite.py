from __future__ import annotations

import re
from typing import Any


_WHITESPACE = re.compile(r"\s+")
_IDENTIFIER = re.compile(r"\b(?:INT|PROT|TBP)-\d+\b", re.IGNORECASE)
_RELATION_REWRITES = {
    "bind": "binding interaction affinity evidence",
    "affinity": "binding affinity interaction evidence",
    "structure": "structural method resolution PDB evidence",
}


def rewrite_query(query: str, *, mode: str = "single_rewrite") -> dict[str, Any]:
    """Produce deterministic, auditable retrieval queries without changing user intent."""
    original = str(query or "")
    normalized = _WHITESPACE.sub(" ", original).strip()
    selected_mode = str(mode or "off").strip().lower()
    if selected_mode == "off":
        return {"original_query": original, "rewritten_queries": [original], "mode": "off", "reason": "disabled"}
    if selected_mode not in {"single_rewrite", "multi_query", "query_decomposition"}:
        raise ValueError(f"Unsupported query rewrite mode: {mode}")

    lowered = normalized.casefold()
    expansions = [phrase for trigger, phrase in _RELATION_REWRITES.items() if trigger in lowered]
    identifiers = [item.upper() for item in _IDENTIFIER.findall(normalized)]
    canonical = normalized
    if expansions:
        canonical = f"{canonical} {' '.join(expansions)}"
    if identifiers:
        canonical = f"{' '.join(dict.fromkeys(identifiers))} {canonical}"
    canonical = _WHITESPACE.sub(" ", canonical).strip()

    if selected_mode == "single_rewrite":
        queries = [canonical]
    elif selected_mode == "multi_query":
        queries = list(dict.fromkeys([canonical, normalized, " ".join(identifiers)]))
        queries = [item for item in queries if item]
    else:
        entity_query = " ".join(identifiers) or normalized
        relation_query = " ".join(expansions) or normalized
        queries = list(dict.fromkeys([entity_query, relation_query, canonical]))
    return {
        "original_query": original,
        "rewritten_queries": queries,
        "mode": selected_mode,
        "reason": "identifier preservation and relation-term normalization",
    }


def primary_retrieval_query(rewrite: dict[str, Any]) -> str:
    queries = list(rewrite.get("rewritten_queries") or [])
    return str(queries[0]) if queries else str(rewrite.get("original_query") or "")
