from __future__ import annotations

from typing import Any


RETRIEVAL_STRATEGIES = {
    "dense": {"sources": ("dense_bge_m3",), "fusion": "none"},
    "ilike": {"sources": ("ilike_lexical",), "fusion": "none"},
    "fts": {"sources": ("postgres_fts",), "fusion": "none"},
    "bm25": {"sources": ("paradedb_bm25",), "fusion": "none"},
    "weighted_hybrid": {"sources": ("dense_bge_m3", "lexical"), "fusion": "weighted"},
    "rrf_hybrid": {"sources": ("dense_bge_m3", "lexical"), "fusion": "rrf"},
    "rrf_bm25_hybrid": {"sources": ("dense_bge_m3", "paradedb_bm25"), "fusion": "rrf"},
}


def retrieval_strategy_spec(name: str) -> dict[str, Any]:
    normalized = str(name or "weighted_hybrid").strip().lower()
    if normalized not in RETRIEVAL_STRATEGIES:
        raise ValueError(f"Unsupported retrieval strategy: {name}")
    return dict(RETRIEVAL_STRATEGIES[normalized])


def result_key(result: dict[str, Any]) -> tuple[str, str]:
    return (str(result.get("source") or ""), str(result.get("chunk_id") or ""))


def reciprocal_rank_fusion(ranked_lists: dict[str, list[dict[str, Any]]], *, k: int = 60) -> list[dict[str, Any]]:
    """Fuse ranked result lists and retain source rank diagnostics."""
    if k < 1:
        raise ValueError("k must be positive")
    merged: dict[tuple[str, str], dict[str, Any]] = {}
    for strategy, results in ranked_lists.items():
        for rank, result in enumerate(results, start=1):
            key = result_key(result)
            item = merged.setdefault(key, {**result, "retrieval_sources": [], "rrf_score": 0.0})
            item["rrf_score"] = float(item["rrf_score"]) + 1.0 / (k + rank)
            item["retrieval_sources"].append({"strategy": strategy, "rank": rank, "score": result.get("score")})
    return sorted(merged.values(), key=lambda item: float(item["rrf_score"]), reverse=True)
