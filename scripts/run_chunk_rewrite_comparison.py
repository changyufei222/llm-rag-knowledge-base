from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any

SRC_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.ingest.chunking import chunk_document
from ragkb.retrieval.query_rewrite import rewrite_query


SAMPLE_TEXT = (
    "INT-42 binds PROT-7 with measurable affinity. The interaction card records the target variant and assay method. "
    "A structural PDB record provides an independent source. The final evidence keeps source and chunk provenance."
)
SAMPLE_QUERIES = ["What is the binding evidence for INT-42?", "PROT-7 structure and affinity", "interaction method for INT-42"]


def _stub_embed(sentences: list[str]) -> list[list[float]]:
    return [[float(sum(ord(char) for char in sentence) % 97 + 1), float(len(sentence) + 1)] for sentence in sentences]


def run_comparison(text: str = SAMPLE_TEXT, queries: list[str] | None = None) -> dict[str, Any]:
    chunk_rows: dict[str, Any] = {}
    for strategy in ("fixed_char", "sentence_window", "parent_child", "semantic_breakpoint"):
        chunks = chunk_document(text, strategy=strategy, chunk_size=96, chunk_overlap=16, parent_chunk_size=220, parent_chunk_overlap=24, embed_sentences=_stub_embed)
        lengths = [len(str(item.get("content") or "")) for item in chunks]
        chunk_rows[strategy] = {
            "chunk_count": len(chunks),
            "mean_chunk_chars": round(statistics.mean(lengths), 3) if lengths else 0.0,
            "max_chunk_chars": max(lengths) if lengths else 0,
            "parent_context_items": sum("parent_content" in item for item in chunks),
            "requires_embeddings": strategy == "semantic_breakpoint",
        }
    rewrite_rows = []
    for query in queries or SAMPLE_QUERIES:
        for mode in ("single_rewrite", "multi_query", "query_decomposition"):
            result = rewrite_query(query, mode=mode)
            rewrite_rows.append({"query": query, "mode": mode, "query_count": len(result["rewritten_queries"]), "rewritten_queries": result["rewritten_queries"], "reason": result["reason"]})
    return {
        "chunking": chunk_rows,
        "query_rewrite": rewrite_rows,
        "evaluation_scope": "offline structural comparison; retrieval quality uses the existing formal BM25/RRF evaluation runner",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare chunking and query rewrite registries")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = run_comparison()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(args.output), "chunking_strategies": list(payload["chunking"]), "rewrite_rows": len(payload["query_rewrite"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
