from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
from ragkb.embeddings import embed_texts
from ragkb.eval.offline_eval import _as_list, _infer_record_type, _keyword_hit_rate
from ragkb.retrieval.filters import parse_filters
from ragkb.retrieval.retriever import classify_query_route


TOKEN_RE = re.compile(r"[A-Za-z0-9_+\-.]+|[\u4e00-\u9fff]")
INTERACTION_REPAIR_PATTERNS = [
    "interaction evidence",
    "interaction-centered",
    "interaction card",
    "interaction identifier",
    "binder-target",
    "target case",
    "matched evidence",
    "blocking-activity",
    "inhibitory status",
    "affinity",
    "target variant",
    "target concept",
]


def _tokenize(text: str) -> list[str]:
    return [token.casefold() for token in TOKEN_RE.findall(str(text or "")) if token.strip()]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_cards(data_root: Path) -> list[dict[str, Any]]:
    cards: list[dict[str, Any]] = []
    for name in ("interaction_cards_v2.jsonl", "protein_cards_v2.jsonl"):
        cards.extend(_load_jsonl(data_root / name))
    return cards


def _expected_route(row: dict[str, Any]) -> str:
    tags = set(_as_list(row.get("tags")))
    if "interaction_card_v2" in tags:
        return "interaction-centered"
    if "protein_card_v2" in tags:
        return "protein-centered"
    return "fallback-generic"


def _oracle_route_from_tags(row: dict[str, Any]) -> dict[str, Any]:
    route = _expected_route(row)
    if route == "interaction-centered":
        return {
            "route": "interaction-centered",
            "query_center": "interaction",
            "record_type": "jsonl",
            "card_type": "interaction_card_v2",
        }
    if route == "protein-centered":
        return {
            "route": "protein-centered",
            "query_center": "protein",
            "record_type": "jsonl",
            "card_type": "protein_card_v2",
        }
    return {"route": "fallback-generic", "query_center": None, "record_type": None, "card_type": None}


def _repair_interaction_intent(question: str, route: dict[str, Any]) -> tuple[dict[str, Any], str]:
    lowered = str(question or "").casefold()
    if any(pattern in lowered for pattern in INTERACTION_REPAIR_PATTERNS):
        repaired = dict(route)
        repaired.update(
            {
                "route": "interaction-centered",
                "query_center": "interaction",
                "record_type": "jsonl",
                "card_type": "interaction_card_v2",
            }
        )
        return repaired, "interaction_intent_pattern"
    return route, ""


def _route_for_row(row: dict[str, Any], settings: Settings, mode: str) -> tuple[dict[str, Any], str]:
    question = str(row.get("question", "")).strip()
    if mode == "oracle":
        return _oracle_route_from_tags(row), "oracle_from_tags"
    filters = parse_filters(_as_list(row.get("filters")))
    record_type = str(row.get("record_type") or _infer_record_type(question, bool(filters)))
    route = classify_query_route(question, settings=settings, record_type=record_type, filters=filters)
    if mode == "repaired":
        return _repair_interaction_intent(question, route)
    return route, ""


def _card_allowed(card: dict[str, Any], route: dict[str, Any]) -> bool:
    card_type = route.get("card_type")
    query_center = route.get("query_center")
    metadata = card.get("metadata", {}) or {}
    if card_type and metadata.get("card_type") != card_type:
        return False
    if query_center and metadata.get("query_center") != query_center:
        return False
    return True


class BM25Index:
    def __init__(self, cards: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.cards = cards
        self.k1 = k1
        self.b = b
        self.doc_freq: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_lengths: list[int] = []
        self.avgdl = 0.0
        self._build()

    def _build(self) -> None:
        for idx, card in enumerate(self.cards):
            text = "\n".join(
                [
                    str(card.get("source", "")),
                    str(card.get("chunk_id", "")),
                    str(card.get("content", "")),
                    json.dumps(card.get("metadata", {}) or {}, ensure_ascii=False, sort_keys=True),
                ]
            )
            counts = Counter(_tokenize(text))
            self.doc_lengths.append(sum(counts.values()))
            self.doc_freq.update(counts.keys())
            for token, tf in counts.items():
                self.postings[token].append((idx, tf))
        self.avgdl = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0

    def scores(self, query: str, allowed_indices: set[int]) -> dict[int, float]:
        query_counts = Counter(_tokenize(query))
        scores: dict[int, float] = defaultdict(float)
        corpus_size = max(1, len(self.cards))
        for term, qf in query_counts.items():
            df = self.doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (corpus_size - df + 0.5) / (df + 0.5))
            for idx, tf in self.postings.get(term, []):
                if idx not in allowed_indices:
                    continue
                doc_len = self.doc_lengths[idx]
                denom = tf + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1e-9))
                scores[idx] += qf * idf * (tf * (self.k1 + 1)) / denom
        return dict(scores)


def _normalize_scores(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    values = list(scores.values())
    lo = min(values)
    hi = max(values)
    if math.isclose(lo, hi):
        return {idx: 1.0 for idx in scores}
    return {idx: (score - lo) / (hi - lo) for idx, score in scores.items()}


def _cosine(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return -1.0
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(a) * float(a) for a in left))
    right_norm = math.sqrt(sum(float(b) * float(b) for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return -1.0
    return dot / (left_norm * right_norm)


def _embed_cards(cards: list[dict[str, Any]], settings: Settings, cache_path: Path | None) -> list[list[float]]:
    if cache_path and cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        if payload.get("card_count") == len(cards) and payload.get("embedding_model") == settings.resolved_embedding_model():
            return payload["vectors"]
    texts = [str(card.get("content", "")) for card in cards]
    vectors = embed_texts(texts, settings)
    if cache_path:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(
                {
                    "card_count": len(cards),
                    "embedding_model": settings.resolved_embedding_model(),
                    "vectors": vectors,
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    return vectors


def _top_indices(scores: dict[int, float], top_k: int) -> list[int]:
    return [idx for idx, _score in sorted(scores.items(), key=lambda item: item[1], reverse=True)[:top_k]]


def _evaluate_row(
    *,
    row_id: int,
    row: dict[str, Any],
    variant: str,
    route_mode: str,
    route: dict[str, Any],
    repair_reason: str,
    cards: list[dict[str, Any]],
    indices: list[int],
    score_by_idx: dict[int, float],
    latency_ms: float,
) -> dict[str, Any]:
    contexts = [cards[idx] for idx in indices]
    source_text = "\n".join(str(card.get("source", "")) for card in contexts)
    chunk_text = "\n".join(" | ".join([str(card.get("source", "")), str(card.get("chunk_id", ""))]) for card in contexts)
    expected_route = _expected_route(row)
    predicted_route = str(route.get("route") or "")
    top = contexts[0] if contexts else {}
    top_idx = indices[0] if indices else None
    return {
        "id": row_id,
        "variant": variant,
        "route_mode": route_mode,
        "expected_route": expected_route,
        "predicted_route": predicted_route,
        "route_correct": expected_route == predicted_route,
        "repair_reason": repair_reason,
        "source_hit_rate": _keyword_hit_rate(source_text, _as_list(row.get("expected_source_contains"))),
        "chunk_hit_rate": _keyword_hit_rate(chunk_text, _as_list(row.get("expected_chunk_contains"))),
        "context_count": len(contexts),
        "top_score": round(float(score_by_idx.get(top_idx, 0.0)), 4) if top_idx is not None else None,
        "top_source": top.get("source"),
        "top_chunk": top.get("chunk_id"),
        "latency_ms": round(latency_ms, 2),
        "question": str(row.get("question", "")),
        "chunks": [str(card.get("chunk_id", "")) for card in contexts],
    }


def _summarize(details: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in details:
        grouped[(str(row["route_mode"]), str(row["variant"]))].append(row)
    rows: list[dict[str, Any]] = []
    for (route_mode, variant), items in grouped.items():
        total = len(items)

        def avg(key: str) -> float:
            return round(sum(float(item.get(key) or 0.0) for item in items) / total, 4) if total else 0.0

        rows.append(
            {
                "route_mode": route_mode,
                "variant": variant,
                "samples": total,
                "route_accuracy": avg("route_correct"),
                "avg_source_hit_rate": avg("source_hit_rate"),
                "avg_chunk_hit_rate": avg("chunk_hit_rate"),
                "avg_context_count": avg("context_count"),
                "avg_latency_ms": avg("latency_ms"),
            }
        )
    route_order = {"default": 0, "repaired": 1, "oracle": 2}
    variant_order = {"bm25": 0, "dense": 1, "hybrid": 2}
    return sorted(rows, key=lambda row: (route_order.get(row["route_mode"], 99), variant_order.get(row["variant"], 99)))


def _write_outputs(output_dir: Path, summary: list[dict[str, Any]], details: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "offline_card_retrieval_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "offline_card_retrieval_details.jsonl").open("w", encoding="utf-8") as handle:
        for row in details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if summary:
        with (output_dir / "offline_card_retrieval_summary.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()))
            writer.writeheader()
            writer.writerows(summary)
    lines = ["# FBBP Offline Card Retrieval Ablation", ""]
    if summary:
        keys = list(summary[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("| " + " | ".join("---" for _ in keys) + " |")
        for row in summary:
            lines.append("| " + " | ".join(str(row.get(key, "")) for key in keys) + " |")
    lines.extend(
        [
            "",
            "## Scope",
            "",
            "- Evaluation-side diagnostic over existing `*_cards_v2.jsonl` files.",
            "- Does not read or modify the pgvector index, ingest pipeline, ontology, production retriever, or formal benchmark chain.",
            "- `oracle` route mode fixes the card layer from eval tags; `repaired` mode is a diagnostic interaction-intent control.",
        ]
    )
    (output_dir / "offline_card_retrieval_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ablation(
    *,
    dataset_path: Path,
    data_root: Path,
    output_dir: Path,
    top_k: int,
    max_rows: int | None,
    variants: list[str],
    route_modes: list[str],
    cache_dir: Path | None,
) -> list[dict[str, Any]]:
    settings = Settings()
    rows = _load_jsonl(dataset_path)
    if max_rows is not None:
        rows = rows[:max_rows]
    cards = _load_cards(data_root)
    bm25 = BM25Index(cards)
    card_vectors: list[list[float]] | None = None
    if any(variant in {"dense", "hybrid"} for variant in variants):
        cache_path = (cache_dir / "offline_card_vectors_bge_m3.json") if cache_dir else None
        card_vectors = _embed_cards(cards, settings, cache_path)
    query_vectors = embed_texts([str(row.get("question", "")) for row in rows], settings) if card_vectors is not None else []

    details: list[dict[str, Any]] = []
    for route_mode in route_modes:
        for row_id, row in enumerate(rows, start=1):
            question = str(row.get("question", "")).strip()
            route, repair_reason = _route_for_row(row, settings, route_mode)
            allowed = {idx for idx, card in enumerate(cards) if _card_allowed(card, route)}
            if not allowed:
                allowed = set(range(len(cards)))
            bm25_scores = bm25.scores(question, allowed)
            dense_scores: dict[int, float] = {}
            if card_vectors is not None:
                query_vector = query_vectors[row_id - 1]
                dense_scores = {idx: _cosine(query_vector, card_vectors[idx]) for idx in allowed}
            for variant in variants:
                started = time.perf_counter()
                if variant == "bm25":
                    score_by_idx = bm25_scores
                elif variant == "dense":
                    score_by_idx = dense_scores
                elif variant == "hybrid":
                    bm25_norm = _normalize_scores(bm25_scores)
                    dense_norm = _normalize_scores(dense_scores)
                    score_by_idx = {
                        idx: 0.35 * bm25_norm.get(idx, 0.0) + 0.65 * dense_norm.get(idx, 0.0)
                        for idx in allowed
                    }
                else:
                    raise ValueError(f"Unsupported variant: {variant}")
                indices = _top_indices(score_by_idx, top_k)
                latency_ms = (time.perf_counter() - started) * 1000
                details.append(
                    _evaluate_row(
                        row_id=row_id,
                        row=row,
                        variant=variant,
                        route_mode=route_mode,
                        route=route,
                        repair_reason=repair_reason,
                        cards=cards,
                        indices=indices,
                        score_by_idx=score_by_idx,
                        latency_ms=latency_ms,
                    )
                )
    summary = _summarize(details)
    _write_outputs(output_dir, summary, details)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run offline FBBP card retrieval ablation without pgvector access.")
    parser.add_argument("--dataset", default="data/eval_packs/semantic_abstract_eval_pack.jsonl")
    parser.add_argument("--data-root", default="data/schema_tables_rag_ready")
    parser.add_argument("--output-dir", default="reports/retrieval_ablation/offline_card_latest")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--variants", nargs="+", default=["bm25", "dense", "hybrid"], choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--route-modes", nargs="+", default=["default", "repaired", "oracle"], choices=["default", "repaired", "oracle"])
    parser.add_argument("--cache-dir", default="reports/retrieval_ablation/offline_card_cache")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = REPO_ROOT / dataset_path
    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = REPO_ROOT / data_root
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir
    cache_dir = Path(args.cache_dir) if args.cache_dir else None
    if cache_dir and not cache_dir.is_absolute():
        cache_dir = REPO_ROOT / cache_dir

    summary = run_ablation(
        dataset_path=dataset_path,
        data_root=data_root,
        output_dir=output_dir,
        top_k=args.top_k,
        max_rows=args.max_rows,
        variants=args.variants,
        route_modes=args.route_modes,
        cache_dir=cache_dir,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved offline card retrieval ablation outputs to {output_dir}")


if __name__ == "__main__":
    main()
