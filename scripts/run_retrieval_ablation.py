from __future__ import annotations

import argparse
import csv
import json
import math
import socket
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.answer.generator import REFUSAL_ANSWER, build_answer
from ragkb.config import Settings
from ragkb.eval.offline_eval import (
    _as_list,
    _char_f1,
    _context_source_text,
    _infer_record_type,
    _keyword_hit_rate,
    _load_jsonl,
)
from ragkb.retrieval.filters import Filter, parse_filters
from ragkb.retrieval.retriever import (
    _ROUTE_PROTOTYPES,
    _candidate_routes,
    _combine_filters,
    _route_entity_filters,
    retrieve,
)
import ragkb.storage.pgvector_store as pg_store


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


def _metadata_matches(metadata: dict[str, Any], flt: Filter) -> bool:
    value = metadata.get(flt.field)
    if value is None:
        return False
    text = str(value)
    if flt.op == "=":
        return text == str(flt.value)
    if flt.op == "!=":
        return text != str(flt.value)
    if flt.op == "~":
        return str(flt.value).casefold() in text.casefold()
    if flt.op in {">", ">=", "<", "<="}:
        try:
            left = float(text)
            right = float(flt.value)
        except Exception:
            return False
        if flt.op == ">":
            return left > right
        if flt.op == ">=":
            return left >= right
        if flt.op == "<":
            return left < right
        return left <= right
    return False


def _record_matches(record: dict[str, Any], record_type: str | None, filters: list[Filter]) -> bool:
    metadata = record.get("metadata", {}) or {}
    if record_type:
        stored_type = str(metadata.get("record_type", "")).lower()
        if record_type == "doc":
            if stored_type not in {"docx", "pdf", "text"}:
                return False
        elif stored_type != record_type:
            return False
    return all(_metadata_matches(metadata, flt) for flt in filters)


class BM25Index:
    def __init__(self, records: list[dict[str, Any]], k1: float = 1.5, b: float = 0.75) -> None:
        self.records = records
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_lengths: list[int] = []
        self.doc_freq: Counter[str] = Counter()
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.record_type_index: dict[str, set[int]] = defaultdict(set)
        self.field_value_index: dict[tuple[str, str], set[int]] = defaultdict(set)
        self.direct_value_index: dict[tuple[str, str], set[int]] = defaultdict(set)
        self.avgdl = 0.0
        self._build()

    def _build(self) -> None:
        lengths: list[int] = []
        for record in self.records:
            metadata = record.get("metadata", {}) or {}
            text = "\n".join(
                [
                    str(record.get("source", "")),
                    str(record.get("chunk_id", "")),
                    str(record.get("content", "")),
                    json.dumps(metadata, ensure_ascii=False, sort_keys=True),
                ]
            )
            tokens = _tokenize(text)
            counts = Counter(tokens)
            idx = len(self.doc_tokens)
            self.doc_tokens.append(tokens)
            lengths.append(len(tokens))
            self.doc_lengths.append(len(tokens))
            self.doc_freq.update(counts.keys())
            for token, tf in counts.items():
                self.postings[token].append((idx, tf))
            record_type = str(metadata.get("record_type", "")).lower()
            if record_type:
                self.record_type_index[record_type].add(idx)
            for field, value in metadata.items():
                rendered = str(value)
                if rendered and rendered != "None":
                    self.field_value_index[(str(field), rendered)].add(idx)
            for field in ("source", "chunk_id"):
                rendered = str(record.get(field, ""))
                if rendered:
                    self.direct_value_index[(field, rendered)].add(idx)
        self.avgdl = sum(lengths) / len(lengths) if lengths else 0.0

    def _candidate_indices(self, record_type: str | None, filters: list[Filter]) -> set[int]:
        candidates: set[int] | None = None

        def narrow(values: set[int]) -> None:
            nonlocal candidates
            candidates = set(values) if candidates is None else candidates & values

        if record_type:
            if record_type == "doc":
                doc_candidates: set[int] = set()
                for stored_type in ("docx", "pdf", "text"):
                    doc_candidates.update(self.record_type_index.get(stored_type, set()))
                narrow(doc_candidates)
            else:
                narrow(self.record_type_index.get(str(record_type).lower(), set()))

        residual_filters: list[Filter] = []
        for flt in filters:
            if flt.op == "=":
                if flt.field in {"source", "chunk_id"}:
                    narrow(self.direct_value_index.get((flt.field, str(flt.value)), set()))
                else:
                    narrow(self.field_value_index.get((flt.field, str(flt.value)), set()))
            else:
                residual_filters.append(flt)

        if candidates is None:
            candidates = set(range(len(self.records)))
        if residual_filters:
            candidates = {idx for idx in candidates if _record_matches(self.records[idx], None, residual_filters)}
        return candidates

    def search(
        self,
        query: str,
        *,
        top_k: int,
        record_type: str | None,
        filters: list[Filter],
    ) -> list[dict[str, Any]]:
        query_terms = _tokenize(query)
        if not query_terms:
            return []
        query_counts = Counter(query_terms)
        corpus_size = max(1, len(self.records))
        candidates = self._candidate_indices(record_type, filters)
        scores_by_idx: dict[int, float] = defaultdict(float)

        for term, qf in query_counts.items():
            df = self.doc_freq.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (corpus_size - df + 0.5) / (df + 0.5))
            for idx, tf in self.postings.get(term, []):
                if idx not in candidates:
                    continue
                doc_len = self.doc_lengths[idx]
                denom = tf + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1e-9))
                scores_by_idx[idx] += qf * idf * (tf * (self.k1 + 1)) / denom

        scores = sorted(((score, idx) for idx, score in scores_by_idx.items() if score > 0), reverse=True)
        results: list[dict[str, Any]] = []
        for score, idx in scores[:top_k]:
            record = dict(self.records[idx])
            record["score"] = round(float(score), 4)
            results.append(record)
        return results


def _bm25_retrieve(
    *,
    index: BM25Index,
    query: str,
    top_k: int,
    settings: Settings,
    record_type: str | None,
    filters: list[Filter],
    route_info: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    del settings
    route_name = str((route_info or {}).get("route") or "")
    if route_name in _ROUTE_PROTOTYPES:
        candidate_routes = [route_name]
    else:
        lowered = query.lower()
        if record_type in {"doc", "docx", "pdf", "text"}:
            primary_route = "doc"
        elif re.search(r"\bINT-\d+\b", query, flags=re.IGNORECASE) or "interaction" in lowered:
            primary_route = "interaction-centered"
        elif re.search(r"\bPROT-\d+\b", query, flags=re.IGNORECASE) or "protein" in lowered:
            primary_route = "protein-centered"
        else:
            primary_route = "fallback-generic"
        candidate_routes = _candidate_routes(primary_route, query, record_type)
    results: list[dict[str, Any]] = []

    for candidate_route in candidate_routes:
        candidate = _ROUTE_PROTOTYPES[candidate_route]
        effective_record_type = candidate["record_type"] or record_type
        route_filters: list[Filter] = []
        if candidate["query_center"] is not None:
            route_filters.append(Filter(field="query_center", op="=", value=str(candidate["query_center"])))
        if candidate["card_type"] is not None:
            route_filters.append(Filter(field="card_type", op="=", value=str(candidate["card_type"])))
        effective_filters = _combine_filters(
            filters,
            route_filters + _route_entity_filters(candidate_route, query),
        )
        results.extend(
            index.search(
                query,
                top_k=top_k,
                record_type=effective_record_type,
                filters=effective_filters,
            )
        )

    if not results:
        results = index.search(query, top_k=top_k, record_type=record_type, filters=filters)

    deduped: dict[tuple[str, str], dict[str, Any]] = {}
    for result in results:
        key = (str(result.get("source", "")), str(result.get("chunk_id", "")))
        if key not in deduped or float(result.get("score", 0.0) or 0.0) > float(deduped[key].get("score", 0.0) or 0.0):
            deduped[key] = result
    return sorted(deduped.values(), key=lambda item: float(item.get("score", 0.0) or 0.0), reverse=True)[:top_k]


def _oracle_route_from_tags(row: dict[str, Any], record_type: str | None) -> dict[str, Any] | None:
    tags = set(_as_list(row.get("tags")))
    if "interaction_card_v2" in tags:
        return {
            "route": "interaction-centered",
            "query_center": "interaction",
            "record_type": "jsonl",
            "card_type": "interaction_card_v2",
        }
    if "protein_card_v2" in tags:
        return {
            "route": "protein-centered",
            "query_center": "protein",
            "record_type": "jsonl",
            "card_type": "protein_card_v2",
        }
    return None


def _repair_interaction_intent(query: str, route_info: dict[str, Any] | None) -> dict[str, Any] | None:
    lowered = str(query or "").casefold()
    if any(pattern in lowered for pattern in INTERACTION_REPAIR_PATTERNS):
        return {
            "route": "interaction-centered",
            "query_center": "interaction",
            "record_type": "jsonl",
            "card_type": "interaction_card_v2",
        }
    return route_info


class _PersistentConnectionContext:
    def __init__(self, owner: "_PersistentPgConnector") -> None:
        self.owner = owner

    def __enter__(self):
        return self.owner.connection()

    def __exit__(self, exc_type, exc, tb) -> bool:
        conn = self.owner.connection()
        if exc_type is None:
            try:
                conn.commit()
            except Exception:
                pass
        else:
            try:
                conn.rollback()
            except Exception:
                pass
        return False


class _PersistentPgConnector:
    def __init__(self, original_connect) -> None:
        self.original_connect = original_connect
        self._conn = None

    def connection(self):
        if self._conn is None or getattr(self._conn, "closed", False):
            # original_connect returns a psycopg connection; we keep it open
            # across rows to avoid flaky Windows->WSL localhost reconnects.
            self._conn = self.original_connect(Settings())
        return self._conn

    def __call__(self, settings: Settings):
        if self._conn is None or getattr(self._conn, "closed", False):
            self._conn = self.original_connect(settings)
        return _PersistentConnectionContext(self)

    def close(self) -> None:
        if self._conn is not None and not getattr(self._conn, "closed", False):
            self._conn.close()


def _load_pg_records(settings: Settings) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with pg_store._connect(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
SELECT source, chunk_id, content, metadata
FROM {settings.pg_table}
ORDER BY id ASC;
"""
            )
            for source, chunk_id, content, metadata in cur.fetchall():
                records.append(
                    {
                        "source": source,
                        "chunk_id": chunk_id,
                        "content": content,
                        "metadata": metadata or {},
                    }
                )
    return records


def _probe_tcp(host: str, port: int, timeout: float = 3.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _write_environment_status(output_dir: Path, status: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "run_environment_status.json").write_text(
        json.dumps(status, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = ["# Retrieval Ablation Runtime Status", ""]
    for key, value in status.items():
        if key == "error":
            continue
        lines.append(f"- `{key}`: `{value}`")
    if status.get("error"):
        lines.extend(["", "## Error", "", "```text", str(status["error"]), "```"])
    (output_dir / "run_environment_status.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _preflight_index(settings: Settings) -> dict[str, Any]:
    status: dict[str, Any] = {
        "pg_host": settings.pg_host,
        "pg_port": settings.pg_port,
        "pg_db": settings.pg_db,
        "pg_user": settings.pg_user,
        "pg_table": settings.pg_table,
        "tcp_reachable": _probe_tcp(settings.pg_host, settings.pg_port),
        "db_connectable": False,
        "table_rows": None,
    }
    if not status["tcp_reachable"]:
        status["error"] = f"TCP connection to {settings.pg_host}:{settings.pg_port} failed before DB login."
        return status
    try:
        with pg_store._connect(settings) as conn:
            with conn.cursor() as cur:
                cur.execute(f"SELECT count(*) FROM {settings.pg_table};")
                status["table_rows"] = int(cur.fetchone()[0])
                status["db_connectable"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def _variant_settings(base: Settings, variant: str, retrieval_profile: str | None = None) -> Settings:
    settings = replace(base)
    settings.answer_mode = "extractive"
    settings.evidence_mode = "none"
    if retrieval_profile:
        settings.retrieval_profile = retrieval_profile
    if variant == "dense":
        settings.retrieval_mode = "semantic"
        settings.reranker_enabled = False
    elif variant == "keyword":
        settings.retrieval_mode = "keyword"
        settings.reranker_enabled = False
    elif variant == "hybrid":
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = False
    elif variant == "hybrid_rerank":
        settings.retrieval_mode = "hybrid"
        settings.reranker_enabled = True
    else:
        raise ValueError(f"Unknown retrieval variant: {variant}")
    return settings


def _evaluate_contexts(
    *,
    row_id: int,
    row: dict[str, Any],
    variant: str,
    contexts: list[dict[str, Any]],
    settings: Settings,
    latency_ms: float,
) -> dict[str, Any]:
    question = str(row.get("question", "")).strip()
    answer = build_answer(question, contexts, settings)
    source_texts = [_context_source_text(context) for context in contexts]
    chunk_texts = [
        " | ".join(str(part) for part in [context.get("source", ""), context.get("chunk_id", "")] if part)
        for context in contexts
    ]
    top_score = contexts[0].get("score") if contexts else None
    return {
        "id": row_id,
        "variant": variant,
        "question": question,
        "record_type": str(row.get("record_type") or _infer_record_type(question, bool(row.get("filters")))),
        "tags": ", ".join(_as_list(row.get("tags"))),
        "answer_found": answer != REFUSAL_ANSWER,
        "context_count": len(contexts),
        "top_score": round(float(top_score), 4) if top_score is not None else None,
        "latency_ms": round(latency_ms, 2),
        "gt_char_f1": _char_f1(answer, str(row.get("ground_truth", "")).strip()),
        "answer_keyword_hit_rate": _keyword_hit_rate(answer, _as_list(row.get("expected_answer_contains"))),
        "source_hit_rate": _keyword_hit_rate("\n".join(source_texts), _as_list(row.get("expected_source_contains"))),
        "chunk_hit_rate": _keyword_hit_rate("\n".join(chunk_texts), _as_list(row.get("expected_chunk_contains"))),
        "answer_preview": re.sub(r"\s+", " ", answer).strip()[:180],
        "sources": source_texts,
        "chunks": chunk_texts,
        "retrieval_profile": str(getattr(settings, "retrieval_profile", "baseline_v1")),
    }


def _summarize(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_variant: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        by_variant[str(row["variant"])].append(row)

    summary_rows: list[dict[str, Any]] = []
    for variant, rows in by_variant.items():
        total = len(rows)

        def avg(key: str) -> float | None:
            values = [float(row[key]) for row in rows if row.get(key) is not None]
            return round(sum(values) / len(values), 4) if values else None

        summary_rows.append(
            {
                "variant": variant,
                "retrieval_profile": ", ".join(sorted({str(row.get("retrieval_profile", "baseline_v1")) for row in rows})),
                "samples": total,
                "answer_rate": round(sum(1 for row in rows if row.get("answer_found")) / total, 4) if total else 0.0,
                "avg_source_hit_rate": avg("source_hit_rate"),
                "avg_answer_keyword_hit_rate": avg("answer_keyword_hit_rate"),
                "avg_chunk_hit_rate": avg("chunk_hit_rate"),
                "avg_gt_char_f1": avg("gt_char_f1"),
                "avg_context_count": avg("context_count"),
                "avg_top_score": avg("top_score"),
                "avg_latency_ms": avg("latency_ms"),
            }
        )
    order = {"bm25": 0, "dense": 1, "keyword": 2, "hybrid": 3, "hybrid_rerank": 4}
    return sorted(summary_rows, key=lambda row: order.get(str(row["variant"]), 99))


def _write_outputs(output_dir: Path, summary_rows: list[dict[str, Any]], details: list[dict[str, Any]]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "retrieval_ablation_summary.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "retrieval_ablation_details.jsonl").open("w", encoding="utf-8") as f:
        for row in details:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    fieldnames = list(summary_rows[0].keys()) if summary_rows else []
    with (output_dir / "retrieval_ablation_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    lines = ["# FBBP Retrieval Ablation Summary", ""]
    if summary_rows:
        lines.append("| " + " | ".join(fieldnames) + " |")
        lines.append("| " + " | ".join("---" for _ in fieldnames) + " |")
        for row in summary_rows:
            lines.append("| " + " | ".join(str(row.get(key, "")) for key in fieldnames) + " |")
    lines.extend(
        [
            "",
            "## Notes",
            "",
            "- `bm25` is an in-script Okapi BM25 lexical baseline over the same indexed FBBP corpus.",
            "- `dense` uses the existing pgvector semantic retriever with reranking disabled.",
            "- `keyword` uses the existing exact/substring keyword retrieval path.",
            "- `hybrid` merges semantic and keyword candidates with the configured hybrid weights.",
            "- `hybrid_rerank` adds the configured FlagEmbedding reranker on top of hybrid retrieval.",
            "- `retrieval_profile=baseline_v1` preserves the frozen benchmark retriever behavior.",
            "- `retrieval_profile=interaction_hybrid_v2` enables guarded interaction routing and within-layer hybrid ranking.",
        ]
    )
    (output_dir / "retrieval_ablation_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_ablation(
    *,
    dataset_path: Path,
    output_dir: Path,
    top_k: int,
    max_rows: int | None,
    variants: list[str],
    row_retries: int = 3,
    persistent_db_connection: bool = True,
    oracle_route_from_tags: bool = False,
    repair_interaction_intent: bool = False,
    retrieval_profile: str | None = None,
) -> list[dict[str, Any]]:
    base_settings = Settings()
    if retrieval_profile:
        base_settings.retrieval_profile = retrieval_profile
    base_settings.pg_connect_timeout = max(int(base_settings.pg_connect_timeout), 30)
    environment_status = _preflight_index(base_settings)
    _write_environment_status(output_dir, environment_status)
    if not environment_status.get("db_connectable"):
        raise RuntimeError(
            "FBBP pgvector index is not reachable; wrote run_environment_status.md/json "
            f"under {output_dir}."
        )
    rows = _load_jsonl(dataset_path)
    if max_rows is not None:
        rows = rows[:max_rows]

    original_connect = pg_store._connect
    persistent_connector = _PersistentPgConnector(original_connect)
    if persistent_db_connection:
        pg_store._connect = persistent_connector

    try:
        bm25_index: BM25Index | None = None
        if "bm25" in variants:
            print("Loading indexed FBBP corpus for BM25...", flush=True)
            bm25_index = BM25Index(_load_pg_records(base_settings))
            print(f"BM25 corpus records: {len(bm25_index.records)}", flush=True)

        details: list[dict[str, Any]] = []
        for variant in variants:
            print(f"Running variant: {variant}", flush=True)
            settings = base_settings if variant == "bm25" else _variant_settings(base_settings, variant, retrieval_profile)
            settings.answer_mode = "extractive"
            settings.evidence_mode = "none"
            for idx, row in enumerate(rows, start=1):
                question = str(row.get("question", "")).strip()
                filters = parse_filters(_as_list(row.get("filters")))
                record_type = row.get("record_type") or _infer_record_type(question, bool(filters))
                route_info = _oracle_route_from_tags(row, str(record_type)) if oracle_route_from_tags else None
                if repair_interaction_intent:
                    route_info = _repair_interaction_intent(question, route_info)
                row_top_k = int(row.get("top_k", top_k))
                started = time.perf_counter()
                contexts: list[dict[str, Any]] = []
                for attempt in range(max(1, row_retries)):
                    try:
                        if variant == "bm25":
                            assert bm25_index is not None
                            contexts = _bm25_retrieve(
                                index=bm25_index,
                                query=question,
                                top_k=row_top_k,
                                settings=settings,
                                record_type=str(record_type),
                                filters=filters,
                                route_info=route_info,
                            )
                        else:
                            contexts = retrieve(
                                question,
                                top_k=row_top_k,
                                settings=settings,
                                record_type=str(record_type),
                                filters=filters,
                                route_info=route_info,
                            )
                        break
                    except Exception as exc:
                        if attempt + 1 >= max(1, row_retries):
                            raise
                        print(f"Retrying {variant} row {idx} after error: {exc}", flush=True)
                        time.sleep(2 * (attempt + 1))
                latency_ms = (time.perf_counter() - started) * 1000
                details.append(
                    _evaluate_contexts(
                        row_id=idx,
                        row=row,
                        variant=variant,
                        contexts=contexts,
                        settings=settings,
                        latency_ms=latency_ms,
                    )
                )

        summary_rows = _summarize(details)
        _write_outputs(output_dir, summary_rows, details)
        return summary_rows
    finally:
        if persistent_db_connection:
            pg_store._connect = original_connect
            persistent_connector.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run FBBP retrieval ablation over the existing eval pack.")
    parser.add_argument("--dataset", default="data/eval_packs/formal_eval_pack.jsonl")
    parser.add_argument("--output-dir", default="reports/retrieval_ablation/latest")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--row-retries", type=int, default=3)
    parser.add_argument("--no-persistent-db-connection", action="store_true")
    parser.add_argument("--oracle-route-from-tags", action="store_true")
    parser.add_argument("--repair-interaction-intent", action="store_true")
    parser.add_argument(
        "--retrieval-profile",
        choices=["baseline_v1", "interaction_hybrid_v2"],
        default=None,
        help="Retriever behavior profile. Omit to use Settings/RETRIEVAL_PROFILE default.",
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["bm25", "dense", "keyword", "hybrid", "hybrid_rerank"],
        choices=["bm25", "dense", "keyword", "hybrid", "hybrid_rerank"],
    )
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = repo_root / dataset_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir

    summary_rows = run_ablation(
        dataset_path=dataset_path,
        output_dir=output_dir,
        top_k=args.top_k,
        max_rows=args.max_rows,
        variants=args.variants,
        row_retries=args.row_retries,
        persistent_db_connection=not args.no_persistent_db_connection,
        oracle_route_from_tags=args.oracle_route_from_tags,
        repair_interaction_intent=args.repair_interaction_intent,
        retrieval_profile=args.retrieval_profile,
    )
    print(json.dumps(summary_rows, ensure_ascii=False, indent=2))
    print(f"Saved retrieval ablation outputs to {output_dir}")


if __name__ == "__main__":
    main()
