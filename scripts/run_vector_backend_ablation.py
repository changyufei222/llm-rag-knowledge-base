from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
from ragkb.embeddings import embed_texts
from ragkb.retrieval.retriever import retrieve
from ragkb.storage import pgvector_store as pg_store


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _record_text(record: dict[str, Any]) -> str:
    return "\n".join(
        [
            str(record.get("source", "")),
            str(record.get("chunk_id", "")),
            str(record.get("content", "")),
            json.dumps(record.get("metadata") or {}, ensure_ascii=False, sort_keys=True),
        ]
    )


def _load_source_records(source_jsonl: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in source_jsonl:
        records.extend(_load_jsonl(path))
    return records


def _prepare_records_with_embeddings(records: list[dict[str, Any]], settings: Settings) -> list[dict[str, Any]]:
    texts = [_record_text(record) for record in records]
    vectors = embed_texts(texts, settings)
    prepared: list[dict[str, Any]] = []
    for idx, record in enumerate(records):
        item = dict(record)
        item["embedding"] = vectors[idx]
        prepared.append(item)
    return prepared


def _ensure_pgvector_table(
    *,
    settings: Settings,
    source_jsonl: list[Path],
    rebuild: bool,
) -> dict[str, Any]:
    if not source_jsonl:
        return {"ok": True, "created": False, "reason": "using_existing_table", "table": settings.pg_table}
    records = _load_source_records(source_jsonl)
    if rebuild:
        pg_store.reset_table(settings)
    prepared = _prepare_records_with_embeddings(records, settings)
    upserted = pg_store.upsert_records(prepared, settings)
    return {
        "ok": True,
        "created": True,
        "table": settings.pg_table,
        "record_count": len(records),
        "upserted": upserted,
        "embedding_provider": settings.embedding_provider,
    }


def _hit(row: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    expected_sources = [str(item) for item in row.get("expected_source_contains") or []]
    expected_chunks = [str(item) for item in row.get("expected_chunk_contains") or []]
    rendered_results = [
        "\n".join(
            [
                str(item.get("source", "")),
                str(item.get("chunk_id", "")),
                json.dumps(item.get("metadata") or {}, ensure_ascii=False, sort_keys=True),
                str(item.get("content", ""))[:600],
            ]
        )
        for item in results
    ]
    joined = "\n".join(rendered_results)
    source_hit = all(token in joined for token in expected_sources) if expected_sources else None
    chunk_hit = all(token in joined for token in expected_chunks) if expected_chunks else None
    return {
        "source_hit": source_hit,
        "chunk_hit": chunk_hit,
        "top_chunk_id": results[0].get("chunk_id") if results else None,
        "top_source": results[0].get("source") if results else None,
        "result_count": len(results),
    }


def _pgvector_search(row: dict[str, Any], settings: Settings, top_k: int) -> tuple[list[dict[str, Any]], float, str | None]:
    started = time.perf_counter()
    try:
        results = retrieve(
            str(row["question"]),
            top_k=top_k,
            settings=settings,
            record_type=row.get("record_type"),
        )
        return results, round((time.perf_counter() - started) * 1000, 2), None
    except Exception as exc:
        return [], round((time.perf_counter() - started) * 1000, 2), f"{type(exc).__name__}: {exc}"


class MilvusBackend:
    def __init__(self, *, settings: Settings, uri: str, token: str | None, collection_name: str) -> None:
        self.settings = settings
        self.uri = uri
        self.token = token
        self.collection_name = collection_name
        self.mode = "orm" if uri.startswith(("http://", "https://")) else "client"
        _import_pymilvus_safely(uri)
        if self.mode == "client":
            from pymilvus import MilvusClient

            self.client = MilvusClient(uri)
            self.collection = None
            return
        from pymilvus import Collection, connections

        connections.connect(alias="fbbp_ablation", uri=uri, token=token)
        self.Collection = Collection
        self.collection = None

    def ensure_collection(self, source_jsonl: list[Path], *, drop_existing: bool = False) -> dict[str, Any]:
        if self.mode == "client":
            exists = self.client.has_collection(self.collection_name)
            if exists and drop_existing:
                self.client.drop_collection(self.collection_name)
                exists = False
            if not exists:
                if not source_jsonl:
                    return {"ok": False, "reason": "collection_missing_and_no_source_jsonl"}
                self.client.create_collection(
                    collection_name=self.collection_name,
                    dimension=int(self.settings.embedding_dim),
                    metric_type="COSINE",
                )
                records = _load_source_records(source_jsonl)
                prepared = _prepare_records_with_embeddings(records, self.settings)
                entities = [
                    {
                        "id": idx + 1,
                        "vector": record["embedding"],
                        "source": str(record.get("source", ""))[:512],
                        "chunk_id": str(record.get("chunk_id", ""))[:512],
                        "content": str(record.get("content", ""))[:8192],
                        "metadata_json": json.dumps(record.get("metadata") or {}, ensure_ascii=False)[:8192],
                    }
                    for idx, record in enumerate(prepared)
                ]
                if entities:
                    self.client.insert(collection_name=self.collection_name, data=entities)
                self.client.load_collection(self.collection_name)
                return {"ok": True, "created": True, "record_count": len(records), "mode": "milvus_lite"}
            self.client.load_collection(self.collection_name)
            stats = self.client.get_collection_stats(self.collection_name)
            return {"ok": True, "created": False, "record_count": stats.get("row_count"), "mode": "milvus_lite"}

        from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, utility

        exists = utility.has_collection(self.collection_name, using="fbbp_ablation")
        if exists and drop_existing:
            utility.drop_collection(self.collection_name, using="fbbp_ablation")
            exists = False
        if not exists:
            if not source_jsonl:
                return {"ok": False, "reason": "collection_missing_and_no_source_jsonl"}
            fields = [
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema(name="source", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="content", dtype=DataType.VARCHAR, max_length=8192),
                FieldSchema(name="metadata_json", dtype=DataType.VARCHAR, max_length=8192),
                FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=int(self.settings.embedding_dim)),
            ]
            schema = CollectionSchema(fields, description="FBBP retrieval backend ablation collection")
            self.collection = Collection(self.collection_name, schema=schema, using="fbbp_ablation")
            records = _load_source_records(source_jsonl)
            prepared = _prepare_records_with_embeddings(records, self.settings)
            self.collection.insert(
                [
                    [str(record.get("source", ""))[:512] for record in prepared],
                    [str(record.get("chunk_id", ""))[:512] for record in prepared],
                    [str(record.get("content", ""))[:8192] for record in prepared],
                    [json.dumps(record.get("metadata") or {}, ensure_ascii=False)[:8192] for record in prepared],
                    [record["embedding"] for record in prepared],
                ]
            )
            self.collection.create_index(
                "embedding",
                {"index_type": "HNSW", "metric_type": "COSINE", "params": {"M": 16, "efConstruction": 64}},
            )
            self.collection.load()
            return {"ok": True, "created": True, "record_count": len(records)}
        self.collection = Collection(self.collection_name, using="fbbp_ablation")
        self.collection.load()
        return {"ok": True, "created": False, "record_count": self.collection.num_entities}

    def search(self, query: str, *, top_k: int) -> tuple[list[dict[str, Any]], float, str | None]:
        started = time.perf_counter()
        try:
            vector = embed_texts([query], self.settings)[0]
            if self.mode == "client":
                raw = self.client.search(
                    collection_name=self.collection_name,
                    data=[vector],
                    limit=top_k,
                    output_fields=["source", "chunk_id", "content", "metadata_json"],
                )
                results: list[dict[str, Any]] = []
                for hit in raw[0]:
                    entity = hit.get("entity") or {}
                    metadata_raw = entity.get("metadata_json") or "{}"
                    try:
                        metadata = json.loads(metadata_raw)
                    except json.JSONDecodeError:
                        metadata = {"metadata_json": metadata_raw}
                    results.append(
                        {
                            "source": entity.get("source"),
                            "chunk_id": entity.get("chunk_id"),
                            "content": entity.get("content"),
                            "metadata": metadata,
                            "score": float(hit.get("distance", 0.0)),
                        }
                    )
                return results, round((time.perf_counter() - started) * 1000, 2), None
            raw = self.collection.search(
                [vector],
                anns_field="embedding",
                param={"metric_type": "COSINE", "params": {"ef": 64}},
                limit=top_k,
                output_fields=["source", "chunk_id", "content", "metadata_json"],
            )
            results: list[dict[str, Any]] = []
            for hit in raw[0]:
                entity = hit.entity
                metadata_raw = entity.get("metadata_json") or "{}"
                try:
                    metadata = json.loads(metadata_raw)
                except json.JSONDecodeError:
                    metadata = {"metadata_json": metadata_raw}
                results.append(
                    {
                        "source": entity.get("source"),
                        "chunk_id": entity.get("chunk_id"),
                        "content": entity.get("content"),
                        "metadata": metadata,
                        "score": float(hit.score),
                    }
                )
            return results, round((time.perf_counter() - started) * 1000, 2), None
        except Exception as exc:
            return [], round((time.perf_counter() - started) * 1000, 2), f"{type(exc).__name__}: {exc}"


def _import_pymilvus_safely(uri: str | None = None) -> Any:
    saved_uri = os.environ.get("MILVUS_URI")
    should_temporarily_unset = bool(uri and not uri.startswith(("http://", "https://")))
    if should_temporarily_unset:
        os.environ.pop("MILVUS_URI", None)
    try:
        import pymilvus

        return pymilvus
    finally:
        if should_temporarily_unset and saved_uri is not None:
            os.environ["MILVUS_URI"] = saved_uri


def _milvus_status() -> dict[str, Any]:
    uri = os.getenv("MILVUS_URI") or os.getenv("ZILLIZ_CLOUD_URI")
    try:
        _import_pymilvus_safely(uri)
    except Exception as exc:
        return {"available": False, "reason": f"pymilvus_unavailable:{type(exc).__name__}"}
    if not uri:
        return {"available": False, "reason": "MILVUS_URI_not_configured"}
    return {"available": True, "uri_configured": True, "mode": "orm" if uri.startswith(("http://", "https://")) else "milvus_lite"}


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_backend: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_backend.setdefault(str(row["backend"]), []).append(row)
    summary: dict[str, Any] = {}
    for backend, items in by_backend.items():
        scored = [item for item in items if item.get("error") is None]
        chunk_hits = [item["chunk_hit"] for item in scored if item.get("chunk_hit") is not None]
        source_hits = [item["source_hit"] for item in scored if item.get("source_hit") is not None]
        summary[backend] = {
            "rows": len(items),
            "ok_rows": len(scored),
            "errors": len(items) - len(scored),
            "chunk_hit_rate": sum(bool(item) for item in chunk_hits) / len(chunk_hits) if chunk_hits else None,
            "source_hit_rate": sum(bool(item) for item in source_hits) / len(source_hits) if source_hits else None,
            "avg_latency_ms": round(sum(float(item["latency_ms"]) for item in items) / len(items), 2) if items else None,
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a pgvector vs Milvus retrieval backend ablation.")
    parser.add_argument("--eval-pack", default="data/eval_packs/semantic_abstract_eval_pack.jsonl")
    parser.add_argument("--output-dir", default="reports/retrieval_ablation/vector_backend_latest")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=20)
    parser.add_argument("--backend", choices=["both", "pgvector", "milvus"], default="both")
    parser.add_argument("--milvus-collection", default=os.getenv("MILVUS_COLLECTION", "fbbp_retrieval_ablation"))
    parser.add_argument("--milvus-source-jsonl", action="append", default=[])
    parser.add_argument("--milvus-drop-existing", action="store_true")
    parser.add_argument("--pgvector-table", default=os.getenv("PGVECTOR_ABLATION_TABLE", "fbbp_vector_backend_ablation"))
    parser.add_argument("--pgvector-source-jsonl", action="append", default=[])
    parser.add_argument("--pgvector-rebuild", action="store_true")
    args = parser.parse_args()

    settings = replace(Settings(), pg_table=args.pgvector_table)
    eval_rows = _load_jsonl((REPO_ROOT / args.eval_pack).resolve())[: max(args.max_rows, 1)]
    output_dir = (REPO_ROOT / args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    details: list[dict[str, Any]] = []
    environment: dict[str, Any] = {
        "eval_pack": args.eval_pack,
        "top_k": args.top_k,
        "max_rows": len(eval_rows),
        "pgvector": {"table": settings.pg_table, "embedding_provider": settings.embedding_provider},
        "milvus": _milvus_status(),
    }

    pgvector_source_paths = [(REPO_ROOT / item).resolve() for item in args.pgvector_source_jsonl]
    if args.backend in {"both", "pgvector"}:
        try:
            environment["pgvector"]["table_setup"] = _ensure_pgvector_table(
                settings=settings,
                source_jsonl=pgvector_source_paths,
                rebuild=args.pgvector_rebuild,
            )
        except Exception as exc:
            environment["pgvector"]["table_setup"] = {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}

    if args.backend in {"both", "pgvector"}:
        for idx, row in enumerate(eval_rows, start=1):
            results, latency_ms, error = _pgvector_search(row, settings, args.top_k)
            details.append(
                {
                    "row_index": idx,
                    "backend": "pgvector",
                    "question": row.get("question"),
                    "latency_ms": latency_ms,
                    "error": error,
                    **_hit(row, results),
                }
            )

    if args.backend in {"both", "milvus"}:
        milvus_status = environment["milvus"]
        if milvus_status.get("available"):
            try:
                backend = MilvusBackend(
                    settings=settings,
                    uri=os.environ.get("MILVUS_URI") or os.environ.get("ZILLIZ_CLOUD_URI") or "",
                    token=os.environ.get("MILVUS_TOKEN") or os.environ.get("ZILLIZ_CLOUD_TOKEN"),
                    collection_name=args.milvus_collection,
                )
                source_paths = [(REPO_ROOT / item).resolve() for item in args.milvus_source_jsonl]
                environment["milvus"]["collection"] = backend.ensure_collection(
                    source_paths,
                    drop_existing=args.milvus_drop_existing,
                )
                for idx, row in enumerate(eval_rows, start=1):
                    results, latency_ms, error = backend.search(str(row["question"]), top_k=args.top_k)
                    details.append(
                        {
                            "row_index": idx,
                            "backend": "milvus",
                            "question": row.get("question"),
                            "latency_ms": latency_ms,
                            "error": error,
                            **_hit(row, results),
                        }
                    )
            except Exception as exc:
                environment["milvus"]["available"] = False
                environment["milvus"]["reason"] = f"{type(exc).__name__}: {exc}"
        else:
            for idx, row in enumerate(eval_rows, start=1):
                details.append(
                    {
                        "row_index": idx,
                        "backend": "milvus",
                        "question": row.get("question"),
                        "latency_ms": 0.0,
                        "error": milvus_status.get("reason"),
                        "source_hit": None,
                        "chunk_hit": None,
                        "top_chunk_id": None,
                        "top_source": None,
                        "result_count": 0,
                    }
                )

    summary = _summarize(details)
    _write_json(output_dir / "vector_backend_environment.json", environment)
    _write_json(output_dir / "vector_backend_summary.json", summary)
    with (output_dir / "vector_backend_details.jsonl").open("w", encoding="utf-8") as handle:
        for item in details:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    with (output_dir / "vector_backend_summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["backend", "rows", "ok_rows", "errors", "chunk_hit_rate", "source_hit_rate", "avg_latency_ms"])
        writer.writeheader()
        for backend, payload in summary.items():
            writer.writerow({"backend": backend, **payload})
    lines = [
        "# Vector Backend Ablation",
        "",
        f"- Eval pack: `{args.eval_pack}`",
        f"- Rows: `{len(eval_rows)}`",
        f"- top_k: `{args.top_k}`",
        f"- Milvus status: `{environment['milvus'].get('reason') or environment['milvus'].get('collection') or 'configured'}`",
        "",
        "| Backend | Rows | OK Rows | Errors | Chunk Hit Rate | Source Hit Rate | Avg Latency ms |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for backend, payload in summary.items():
        lines.append(
            "| {backend} | {rows} | {ok_rows} | {errors} | {chunk_hit_rate} | {source_hit_rate} | {avg_latency_ms} |".format(
                backend=backend,
                **payload,
            )
        )
    (output_dir / "vector_backend_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved vector backend ablation outputs to {output_dir}")


if __name__ == "__main__":
    main()
