from __future__ import annotations

from dataclasses import replace
import re
from typing import Iterable, List, Dict, Any

import psycopg
from pgvector.psycopg import Vector, register_vector
from psycopg.types.json import Json

from ragkb.config import Settings
from ragkb.retrieval.filters import Filter
from ragkb.wsl_pg import resolve_loopback_pg_host, warm_wsl_postgres_route

_FIELD_RE = re.compile(r"^[A-Za-z0-9_]+$")
_DIRECT_FIELDS = {"source", "chunk_id", "content"}


def _unique_index_name(table: str) -> str:
    return f"{table}_source_chunk_id_uniq"


def _ann_index_name(table: str, ann_type: str) -> str:
    return f"{table}_embedding_{ann_type}_idx"


def _ann_index_sql(table: str, settings: Settings) -> str | None:
    if not getattr(settings, "pgvector_ann_enabled", True):
        return None

    ann_type = str(getattr(settings, "pgvector_ann_type", "hnsw") or "hnsw").strip().lower()
    if ann_type == "hnsw":
        m = int(getattr(settings, "pgvector_hnsw_m", 16))
        ef_construction = int(getattr(settings, "pgvector_hnsw_ef_construction", 64))
        return (
            f"CREATE INDEX IF NOT EXISTS {_ann_index_name(table, ann_type)} ON {table} "
            f"USING hnsw (embedding vector_cosine_ops) "
            f"WITH (m = {m}, ef_construction = {ef_construction});"
        )
    if ann_type == "ivfflat":
        lists = int(getattr(settings, "pgvector_ivfflat_lists", 64))
        return (
            f"CREATE INDEX IF NOT EXISTS {_ann_index_name(table, ann_type)} ON {table} "
            f"USING ivfflat (embedding vector_cosine_ops) "
            f"WITH (lists = {lists});"
        )
    raise ValueError(f"Unsupported pgvector ANN index type: {ann_type}")


def _connect(settings: Settings) -> psycopg.Connection:
    warm_wsl_postgres_route(settings.pg_host)
    resolved_host = resolve_loopback_pg_host(settings.pg_host)
    conn = psycopg.connect(
        host=resolved_host,
        port=settings.pg_port,
        dbname=settings.pg_db,
        user=settings.pg_user,
        password=settings.pg_password,
        connect_timeout=settings.pg_connect_timeout,
    )
    register_vector(conn)
    return conn


def ensure_schema(settings: Settings) -> None:
    table = settings.pg_table
    dim = settings.embedding_dim
    index_name = _unique_index_name(table)
    ann_index_sql = _ann_index_sql(table, settings)
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute(
                f"""
CREATE TABLE IF NOT EXISTS {table} (
  id BIGSERIAL PRIMARY KEY,
  source TEXT,
  chunk_id TEXT,
  content TEXT,
  metadata JSONB,
  embedding VECTOR({dim})
);
"""
            )
            cur.execute(
                f"""
DELETE FROM {table} AS older
USING {table} AS newer
WHERE older.id < newer.id
  AND older.source = newer.source
  AND older.chunk_id = newer.chunk_id
  AND older.source IS NOT NULL
  AND older.chunk_id IS NOT NULL;
"""
            )
            cur.execute(
                f"CREATE UNIQUE INDEX IF NOT EXISTS {index_name} ON {table} (source, chunk_id);"
            )
            if ann_index_sql:
                cur.execute(ann_index_sql)



def ensure_schema_for_tables(settings: Settings, tables: Iterable[str]) -> List[str]:
    applied: List[str] = []
    seen: set[str] = set()
    for raw_table in tables:
        table = str(raw_table or '').strip()
        if not table or table in seen:
            continue
        seen.add(table)
        ensure_schema(replace(settings, pg_table=table))
        applied.append(table)
    return applied


def _apply_ann_runtime_settings(cur: psycopg.Cursor, settings: Settings) -> None:
    if not getattr(settings, "pgvector_ann_enabled", True):
        return
    ann_type = str(getattr(settings, "pgvector_ann_type", "hnsw") or "hnsw").strip().lower()
    if ann_type == "hnsw":
        cur.execute(f"SET LOCAL hnsw.ef_search = {int(getattr(settings, 'pgvector_hnsw_ef_search', 40))};")
    elif ann_type == "ivfflat":
        cur.execute(f"SET LOCAL ivfflat.probes = {int(getattr(settings, 'pgvector_ivfflat_probes', 10))};")


def get_index_status(settings: Settings, tables: Iterable[str] | None = None) -> Dict[str, Any]:
    target_tables = list(tables or [settings.pg_table])
    summaries: List[Dict[str, Any]] = []
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            for table in target_tables:
                cur.execute(
                    """
SELECT to_regclass(%s) IS NOT NULL;
""",
                    (table,),
                )
                table_exists = bool(cur.fetchone()[0])
                cur.execute(
                    """
SELECT indexname, indexdef
FROM pg_indexes
WHERE schemaname = current_schema() AND tablename = %s
ORDER BY indexname ASC;
""",
                    (table,),
                )
                indexes = [
                    {
                        "name": row[0],
                        "definition": row[1],
                    }
                    for row in cur.fetchall()
                ]
                expected_ann_name = _ann_index_name(table, str(getattr(settings, "pgvector_ann_type", "hnsw") or "hnsw").strip().lower())
                summaries.append(
                    {
                        "table": table,
                        "table_exists": table_exists,
                        "unique_index_present": any(item["name"] == _unique_index_name(table) for item in indexes),
                        "ann_index_expected": expected_ann_name,
                        "ann_index_present": any(item["name"] == expected_ann_name for item in indexes),
                        "indexes": indexes,
                    }
                )
    return {
        "ok": all(item["table_exists"] and item["unique_index_present"] and item["ann_index_present"] for item in summaries),
        "ann_type": str(getattr(settings, "pgvector_ann_type", "hnsw") or "hnsw").strip().lower(),
        "tables": summaries,
    }


def explain_search_plan(
    settings: Settings,
    query_embedding: List[float],
    *,
    record_type: str | None = None,
    filters: List[Filter] | None = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    table = settings.pg_table
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            _apply_ann_runtime_settings(cur, settings)
            where_clauses, filter_params = _build_filter_sql(record_type=record_type, filters=filters)
            params: List[Any] = [Vector(query_embedding), *filter_params, Vector(query_embedding), top_k]
            where_sql = ""
            if where_clauses:
                where_sql = "WHERE " + " AND ".join(where_clauses)
            sql = f"""
EXPLAIN
SELECT source, chunk_id, content, metadata,
       (1 - (embedding <=> %s)) AS score
FROM {table}
{where_sql}
ORDER BY embedding <=> %s
LIMIT %s;
"""
            cur.execute(sql, params)
            plan_rows = cur.fetchall()
    plan_lines = [str(row[0]) for row in plan_rows]
    ann_name = _ann_index_name(table, str(getattr(settings, "pgvector_ann_type", "hnsw") or "hnsw").strip().lower())
    ann_used = any(ann_name.casefold() in line.casefold() for line in plan_lines)
    return {
        "table": table,
        "ann_index_name": ann_name,
        "ann_index_used": ann_used,
        "plan_lines": plan_lines,
        "runtime_tuning": {
            "ann_type": str(getattr(settings, "pgvector_ann_type", "hnsw") or "hnsw").strip().lower(),
            "hnsw_ef_search": int(getattr(settings, "pgvector_hnsw_ef_search", 40)),
            "ivfflat_probes": int(getattr(settings, "pgvector_ivfflat_probes", 10)),
        },
    }


def _build_filter_sql(
    record_type: str | None = None,
    filters: List[Filter] | None = None,
) -> tuple[List[str], List[Any]]:
    where_clauses: List[str] = []
    params: List[Any] = []

    if record_type:
        if record_type == "doc":
            where_clauses.append("COALESCE(metadata->>'record_type', '') IN ('docx', 'pdf', 'text')")
        else:
            where_clauses.append("metadata->>'record_type' = %s")
            params.append(record_type)

    if filters:
        for flt in filters:
            if not _FIELD_RE.match(flt.field):
                raise ValueError(f"Invalid field name: {flt.field}")

            if flt.field in _DIRECT_FIELDS:
                field_expr = flt.field
            else:
                field_expr = f"metadata->>'{flt.field}'"

            if flt.op == "~":
                where_clauses.append(f"{field_expr} ILIKE %s")
                params.append(f"%{flt.value}%")
            elif flt.op in {"=", "!="}:
                where_clauses.append(f"{field_expr} {flt.op} %s")
                params.append(flt.value)
            elif flt.op in {">", ">=", "<", "<="}:
                where_clauses.append(
                    f"CASE WHEN {field_expr} ~ '^-?\\\\d+(\\\\.\\\\d+)?$' "
                    f"THEN ({field_expr})::float {flt.op} %s ELSE FALSE END"
                )
                params.append(float(flt.value))
            else:
                raise ValueError(f"Unsupported op: {flt.op}")

    return where_clauses, params


def upsert_records(records: Iterable[Dict[str, Any]], settings: Settings) -> int:
    ensure_schema(settings)
    table = settings.pg_table
    inserted = 0
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            for r in records:
                cur.execute(
                    f"""INSERT INTO {table} (source, chunk_id, content, metadata, embedding)
VALUES (%s, %s, %s, %s, %s)
ON CONFLICT (source, chunk_id) DO UPDATE
SET content = EXCLUDED.content,
    metadata = EXCLUDED.metadata,
    embedding = EXCLUDED.embedding""",
                    (
                        r.get("source"),
                        r.get("chunk_id"),
                        r.get("content"),
                        Json(r.get("metadata", {})),
                        Vector(r.get("embedding")),
                    ),
                )
                inserted += 1
        conn.commit()
    return inserted


def reset_table(settings: Settings) -> None:
    table = settings.pg_table
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {table};")
        conn.commit()


def list_sources(
    settings: Settings,
    record_type: str | None = None,
    limit: int = 100,
) -> List[Dict[str, Any]]:
    table = settings.pg_table
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            params: List[Any] = []
            where_sql = ""
            if record_type:
                if record_type == "doc":
                    where_sql = "WHERE COALESCE(metadata->>'record_type', '') IN ('docx', 'pdf', 'text')"
                else:
                    where_sql = "WHERE metadata->>'record_type' = %s"
                    params.append(record_type)

            sql = f"""
SELECT
  source,
  COALESCE(metadata->>'record_type', '') AS record_type,
  COUNT(*) AS chunk_count
FROM {table}
{where_sql}
GROUP BY source, COALESCE(metadata->>'record_type', '')
ORDER BY chunk_count DESC, source ASC
LIMIT %s;
"""
            params.append(limit)
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [
        {
            "source": row[0],
            "record_type": row[1] or None,
            "chunk_count": int(row[2]),
        }
        for row in rows
    ]


def get_chunk(
    settings: Settings,
    source: str,
    chunk_id: str,
) -> Dict[str, Any] | None:
    table = settings.pg_table
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            cur.execute(
                f"""
SELECT source, chunk_id, content, metadata
FROM {table}
WHERE source = %s AND chunk_id = %s
LIMIT 1;
""",
                (source, chunk_id),
            )
            row = cur.fetchone()

    if not row:
        return None

    return {
        "source": row[0],
        "chunk_id": row[1],
        "content": row[2],
        "metadata": row[3],
    }


def search(
    query_embedding: List[float],
    top_k: int,
    settings: Settings,
    record_type: str | None = None,
    filters: List[Filter] | None = None,
) -> List[Dict[str, Any]]:
    table = settings.pg_table
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            _apply_ann_runtime_settings(cur, settings)
            where_clauses, filter_params = _build_filter_sql(record_type=record_type, filters=filters)
            params: List[Any] = [Vector(query_embedding), *filter_params]

            where_sql = ""
            if where_clauses:
                where_sql = "WHERE " + " AND ".join(where_clauses)

            sql = f"""
SELECT source, chunk_id, content, metadata,
       (1 - (embedding <=> %s)) AS score
FROM {table}
{where_sql}
ORDER BY embedding <=> %s
LIMIT %s;
"""
            params.extend([Vector(query_embedding), top_k])
            cur.execute(sql, params)
            rows = cur.fetchall()
    results: List[Dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "source": row[0],
                "chunk_id": row[1],
                "content": row[2],
                "metadata": row[3],
                "score": float(row[4]) if row[4] is not None else None,
            }
        )
    return results


def keyword_search(
    query_terms: List[str],
    top_k: int,
    settings: Settings,
    record_type: str | None = None,
    filters: List[Filter] | None = None,
) -> List[Dict[str, Any]]:
    if not query_terms:
        return []

    table = settings.pg_table
    with _connect(settings) as conn:
        with conn.cursor() as cur:
            where_clauses, params = _build_filter_sql(record_type=record_type, filters=filters)

            for term in query_terms:
                pattern = f"%{term}%"
                where_clauses.append("(content ILIKE %s OR source ILIKE %s OR metadata::text ILIKE %s)")
                params.extend([pattern, pattern, pattern])

            where_sql = ""
            if where_clauses:
                where_sql = "WHERE " + " AND ".join(where_clauses)

            sql = f"""
SELECT source, chunk_id, content, metadata
FROM {table}
{where_sql}
ORDER BY source ASC, chunk_id ASC
LIMIT %s;
"""
            params.append(top_k)
            cur.execute(sql, params)
            rows = cur.fetchall()

    results: List[Dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "source": row[0],
                "chunk_id": row[1],
                "content": row[2],
                "metadata": row[3],
                "score": 1.0,
            }
        )
    return results


def fetch_related_rows(
    settings: Settings,
    related_ids: dict[str, list[str]],
    limit: int = 50,
) -> List[Dict[str, Any]]:
    if not related_ids:
        return []

    table = settings.pg_table
    clauses: list[str] = []
    params: list[Any] = []
    seen_pairs: set[tuple[str, str]] = set()
    for field, values in related_ids.items():
        if not _FIELD_RE.match(field):
            raise ValueError(f"Invalid related field name: {field}")
        for raw_value in values:
            value = str(raw_value or "").strip()
            if not value:
                continue
            pair = (field, value)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            clauses.append(
                "((metadata->>'primary_key_field' = %s AND metadata->>'primary_key_value' = %s) "
                "OR jsonb_extract_path_text(metadata->'foreign_keys', %s) = %s)"
            )
            params.extend([field, value, field, value])

    if not clauses:
        return []

    with _connect(settings) as conn:
        with conn.cursor() as cur:
            sql = f"""
SELECT source, chunk_id, content, metadata
FROM {table}
WHERE metadata->>'card_type' = 'raw_row'
  AND ({' OR '.join(clauses)})
ORDER BY source ASC, chunk_id ASC
LIMIT %s;
"""
            params.append(limit)
            cur.execute(sql, params)
            rows = cur.fetchall()

    return [
        {
            "source": row[0],
            "chunk_id": row[1],
            "content": row[2],
            "metadata": row[3],
        }
        for row in rows
    ]
