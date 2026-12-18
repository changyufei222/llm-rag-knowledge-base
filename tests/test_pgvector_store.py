from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
from ragkb.storage import pgvector_store


class _FakeCursor:
    def __init__(
        self,
        statements: list[tuple[str, tuple | None]],
        rows: list[tuple] | None = None,
    ) -> None:
        self.statements = statements
        self.rows = list(rows or [])

    def execute(self, sql: str, params=None) -> None:
        self.statements.append((sql, params))

    def fetchall(self) -> list[tuple]:
        return list(self.rows)

    def fetchone(self):
        if not self.rows:
            return None
        return self.rows[0]

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class _FakeConnection:
    def __init__(
        self,
        statements: list[tuple[str, tuple | None]],
        rows: list[tuple] | None = None,
    ) -> None:
        self.statements = statements
        self.rows = rows or []

    def cursor(self) -> _FakeCursor:
        return _FakeCursor(self.statements, self.rows)

    def commit(self) -> None:
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class PgvectorStoreTests(unittest.TestCase):
    def test_connect_uses_pg_connect_timeout_from_settings(self) -> None:
        fake_conn = object()

        with mock.patch.dict("os.environ", {"PGCONNECT_TIMEOUT": "7"}, clear=False):
            settings = Settings()

        with mock.patch.object(pgvector_store, "register_vector") as mocked_register:
            with mock.patch.object(pgvector_store.psycopg, "connect", return_value=fake_conn, create=True) as mocked_connect:
                conn = pgvector_store._connect(settings)

        self.assertIs(conn, fake_conn)
        mocked_connect.assert_called_once()
        self.assertEqual(mocked_connect.call_args.kwargs["connect_timeout"], 7)
        mocked_register.assert_called_once_with(fake_conn)

    def test_connect_warms_wsl_route_before_opening_postgres_connection(self) -> None:
        fake_conn = object()
        settings = Settings()
        settings.pg_host = "172.25.32.199"

        with (
            mock.patch.object(pgvector_store, "warm_wsl_postgres_route") as mocked_warm,
            mock.patch.object(pgvector_store, "register_vector"),
            mock.patch.object(pgvector_store.psycopg, "connect", return_value=fake_conn, create=True),
        ):
            pgvector_store._connect(settings)

        mocked_warm.assert_called_once_with("172.25.32.199")

    def test_upsert_records_uses_unique_source_chunk_conflict(self) -> None:
        statements: list[tuple[str, tuple | None]] = []
        settings = Settings()

        with mock.patch.object(pgvector_store, "_connect", side_effect=lambda _settings: _FakeConnection(statements)):
            inserted = pgvector_store.upsert_records(
                [
                    {
                        "source": "sample.csv",
                        "chunk_id": "row_1",
                        "content": "hello",
                        "metadata": {"record_type": "csv"},
                        "embedding": [0.1, 0.2],
                    }
                ],
                settings,
            )

        self.assertEqual(inserted, 1)
        sql_text = "\n".join(sql for sql, _ in statements)
        self.assertIn("CREATE UNIQUE INDEX IF NOT EXISTS", sql_text)
        self.assertIn("DELETE FROM", sql_text)
        self.assertIn("ON CONFLICT (source, chunk_id)", sql_text)

    def test_ensure_schema_creates_hnsw_ann_index_by_default(self) -> None:
        statements: list[tuple[str, tuple | None]] = []
        settings = Settings()

        with mock.patch.object(pgvector_store, "_connect", side_effect=lambda _settings: _FakeConnection(statements)):
            pgvector_store.ensure_schema(settings)

        sql_text = "\n".join(sql for sql, _ in statements)
        self.assertIn("CREATE INDEX IF NOT EXISTS", sql_text)
        self.assertIn("USING hnsw", sql_text)
        self.assertIn("vector_cosine_ops", sql_text)

    def test_ensure_schema_can_create_ivfflat_ann_index_when_requested(self) -> None:
        statements: list[tuple[str, tuple | None]] = []
        settings = Settings()
        settings.pgvector_ann_type = "ivfflat"
        settings.pgvector_ivfflat_lists = 64

        with mock.patch.object(pgvector_store, "_connect", side_effect=lambda _settings: _FakeConnection(statements)):
            pgvector_store.ensure_schema(settings)

        sql_text = "\n".join(sql for sql, _ in statements)
        self.assertIn("USING ivfflat", sql_text)
        self.assertIn("lists = 64", sql_text)

    def test_ensure_schema_for_tables_applies_schema_to_each_named_table(self) -> None:
        calls: list[str] = []
        settings = Settings()
        settings.pg_table = "rag_documents_bge_m3"

        def fake_ensure_schema(local_settings: Settings) -> None:
            calls.append(local_settings.pg_table)

        with mock.patch.object(pgvector_store, "ensure_schema", side_effect=fake_ensure_schema):
            applied = pgvector_store.ensure_schema_for_tables(
                settings,
                ["rag_documents_bge_m3", "rag_documents_smoke_bge_m3", "rag_documents_bge_m3"],
            )

        self.assertEqual(calls, ["rag_documents_bge_m3", "rag_documents_smoke_bge_m3"])
        self.assertEqual(
            applied,
            [
                "rag_documents_bge_m3",
                "rag_documents_smoke_bge_m3",
            ],
        )

    def test_search_does_not_mutate_schema_on_read_path(self) -> None:
        statements: list[tuple[str, tuple | None]] = []
        settings = Settings()
        fake_rows = [("sample.csv", "row_1", "hello", {"record_type": "csv"}, 0.91)]

        with mock.patch.object(
            pgvector_store,
            "_connect",
            side_effect=lambda _settings: _FakeConnection(statements, fake_rows),
        ):
            with mock.patch.object(pgvector_store, "ensure_schema", side_effect=AssertionError("read path should not ensure schema")):
                results = pgvector_store.search([0.1, 0.2], top_k=3, settings=settings)

        self.assertEqual(results[0]["chunk_id"], "row_1")
        sql_text = "\n".join(sql for sql, _ in statements)
        self.assertIn("ORDER BY embedding <=>", sql_text)
        self.assertIn("SET LOCAL hnsw.ef_search", sql_text)

    def test_explain_search_plan_reports_ann_runtime_tuning(self) -> None:
        statements: list[tuple[str, tuple | None]] = []
        settings = Settings()
        expected_index_name = f"{settings.pg_table}_embedding_{settings.pgvector_ann_type}_idx"
        fake_rows = [(f"Index Scan using {expected_index_name} on {settings.pg_table}",)]

        with mock.patch.object(
            pgvector_store,
            "_connect",
            side_effect=lambda _settings: _FakeConnection(statements, fake_rows),
        ):
            plan = pgvector_store.explain_search_plan(settings, [0.1, 0.2], top_k=3)

        self.assertTrue(plan["ann_index_used"])
        self.assertIn("hnsw_ef_search", plan["runtime_tuning"])

    def test_keyword_search_does_not_mutate_schema_on_read_path(self) -> None:
        statements: list[tuple[str, tuple | None]] = []
        settings = Settings()
        fake_rows = [("sample.csv", "row_1", "hello", {"record_type": "csv"})]

        with mock.patch.object(
            pgvector_store,
            "_connect",
            side_effect=lambda _settings: _FakeConnection(statements, fake_rows),
        ):
            with mock.patch.object(pgvector_store, "ensure_schema", side_effect=AssertionError("read path should not ensure schema")):
                results = pgvector_store.keyword_search(["hello"], top_k=3, settings=settings)

        self.assertEqual(results[0]["chunk_id"], "row_1")
        sql_text = "\n".join(sql for sql, _ in statements)
        self.assertIn("ILIKE", sql_text)

    def test_fetch_related_rows_does_not_mutate_schema_on_read_path(self) -> None:
        statements: list[tuple[str, tuple | None]] = []
        settings = Settings()
        fake_rows = [("sample.csv", "row_1", "hello", {"card_type": "raw_row"})]

        with mock.patch.object(
            pgvector_store,
            "_connect",
            side_effect=lambda _settings: _FakeConnection(statements, fake_rows),
        ):
            with mock.patch.object(pgvector_store, "ensure_schema", side_effect=AssertionError("read path should not ensure schema")):
                results = pgvector_store.fetch_related_rows(settings, {"protein_id": ["ITI-D2"]})

        self.assertEqual(results[0]["chunk_id"], "row_1")
        sql_text = "\n".join(sql for sql, _ in statements)
        self.assertIn("metadata->>'card_type' = 'raw_row'", sql_text)


if __name__ == "__main__":
    unittest.main()
