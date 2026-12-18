from __future__ import annotations

import io
import sys
import types
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

sys.modules.setdefault("psycopg", types.SimpleNamespace(Connection=object))
sys.modules.setdefault("pgvector", types.SimpleNamespace())
sys.modules.setdefault(
    "pgvector.psycopg",
    types.SimpleNamespace(
        Vector=lambda value: value,
        register_vector=lambda conn: None,
    ),
)
sys.modules.setdefault("psycopg.types", types.SimpleNamespace())
sys.modules.setdefault("psycopg.types.json", types.SimpleNamespace(Json=lambda value: value))

from ragkb import cli


class CliSchemaApplyTests(unittest.TestCase):
    def test_schema_apply_invokes_multi_table_schema_helper(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("sys.argv", ["ragkb", "schema-apply", "--table", "rag_documents_bge_m3", "--table", "rag_documents_smoke_bge_m3"]),
            mock.patch("ragkb.cli.load_dotenv"),
            mock.patch("ragkb.cli.Settings", return_value=types.SimpleNamespace(pg_table="rag_documents_bge_m3")),
            mock.patch("ragkb.storage.pgvector_store.ensure_schema_for_tables", return_value=["rag_documents_bge_m3", "rag_documents_smoke_bge_m3"]) as ensure_schema_for_tables,
            mock.patch("sys.stdout", stdout),
        ):
            cli.main()

        ensure_schema_for_tables.assert_called_once()
        self.assertIn("Applied schema to 2 table(s)", stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
