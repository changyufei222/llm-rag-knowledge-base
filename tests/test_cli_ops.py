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

from ragkb import cli


class CliOpsTests(unittest.TestCase):
    def test_warmup_command_prints_runtime_summary(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("sys.argv", ["ragkb", "warmup", "--force", "--include-reranker", "--include-llm"]),
            mock.patch("ragkb.cli.load_dotenv"),
            mock.patch("ragkb.cli.Settings", return_value=types.SimpleNamespace(pg_table="rag_documents")),
            mock.patch("ragkb.cli.warm_runtime", return_value={"ok": True, "steps": [{"name": "embeddings"}]}),
            mock.patch("sys.stdout", stdout),
        ):
            cli.main()

        self.assertIn('"ok": true', stdout.getvalue().lower())

    def test_health_check_command_prints_server_status(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("sys.argv", ["ragkb", "health-check"]),
            mock.patch("ragkb.cli.load_dotenv"),
            mock.patch("ragkb.cli.Settings", return_value=types.SimpleNamespace(pg_table="rag_documents")),
            mock.patch("ragkb.cli.server_status", return_value={"status": "ok", "ready": {"ok": True}}),
            mock.patch("sys.stdout", stdout),
        ):
            cli.main()

        self.assertIn('"status": "ok"', stdout.getvalue())

    def test_index_check_command_calls_runtime_index_status(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("sys.argv", ["ragkb", "index-check", "--table", "rag_documents", "--include-plan"]),
            mock.patch("ragkb.cli.load_dotenv"),
            mock.patch("ragkb.cli.Settings", return_value=types.SimpleNamespace(pg_table="rag_documents")),
            mock.patch("ragkb.cli.index_runtime_status", return_value={"ok": True, "plan": {"ann_index_used": True}}) as index_runtime_status,
            mock.patch("sys.stdout", stdout),
        ):
            cli.main()

        index_runtime_status.assert_called_once()
        self.assertIn('"ann_index_used": true', stdout.getvalue().lower())

    def test_batch_ask_command_prints_batch_summary(self) -> None:
        stdout = io.StringIO()
        batch_input = REPO_ROOT / "tests" / "tmp_batch_payloads.json"
        batch_input.write_text('[{"query":"Q1"},{"query":"Q2"}]', encoding="utf-8")
        try:
            with (
                mock.patch("sys.argv", ["ragkb", "batch-ask", "--input", str(batch_input), "--max-concurrency", "2"]),
                mock.patch("ragkb.cli.load_dotenv"),
                mock.patch("ragkb.cli.Settings", return_value=types.SimpleNamespace(pg_table="rag_documents")),
                mock.patch(
                    "ragkb.cli.batch_query_knowledge",
                    return_value={"count": 2, "completed": 2, "error_count": 0, "max_concurrency": 2, "results": []},
                ),
                mock.patch("sys.stdout", stdout),
            ):
                cli.main()
        finally:
            if batch_input.exists():
                batch_input.unlink()

        self.assertIn('"completed": 2', stdout.getvalue())

    def test_monitor_report_command_prints_monitoring_summary(self) -> None:
        stdout = io.StringIO()
        with (
            mock.patch("sys.argv", ["ragkb", "monitor-report"]),
            mock.patch("ragkb.cli.load_dotenv"),
            mock.patch("ragkb.cli.Settings", return_value=types.SimpleNamespace(pg_table="rag_documents")),
            mock.patch("ragkb.cli.monitoring_runtime_status", return_value={"event_count": 3, "alert_count": 1}),
            mock.patch("sys.stdout", stdout),
        ):
            cli.main()

        self.assertIn('"event_count": 3', stdout.getvalue())


if __name__ == "__main__":
    unittest.main()
