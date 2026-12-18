from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psycopg

from build_formal_eval_pack import build_formal_eval_pack


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
from ragkb.eval.offline_eval import _evaluate_row, _load_jsonl, _load_yaml, _parse_eval_config  # type: ignore
from ragkb.eval.reporting import write_offline_eval_outputs


DEFAULT_CHUNK_SIZE = 5
MCP_PG_READY_SCRIPT = REPO_ROOT.parent / "fbbp-mcp-rag-server" / "scripts" / "ensure_local_formal_pg_ready.ps1"


def summarize_results(results: list[dict[str, Any]], dataset_path: Path, output_dir: Path) -> dict[str, Any]:
    numeric_fields = {
        "avg_context_count": [float(item["context_count"]) for item in results if item.get("context_count") is not None],
        "avg_top_score": [float(item["top_score"]) for item in results if item.get("top_score") is not None],
        "avg_latency_ms": [float(item["latency_ms"]) for item in results if item.get("latency_ms") is not None],
        "avg_gt_char_f1": [float(item["gt_char_f1"]) for item in results if item.get("gt_char_f1") is not None],
        "avg_answer_keyword_hit_rate": [
            float(item["answer_keyword_hit_rate"])
            for item in results
            if item.get("answer_keyword_hit_rate") is not None
        ],
        "avg_source_hit_rate": [float(item["source_hit_rate"]) for item in results if item.get("source_hit_rate") is not None],
    }

    total = len(results)
    answer_found = sum(1 for item in results if item.get("answer_found"))
    errors = sum(1 for item in results if item.get("error"))
    route_counter = Counter(item.get("record_type", "") for item in results if item.get("record_type"))

    summary: dict[str, Any] = {
        "samples": total,
        "answer_rate": round(answer_found / total, 4) if total else 0.0,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "dataset_path": str(dataset_path),
        "output_dir": str(output_dir),
        "routes": dict(route_counter),
    }
    for key, values in numeric_fields.items():
        summary[key] = round(sum(values) / len(values), 4) if values else None
    return summary


def pg_probe(settings: Settings) -> bool:
    try:
        with psycopg.connect(
            host=os.environ.get("PGHOST", settings.pg_host),
            port=settings.pg_port,
            dbname=settings.pg_db,
            user=settings.pg_user,
            password=settings.pg_password,
            connect_timeout=settings.pg_connect_timeout,
        ) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                return cur.fetchone()[0] == 1
    except Exception:
        return False


def looks_like_pg_connection_error(exc: Exception) -> bool:
    lowered = str(exc).lower()
    markers = [
        "connection timeout expired",
        "terminating connection due to administrator command",
        "connection refused",
        "could not connect",
        "server closed the connection unexpectedly",
    ]
    return any(marker in lowered for marker in markers)


def ensure_pg_ready(settings: Settings) -> None:
    if pg_probe(settings):
        return

    if MCP_PG_READY_SCRIPT.exists():
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(MCP_PG_READY_SCRIPT),
                "-ExpectedHost",
                os.environ.get("PGHOST", "127.0.0.1"),
                "-ExpectedPort",
                str(settings.pg_port),
                "-PgDatabase",
                settings.pg_db,
                "-PgUser",
                settings.pg_user,
                "-PgPassword",
                settings.pg_password,
            ],
            cwd=REPO_ROOT.parent / "fbbp-mcp-rag-server",
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )

    deadline = time.time() + 45
    while time.time() < deadline:
        if pg_probe(settings):
            return
        time.sleep(2)
    raise RuntimeError("PostgreSQL did not become query-ready before the eval chunk resumed.")


def failed_result(idx: int, row: dict[str, Any], exc: Exception) -> dict[str, Any]:
    return {
        "id": idx,
        "question": str(row.get("question", "")),
        "record_type": str(row.get("record_type", "")),
        "tags": ", ".join(str(tag).strip() for tag in (row.get("tags") or []) if str(tag).strip()) if isinstance(row.get("tags"), list) else str(row.get("tags") or ""),
        "answer_found": False,
        "context_count": 0,
        "top_score": None,
        "latency_ms": None,
        "gt_char_f1": None,
        "answer_keyword_hit_rate": None,
        "source_hit_rate": None,
        "error": str(exc),
        "answer_preview": "",
        "answer": "",
        "sources": [],
    }


def run_eval_config(config_path: Path, *, chunk_size: int = DEFAULT_CHUNK_SIZE) -> dict[str, Any]:
    os.environ.setdefault("PGHOST", "127.0.0.1")
    os.environ.setdefault("RERANKER_ENABLED", "0")
    os.environ.setdefault("ANSWER_MODE", "extractive")

    build_formal_eval_pack()
    raw = _load_yaml(config_path)
    eval_cfg = _parse_eval_config(raw, config_path)
    settings = Settings()
    rows = _load_jsonl(eval_cfg.dataset_path)
    eval_cfg.output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for start in range(0, len(rows), chunk_size):
        ensure_pg_ready(settings)
        chunk = rows[start : start + chunk_size]
        for offset, row in enumerate(chunk, start=1):
            idx = start + offset
            try:
                results.append(_evaluate_row(idx=idx, row=row, settings=settings, eval_cfg=eval_cfg))
            except Exception as exc:
                if looks_like_pg_connection_error(exc):
                    ensure_pg_ready(settings)
                    settings = Settings()
                    try:
                        results.append(_evaluate_row(idx=idx, row=row, settings=settings, eval_cfg=eval_cfg))
                        continue
                    except Exception as retry_exc:
                        results.append(failed_result(idx, row, retry_exc))
                        continue
                results.append(failed_result(idx, row, exc))
        os.environ["PGHOST"] = "127.0.0.1"
        settings = Settings()

    summary = summarize_results(results, eval_cfg.dataset_path, eval_cfg.output_dir)
    write_offline_eval_outputs(
        results=results,
        summary=summary,
        dataset_path=eval_cfg.dataset_path,
        output_dir=eval_cfg.output_dir,
    )
    return summary
