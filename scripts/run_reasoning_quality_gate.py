from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from dotenv import load_dotenv

from ragkb.config import Settings
from ragkb.eval.offline_eval import _as_list, _load_jsonl, _load_yaml, _parse_eval_config
from ragkb.quality.checks import run_answer_quality_checks
from ragkb.runtime_warmup import warm_runtime
from ragkb.service import query_knowledge


def _build_settings(raw_config: dict[str, object]) -> Settings:
    load_dotenv(REPO_ROOT / ".env")
    settings = Settings()
    retrieval_cfg = raw_config.get("retrieval") if isinstance(raw_config, dict) else None
    database_cfg = raw_config.get("database") if isinstance(raw_config, dict) else None
    if isinstance(retrieval_cfg, dict) and retrieval_cfg.get("rerank") is not None:
        settings.reranker_enabled = bool(retrieval_cfg["rerank"])
    if isinstance(database_cfg, dict) and database_cfg.get("pg_table"):
        settings.pg_table = str(database_cfg["pg_table"])
    return settings


def _summarize_stage_timings(row_diagnostics: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    summary: dict[str, dict[str, float]] = {}
    for stage in ("query_knowledge", "quality_checks", "row_total"):
        values = [float(row.get(stage, 0.0) or 0.0) for row in row_diagnostics]
        if not values:
            continue
        summary[stage] = {
            "min": round(min(values), 2),
            "avg": round(sum(values) / len(values), 2),
            "max": round(max(values), 2),
        }
    return summary


def run_quality_gate(config_path: Path) -> dict[str, object]:
    raw_config = _load_yaml(config_path)
    eval_cfg = _parse_eval_config(raw_config, config_path)
    settings = _build_settings(raw_config)
    warmup = warm_runtime(settings, force=True, include_reranker=True, include_llm=True)
    rows = _load_jsonl(eval_cfg.dataset_path)
    if getattr(eval_cfg, "max_rows", None) is not None:
        rows = rows[: int(eval_cfg.max_rows)]
    failures: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    row_diagnostics: list[dict[str, object]] = []

    for index, row in enumerate(rows, start=1):
        row_started = time.perf_counter()
        query_started = time.perf_counter()
        response: dict[str, object] | None = None
        query_ms = 0.0
        quality_ms = 0.0

        try:
            response = query_knowledge(
                settings=settings,
                query=str(row.get("question", "")),
                top_k=int(row.get("top_k", eval_cfg.top_k)),
                record_type=row.get("record_type"),
                filters=_as_list(row.get("filters")),
                include_answer=True,
                include_evidence=True,
                include_reasoning_steps=True,
                engine="direct",
                answer_mode=row.get("answer_mode") or eval_cfg.answer_mode,
            )
            query_ms = (time.perf_counter() - query_started) * 1000

            quality_started = time.perf_counter()
            quality = response.get("quality_checks")
            if not quality:
                quality = run_answer_quality_checks(
                    query=str(row.get("question", "")),
                    answer=str(response.get("answer") or ""),
                    contexts=response.get("results") or [],
                    evidence_bundle=response.get("evidence") or {},
                    reasoning_steps=response.get("reasoning_steps") or [],
                )
            quality_ms = (time.perf_counter() - quality_started) * 1000
            row_total_ms = (time.perf_counter() - row_started) * 1000

            row_timing = {
                "row": index,
                "query_knowledge": round(query_ms, 2),
                "quality_checks": round(quality_ms, 2),
                "row_total": round(row_total_ms, 2),
                "status": "ok",
            }
            row_diagnostics.append(row_timing)
            if not quality["passed"]:
                failures.append(
                    {
                        "row": index,
                        "question": row.get("question", ""),
                        "failed_checks": quality["failed_checks"],
                        "stage_timings_ms": row_timing,
                    }
                )
        except Exception as exc:
            query_ms = (time.perf_counter() - query_started) * 1000
            row_total_ms = (time.perf_counter() - row_started) * 1000
            row_timing = {
                "row": index,
                "query_knowledge": round(query_ms, 2),
                "quality_checks": round(quality_ms, 2),
                "row_total": round(row_total_ms, 2),
                "status": "error",
            }
            row_diagnostics.append(row_timing)
            if getattr(eval_cfg, "fail_on_error", False):
                raise
            errors.append(
                {
                    "row": index,
                    "question": row.get("question", ""),
                    "error": str(exc),
                    "stage_timings_ms": row_timing,
                }
            )

    passed = not failures and not errors and bool(warmup.get("ok", True))
    return {
        "dataset_path": str(eval_cfg.dataset_path),
        "samples": len(rows),
        "passed": passed,
        "failure_count": len(failures),
        "error_count": len(errors),
        "failures": failures,
        "errors": errors,
        "warmup": warmup,
        "stage_timings_ms": _summarize_stage_timings(row_diagnostics),
        "row_diagnostics": row_diagnostics,
    }


def main() -> None:
    parser = argparse.ArgumentParser(prog="run_reasoning_quality_gate")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    summary = run_quality_gate(config_path)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    raise SystemExit(0 if summary["passed"] else 1)


if __name__ == "__main__":
    main()
