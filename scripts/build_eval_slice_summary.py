from __future__ import annotations

import json
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
REPORT_ROOT = REPO_ROOT / "reports" / "latest"
DEFAULT_RESULTS_PATH = REPORT_ROOT / "offline_eval_results.jsonl"
FORMAL_RESULTS_PATH = REPO_ROOT / "reports" / "formal_eval" / "latest" / "offline_eval_results.jsonl"


def _mean(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if isinstance(row.get(key), (int, float))]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _rate(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [1.0 if row.get(key) else 0.0 for row in rows if key in row]
    if not values:
        return None
    return round(sum(values) / len(values), 4)


def _load_results(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        payload = json.loads(line)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _tag_list(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(tag).strip() for tag in raw_tags if str(tag).strip()]
    if isinstance(raw_tags, str):
        return [tag.strip() for tag in raw_tags.split(",") if tag.strip()]
    return []


def _slice_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "samples": len(rows),
        "answer_rate": _rate(rows, "answer_found"),
        "error_rate": round(sum(1 for row in rows if row.get("error")) / len(rows), 4) if rows else None,
        "avg_context_count": _mean(rows, "context_count"),
        "avg_top_score": _mean(rows, "top_score"),
        "avg_latency_ms": _mean(rows, "latency_ms"),
        "avg_gt_char_f1": _mean(rows, "gt_char_f1"),
        "avg_answer_keyword_hit_rate": _mean(rows, "answer_keyword_hit_rate"),
        "avg_source_hit_rate": _mean(rows, "source_hit_rate"),
    }


def build_eval_slice_summary(
    results_path: Path = DEFAULT_RESULTS_PATH,
    output_root: Path = REPORT_ROOT,
) -> dict[str, str]:
    rows = _load_results(results_path)
    output_root.mkdir(parents=True, exist_ok=True)

    record_type_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tag_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        record_type_groups[str(row.get("record_type") or "unknown")].append(row)
        for tag in _tag_list(row.get("tags")):
            tag_groups[tag].append(row)

    summary = {
        "schema_version": "fbbp.rag.eval_slices.v1",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "results_path": str(results_path),
        "overall": _slice_metrics(rows),
        "by_record_type": {name: _slice_metrics(group) for name, group in sorted(record_type_groups.items())},
        "by_tag": {name: _slice_metrics(group) for name, group in sorted(tag_groups.items())},
    }

    json_path = output_root / "offline_eval_slice_summary.json"
    md_path = output_root / "offline_eval_slice_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Offline Eval Slice Summary",
        "",
        f"- samples: {summary['overall'].get('samples', 0)}",
        f"- results path: `{results_path}`",
        "",
        "## By Record Type",
        "",
        "| Slice | Samples | Answer Rate | Source Hit | Avg Latency ms |",
        "|---|---|---|---|---|",
    ]
    for name, metrics in summary["by_record_type"].items():
        lines.append(
            f"| {name} | {metrics.get('samples', 0)} | {metrics.get('answer_rate', 'n/a')} | {metrics.get('avg_source_hit_rate', 'n/a')} | {metrics.get('avg_latency_ms', 'n/a')} |"
        )
    lines.extend(
        [
            "",
            "## By Tag",
            "",
            "| Tag | Samples | Answer Keyword Hit | Source Hit | Avg Top Score |",
            "|---|---|---|---|---|",
        ]
    )
    for name, metrics in summary["by_tag"].items():
        lines.append(
            f"| {name} | {metrics.get('samples', 0)} | {metrics.get('avg_answer_keyword_hit_rate', 'n/a')} | {metrics.get('avg_source_hit_rate', 'n/a')} | {metrics.get('avg_top_score', 'n/a')} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"summary_json": str(json_path), "summary_md": str(md_path)}


def main() -> None:
    outputs = build_eval_slice_summary()
    print(json.dumps(outputs, ensure_ascii=False))


if __name__ == "__main__":
    main()
