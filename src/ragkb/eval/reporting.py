from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[3]


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _to_markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return "| note |\n|---|\n| No rows |"
    header = "| " + " | ".join(columns) + " |"
    divider = "|" + "|".join(["---"] * len(columns)) + "|"
    body: list[str] = []
    for row in rows:
        values = []
        for column in columns:
            text = _format_value(row.get(column, "")).replace("\n", " ").replace("|", "/")
            values.append(text)
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, divider, *body])


def write_metric_plot(metrics: dict[str, Any], output_path: Path, title: str) -> None:
    numeric_rows = []
    for key, value in metrics.items():
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric_rows.append((key, float(value)))
    if not numeric_rows:
        return

    frame = pd.DataFrame(numeric_rows, columns=["metric", "value"])
    plt.figure(figsize=(9, 4.5))
    plt.bar(frame["metric"], frame["value"], color="#2563eb")
    plt.title(title)
    plt.ylabel("value")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def write_offline_eval_outputs(
    results: list[dict[str, Any]],
    summary: dict[str, Any],
    dataset_path: Path,
    output_dir: Path,
) -> None:
    detailed_jsonl = output_dir / "offline_eval_results.jsonl"
    csv_path = output_dir / "offline_eval_results.csv"
    md_path = output_dir / "offline_eval_results.md"
    summary_md_path = output_dir / "offline_eval_summary.md"
    summary_json_path = output_dir / "offline_eval_summary.json"
    summary_png_path = output_dir / "offline_eval_summary.png"

    rendered_summary = dict(summary)
    if rendered_summary.get("dataset_path"):
        rendered_summary["dataset_path"] = _display_path(Path(str(rendered_summary["dataset_path"])))
    if rendered_summary.get("output_dir"):
        rendered_summary["output_dir"] = _display_path(Path(str(rendered_summary["output_dir"])))

    with detailed_jsonl.open("w", encoding="utf-8") as handle:
        for row in results:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    csv_rows = [
        {
            "id": row["id"],
            "question": row["question"],
            "record_type": row["record_type"],
            "tags": row["tags"],
            "answer_found": row["answer_found"],
            "context_count": row["context_count"],
            "top_score": row["top_score"],
            "latency_ms": row["latency_ms"],
            "gt_char_f1": row["gt_char_f1"],
            "answer_keyword_hit_rate": row["answer_keyword_hit_rate"],
            "source_hit_rate": row["source_hit_rate"],
            "error": row["error"],
            "answer_preview": row["answer_preview"],
        }
        for row in results
    ]
    fieldnames = list(csv_rows[0].keys()) if csv_rows else ["id", "question"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    md_table = _to_markdown_table(csv_rows, fieldnames)
    md_path.write_text("# Offline Eval Results\n\n" + md_table + "\n", encoding="utf-8")

    summary_lines = [
        "# Offline Eval Summary",
        "",
        f"Dataset: `{_display_path(dataset_path)}`",
        f"Output: `{_display_path(output_dir)}`",
        "",
        "## Metrics",
        "",
        _to_markdown_table(
            [{"metric": key, "value": _format_value(value)} for key, value in rendered_summary.items() if key != "routes"],
            ["metric", "value"],
        ),
        "",
        "## Route Distribution",
        "",
        _to_markdown_table(
            [{"record_type": key, "count": value} for key, value in summary.get("routes", {}).items()],
            ["record_type", "count"],
        ),
    ]
    summary_md_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    summary_json_path.write_text(json.dumps(rendered_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    write_metric_plot(
        {
            key: value
            for key, value in rendered_summary.items()
            if key
            in {
                "answer_rate",
                "error_rate",
                "avg_context_count",
                "avg_top_score",
                "avg_latency_ms",
                "avg_gt_char_f1",
                "avg_answer_keyword_hit_rate",
                "avg_source_hit_rate",
            }
        },
        summary_png_path,
        title="Offline Eval Summary",
    )
