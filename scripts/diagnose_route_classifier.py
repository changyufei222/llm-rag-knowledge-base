from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb.config import Settings
from ragkb.eval.offline_eval import _as_list, _infer_record_type
from ragkb.retrieval.filters import parse_filters
from ragkb.retrieval.retriever import classify_query_route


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


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _expected_route(row: dict[str, Any]) -> str:
    tags = set(_as_list(row.get("tags")))
    if "interaction_card_v2" in tags:
        return "interaction-centered"
    if "protein_card_v2" in tags:
        return "protein-centered"
    return "unknown"


def _repair_interaction_intent(question: str, route: dict[str, Any]) -> tuple[dict[str, Any], str]:
    lowered = str(question or "").casefold()
    if any(pattern in lowered for pattern in INTERACTION_REPAIR_PATTERNS):
        repaired = dict(route)
        repaired.update(
            {
                "route": "interaction-centered",
                "query_center": "interaction",
                "record_type": "jsonl",
                "card_type": "interaction_card_v2",
            }
        )
        return repaired, "interaction_intent_pattern"
    return route, ""


def _write_outputs(output_dir: Path, details: list[dict[str, Any]], summary: dict[str, Any]) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "route_classifier_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "route_classifier_details.jsonl").open("w", encoding="utf-8") as handle:
        for row in details:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if details:
        with (output_dir / "route_classifier_details.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(details[0].keys()))
            writer.writeheader()
            writer.writerows(details)

    lines = ["# FBBP Route Classifier Diagnostic", ""]
    lines.append(f"- samples: `{summary['samples']}`")
    lines.append(f"- accuracy: `{summary['accuracy']}`")
    lines.append(f"- avg_latency_ms: `{summary['avg_latency_ms']}`")
    lines.extend(["", "## Expected x Predicted", ""])
    lines.append("| expected | predicted | count |")
    lines.append("|---|---|---:|")
    for item in summary["confusion"]:
        lines.append(f"| {item['expected']} | {item['predicted']} | {item['count']} |")
    lines.extend(["", "## By Tag", ""])
    lines.append("| tag_group | samples | accuracy |")
    lines.append("|---|---:|---:|")
    for item in summary["by_tag"]:
        lines.append(f"| {item['tag_group']} | {item['samples']} | {item['accuracy']} |")
    (output_dir / "route_classifier_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def diagnose(
    dataset_path: Path,
    output_dir: Path,
    max_rows: int | None = None,
    repair_interaction_intent: bool = False,
) -> dict[str, Any]:
    settings = Settings()
    rows = _load_jsonl(dataset_path)
    if max_rows is not None:
        rows = rows[:max_rows]

    details: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        question = str(row.get("question", "")).strip()
        filters = parse_filters(_as_list(row.get("filters")))
        record_type = str(row.get("record_type") or _infer_record_type(question, bool(filters)))
        expected = _expected_route(row)
        started = time.perf_counter()
        route = classify_query_route(question, settings=settings, record_type=record_type, filters=filters)
        default_route = dict(route)
        repair_reason = ""
        if repair_interaction_intent:
            route, repair_reason = _repair_interaction_intent(question, route)
        latency_ms = (time.perf_counter() - started) * 1000
        predicted = str(route.get("route") or "")
        details.append(
            {
                "id": idx,
                "expected_route": expected,
                "default_route": str(default_route.get("route") or ""),
                "predicted_route": predicted,
                "correct": expected == predicted,
                "repair_applied": bool(repair_reason),
                "repair_reason": repair_reason,
                "record_type": record_type,
                "tags": ", ".join(_as_list(row.get("tags"))),
                "latency_ms": round(latency_ms, 2),
                "query_center": route.get("query_center"),
                "card_type": route.get("card_type"),
                "question": question,
            }
        )

    total = len(details)
    correct = sum(1 for row in details if row["correct"])
    confusion_counter = Counter((row["expected_route"], row["predicted_route"]) for row in details)
    by_tag_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in details:
        tag_group = row["expected_route"]
        by_tag_rows[tag_group].append(row)

    summary = {
        "dataset": str(dataset_path),
        "repair_interaction_intent": repair_interaction_intent,
        "samples": total,
        "accuracy": round(correct / total, 4) if total else 0.0,
        "repair_applied_rows": sum(1 for row in details if row.get("repair_applied")),
        "avg_latency_ms": round(sum(float(row["latency_ms"]) for row in details) / total, 2) if total else None,
        "confusion": [
            {"expected": expected, "predicted": predicted, "count": count}
            for (expected, predicted), count in sorted(confusion_counter.items())
        ],
        "by_tag": [
            {
                "tag_group": tag,
                "samples": len(items),
                "accuracy": round(sum(1 for item in items if item["correct"]) / len(items), 4),
            }
            for tag, items in sorted(by_tag_rows.items())
        ],
    }
    _write_outputs(output_dir, details, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose FBBP route classifier on eval packs without DB access.")
    parser.add_argument("--dataset", default="data/eval_packs/semantic_abstract_eval_pack.jsonl")
    parser.add_argument("--output-dir", default="reports/retrieval_ablation/route_classifier_latest")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--repair-interaction-intent", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.is_absolute():
        dataset_path = REPO_ROOT / dataset_path
    output_dir = Path(args.output_dir)
    if not output_dir.is_absolute():
        output_dir = REPO_ROOT / output_dir

    summary = diagnose(
        dataset_path=dataset_path,
        output_dir=output_dir,
        max_rows=args.max_rows,
        repair_interaction_intent=args.repair_interaction_intent,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved route classifier diagnostic outputs to {output_dir}")


if __name__ == "__main__":
    main()
