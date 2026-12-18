from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


DEFAULT_METRICS = [
    "answer_found",
    "source_hit_rate",
    "answer_keyword_hit_rate",
    "chunk_hit_rate",
]


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _metric_value(row: dict[str, Any], metric: str) -> float | None:
    if metric == "answer_found":
        return 1.0 if row.get("answer_found") else 0.0
    value = row.get(metric)
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lower = int(pos)
    upper = min(lower + 1, len(ordered) - 1)
    if lower == upper:
        return ordered[lower]
    weight = pos - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def _summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": round(mean(values), 4) if values else float("nan"),
        "ci_low": round(_percentile(values, 0.025), 4),
        "ci_high": round(_percentile(values, 0.975), 4),
    }


def _bootstrap_variant_ci(
    by_variant_id: dict[str, dict[str, dict[str, Any]]],
    ids_by_variant: dict[str, list[str]],
    metrics: list[str],
    *,
    iterations: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    for variant, rows_by_id in sorted(by_variant_id.items()):
        ids = ids_by_variant[variant]
        for metric in metrics:
            observed_values = [
                value
                for sample_id in ids
                if (value := _metric_value(rows_by_id[sample_id], metric)) is not None
            ]
            if not observed_values:
                continue
            boot_means: list[float] = []
            valid_ids = [sample_id for sample_id in ids if _metric_value(rows_by_id[sample_id], metric) is not None]
            for _ in range(iterations):
                sampled = [rng.choice(valid_ids) for _ in valid_ids]
                boot_means.append(mean(_metric_value(rows_by_id[sample_id], metric) for sample_id in sampled))  # type: ignore[arg-type]
            ci = _summarize(boot_means)
            summaries.append(
                {
                    "kind": "variant_ci",
                    "variant": variant,
                    "baseline": "",
                    "metric": metric,
                    "samples": len(valid_ids),
                    "observed": round(mean(observed_values), 4),
                    "mean": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "prob_gt_0": "",
                }
            )
    return summaries


def _bootstrap_paired_diffs(
    by_variant_id: dict[str, dict[str, dict[str, Any]]],
    metrics: list[str],
    *,
    target: str,
    baselines: list[str],
    iterations: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    summaries: list[dict[str, Any]] = []
    target_rows = by_variant_id.get(target, {})
    for baseline in baselines:
        baseline_rows = by_variant_id.get(baseline, {})
        paired_ids = sorted(set(target_rows) & set(baseline_rows), key=lambda value: int(value) if value.isdigit() else value)
        if not paired_ids:
            continue
        for metric in metrics:
            valid_ids = [
                sample_id
                for sample_id in paired_ids
                if _metric_value(target_rows[sample_id], metric) is not None
                and _metric_value(baseline_rows[sample_id], metric) is not None
            ]
            if not valid_ids:
                continue
            observed_diffs = [
                _metric_value(target_rows[sample_id], metric) - _metric_value(baseline_rows[sample_id], metric)  # type: ignore[operator]
                for sample_id in valid_ids
            ]
            boot_means: list[float] = []
            for _ in range(iterations):
                sampled = [rng.choice(valid_ids) for _ in valid_ids]
                boot_means.append(
                    mean(
                        _metric_value(target_rows[sample_id], metric)
                        - _metric_value(baseline_rows[sample_id], metric)  # type: ignore[operator]
                        for sample_id in sampled
                    )
                )
            ci = _summarize(boot_means)
            summaries.append(
                {
                    "kind": "paired_diff",
                    "variant": target,
                    "baseline": baseline,
                    "metric": metric,
                    "samples": len(valid_ids),
                    "observed": round(mean(observed_diffs), 4),
                    "mean": ci["mean"],
                    "ci_low": ci["ci_low"],
                    "ci_high": ci["ci_high"],
                    "prob_gt_0": round(sum(1 for value in boot_means if value > 0) / len(boot_means), 4),
                }
            )
    return summaries


def _write_outputs(rows: list[dict[str, Any]], output_dir: Path, *, source_path: Path, iterations: int, seed: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_json = {
        "source_details": str(source_path),
        "iterations": iterations,
        "seed": seed,
        "rows": rows,
    }
    (output_dir / "bootstrap_ci_summary.json").write_text(
        json.dumps(summary_json, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (output_dir / "bootstrap_ci_summary.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "kind",
                "variant",
                "baseline",
                "metric",
                "samples",
                "observed",
                "mean",
                "ci_low",
                "ci_high",
                "prob_gt_0",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Retrieval Ablation Bootstrap CI",
        "",
        f"- Source details: `{source_path}`",
        f"- Iterations: `{iterations}`",
        f"- Seed: `{seed}`",
        "",
        "## Variant Means",
        "",
        "| variant | metric | observed | bootstrap mean | 95% CI | samples |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["kind"] != "variant_ci":
            continue
        lines.append(
            f"| {row['variant']} | {row['metric']} | {row['observed']} | {row['mean']} | "
            f"[{row['ci_low']}, {row['ci_high']}] | {row['samples']} |"
        )
    lines.extend(
        [
            "",
            "## Paired Differences",
            "",
            "| comparison | metric | observed diff | bootstrap mean diff | 95% CI | P(diff > 0) | samples |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in rows:
        if row["kind"] != "paired_diff":
            continue
        lines.append(
            f"| {row['variant']} - {row['baseline']} | {row['metric']} | {row['observed']} | {row['mean']} | "
            f"[{row['ci_low']}, {row['ci_high']}] | {row['prob_gt_0']} | {row['samples']} |"
        )
    (output_dir / "bootstrap_ci_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bootstrap confidence intervals for retrieval ablation details.")
    parser.add_argument("--details", required=True, help="Path to retrieval_ablation_details.jsonl.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20260519)
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS)
    parser.add_argument("--target", default="hybrid")
    parser.add_argument("--baselines", nargs="+", default=["bm25", "dense"])
    args = parser.parse_args()

    details_path = Path(args.details)
    output_dir = Path(args.output_dir)
    rows = _load_jsonl(details_path)
    by_variant_id: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    ids_by_variant: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        variant = str(row.get("variant", ""))
        sample_id = str(row.get("id", ""))
        if not variant or not sample_id:
            continue
        by_variant_id[variant][sample_id] = row
        ids_by_variant[variant].append(sample_id)

    rng = random.Random(args.seed)
    summary_rows = _bootstrap_variant_ci(
        by_variant_id,
        ids_by_variant,
        args.metrics,
        iterations=args.iterations,
        rng=rng,
    )
    summary_rows.extend(
        _bootstrap_paired_diffs(
            by_variant_id,
            args.metrics,
            target=args.target,
            baselines=args.baselines,
            iterations=args.iterations,
            rng=rng,
        )
    )
    _write_outputs(summary_rows, output_dir, source_path=details_path, iterations=args.iterations, seed=args.seed)
    print(json.dumps({"output_dir": str(output_dir), "rows": len(summary_rows)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
