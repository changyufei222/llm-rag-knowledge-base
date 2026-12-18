from __future__ import annotations

import csv
import json
import re
import time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List

from ragkb.answer.generator import REFUSAL_ANSWER, build_answer
from ragkb.config import Settings
from ragkb.retrieval.filters import parse_filters
from ragkb.retrieval.retriever import retrieve
from ragkb.search_payloads import assemble_evidence_bundle
from ragkb.utils.logging import get_logger

try:
    import yaml
except Exception as exc:  # pragma: no cover
    raise RuntimeError("Install PyYAML to use ragkb eval: pip install pyyaml") from exc


logger = get_logger(__name__)
_MISSING_VALUES = {"", "tbd", "na", "n/a", "none", "null"}


@dataclass
class EvalConfig:
    dataset_path: Path
    output_dir: Path
    top_k: int = 5
    answer_mode: str | None = "extractive"
    include_evidence: bool = False
    include_evidence_bundle: bool = True
    fail_on_error: bool = False
    max_rows: int | None = None


def run_eval(config_path: str) -> Dict[str, Any]:
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(str(config_file))

    raw = _load_yaml(config_file)
    eval_cfg = _parse_eval_config(raw, config_file)
    settings = Settings()

    if not eval_cfg.dataset_path.exists():
        raise FileNotFoundError(
            f"Eval dataset not found: {eval_cfg.dataset_path}. Update eval.dataset_path in {config_file}."
        )

    rows = _load_jsonl(eval_cfg.dataset_path)
    if eval_cfg.max_rows is not None:
        rows = rows[: eval_cfg.max_rows]

    eval_cfg.output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Running offline eval on %s samples", len(rows))

    results: List[Dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        try:
            results.append(_evaluate_row(idx=idx, row=row, settings=settings, eval_cfg=eval_cfg))
        except Exception as exc:
            if eval_cfg.fail_on_error:
                raise
            logger.warning("Eval row %s failed: %s", idx, exc)
            results.append(
                {
                    "id": idx,
                    "question": str(row.get("question", "")),
                    "record_type": str(row.get("record_type", "")),
                    "tags": ", ".join(_as_list(row.get("tags"))),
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
            )

    summary = _summarize(results, eval_cfg)
    _write_outputs(results, summary, eval_cfg)
    logger.info("Saved offline eval outputs to %s", eval_cfg.output_dir)
    return summary


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Invalid config format in {path}")
    return data


def _parse_eval_config(raw: Dict[str, Any], config_file: Path) -> EvalConfig:
    eval_raw = raw.get("eval") or {}
    retrieval_raw = raw.get("retrieval") or {}

    dataset_path = _resolve_path(
        config_file,
        str(eval_raw.get("dataset_path", "../data/eval_template.jsonl")),
    )
    output_dir = _resolve_path(
        config_file,
        str(eval_raw.get("output_dir", "../reports/latest")),
    )
    top_k = int(eval_raw.get("top_k", retrieval_raw.get("top_k", 5)))

    return EvalConfig(
        dataset_path=dataset_path,
        output_dir=output_dir,
        top_k=top_k,
        answer_mode=eval_raw.get("answer_mode", "extractive"),
        include_evidence=bool(eval_raw.get("include_evidence", False)),
        include_evidence_bundle=bool(eval_raw.get("include_evidence_bundle", True)),
        fail_on_error=bool(eval_raw.get("fail_on_error", False)),
        max_rows=int(eval_raw["max_rows"]) if eval_raw.get("max_rows") is not None else None,
    )


def _resolve_path(config_file: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (config_file.parent / path).resolve()


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Each JSONL row must be an object: {path}")
            rows.append(row)
    return rows


def _evaluate_row(idx: int, row: Dict[str, Any], settings: Settings, eval_cfg: EvalConfig) -> Dict[str, Any]:
    question = str(row.get("question", "")).strip()
    if not question:
        raise ValueError("Missing question")

    filters = parse_filters(_as_list(row.get("filters")))
    forced_record_type = row.get("record_type")
    record_type = forced_record_type or _infer_record_type(question, bool(filters))
    top_k = int(row.get("top_k", eval_cfg.top_k))

    row_settings = replace(settings)
    row_settings.answer_mode = str(row.get("answer_mode") or eval_cfg.answer_mode or settings.answer_mode)
    row_settings.evidence_mode = "table" if _as_bool(row.get("include_evidence"), eval_cfg.include_evidence) else "none"

    started = time.perf_counter()
    contexts = retrieve(
        question,
        top_k=top_k,
        settings=row_settings,
        record_type=record_type,
        filters=filters,
    )
    evidence_bundle = assemble_evidence_bundle(question, contexts, row_settings) if eval_cfg.include_evidence_bundle else None
    answer = build_answer(question, contexts, row_settings, evidence_bundle=evidence_bundle)
    latency_ms = (time.perf_counter() - started) * 1000

    ground_truth = str(row.get("ground_truth", "")).strip()
    expected_answer_contains = _as_list(row.get("expected_answer_contains"))
    expected_source_contains = _as_list(row.get("expected_source_contains"))
    source_texts = [_context_source_text(context) for context in contexts]
    top_score = contexts[0].get("score") if contexts else None

    return {
        "id": idx,
        "question": question,
        "record_type": record_type,
        "tags": ", ".join(_as_list(row.get("tags"))),
        "answer_found": answer != REFUSAL_ANSWER,
        "context_count": len(contexts),
        "top_score": _as_float(top_score),
        "latency_ms": round(latency_ms, 2),
        "gt_char_f1": _char_f1(answer, ground_truth),
        "answer_keyword_hit_rate": _keyword_hit_rate(answer, expected_answer_contains),
        "source_hit_rate": _keyword_hit_rate("\n".join(source_texts), expected_source_contains),
        "error": "",
        "answer_preview": _preview(answer),
        "answer": answer,
        "sources": source_texts,
    }


def _as_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    return [text] if text else []


def _infer_record_type(question: str, has_filters: bool) -> str:
    if has_filters:
        return "csv"

    q = question.lower()
    doc_hints = [
        "定义",
        "方法",
        "流程",
        "步骤",
        "架构",
        "指标",
        "背景",
        "研究",
        "分析",
        "原理",
        "how",
        "method",
        "pipeline",
    ]
    if any(hint in q for hint in doc_hints):
        return "doc"

    struct_hints = [
        "scaffold",
        "affinity",
        "pdb",
        "uniprot",
        "sequence",
        "organism",
        "target",
        "gene",
        "resolution",
        "mw",
        "length",
        "ptm",
        "tag",
        "knottin",
    ]
    if any(hint in q for hint in struct_hints):
        return "csv"

    return "csv"


def _as_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _as_float(value: Any) -> float | None:
    try:
        return round(float(value), 4)
    except Exception:
        return None


def _normalize_text(text: str) -> str:
    normalized = []
    for ch in text.casefold():
        if ch.isalnum() or "\u4e00" <= ch <= "\u9fff":
            normalized.append(ch)
    return "".join(normalized)


def _char_f1(prediction: str, ground_truth: str) -> float | None:
    normalized_gt = _normalize_text(ground_truth)
    if not normalized_gt or normalized_gt in _MISSING_VALUES:
        return None
    normalized_pred = _normalize_text(prediction)
    if not normalized_pred:
        return 0.0

    pred_counter = Counter(normalized_pred)
    gt_counter = Counter(normalized_gt)
    overlap = sum((pred_counter & gt_counter).values())
    if overlap == 0:
        return 0.0

    precision = overlap / max(1, len(normalized_pred))
    recall = overlap / max(1, len(normalized_gt))
    return round(2 * precision * recall / (precision + recall), 4)


def _keyword_hit_rate(text: str, keywords: Iterable[str]) -> float | None:
    keyword_list = [item for item in keywords if item]
    if not keyword_list:
        return None
    normalized_text = _normalize_text(text)
    if not normalized_text:
        return 0.0
    hits = 0
    for keyword in keyword_list:
        if _normalize_text(keyword) in normalized_text:
            hits += 1
    return round(hits / len(keyword_list), 4)


def _context_source_text(context: Dict[str, Any]) -> str:
    metadata = context.get("metadata", {}) or {}
    parts = [
        str(context.get("source", "")),
        str(metadata.get("Sources_title", "")),
        str(metadata.get("Sources_identifier", "")),
        str(metadata.get("File_Name", metadata.get("\ufeffFile_Name", ""))),
    ]
    return " | ".join(part for part in parts if part and part != "None")


def _preview(text: str, limit: int = 180) -> str:
    compact = re.sub(r"\s+", " ", text).strip()
    return compact[:limit]


def _summarize(results: List[Dict[str, Any]], eval_cfg: EvalConfig) -> Dict[str, Any]:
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

    summary = {
        "samples": total,
        "answer_rate": round(answer_found / total, 4) if total else 0.0,
        "error_rate": round(errors / total, 4) if total else 0.0,
        "dataset_path": str(eval_cfg.dataset_path),
        "output_dir": str(eval_cfg.output_dir),
        "routes": dict(route_counter),
    }
    for key, values in numeric_fields.items():
        if values:
            summary[key] = round(sum(values) / len(values), 4)
        else:
            summary[key] = None
    return summary


def _write_outputs(results: List[Dict[str, Any]], summary: Dict[str, Any], eval_cfg: EvalConfig) -> None:
    from ragkb.eval.reporting import write_offline_eval_outputs

    write_offline_eval_outputs(
        results=results,
        summary=summary,
        dataset_path=eval_cfg.dataset_path,
        output_dir=eval_cfg.output_dir,
    )


def _format_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def _to_markdown_table(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    if not rows:
        return "| note |\n|---|\n| No rows |"
    header = "| " + " | ".join(columns) + " |"
    divider = "|" + "|".join(["---"] * len(columns)) + "|"
    body = []
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            text = _format_value(value).replace("\n", " ").replace("|", "/")
            values.append(text)
        body.append("| " + " | ".join(values) + " |")
    return "\n".join([header, divider, *body])
