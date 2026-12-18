from __future__ import annotations

import json
from collections import OrderedDict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
SMOKE_PATH = REPO_ROOT / "data" / "eval_template.jsonl"
RAG_READY_ROOT = REPO_ROOT / "data" / "schema_tables_rag_ready"
INTERACTION_CARDS_V2 = RAG_READY_ROOT / "interaction_cards_v2.jsonl"
PROTEIN_CARDS_V2 = RAG_READY_ROOT / "protein_cards_v2.jsonl"
OUTPUT_ROOT = REPO_ROOT / "data" / "eval_packs"
SMOKE_TARGET = 25
FORMAL_TARGET = 120
EXTENDED_TARGET = 300


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            rows.append(payload)
    return rows


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rendered = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
    path.write_text(rendered + "\n", encoding="utf-8")


def _normalize_tags(raw_tags: Any) -> list[str]:
    if isinstance(raw_tags, list):
        return [str(tag).strip() for tag in raw_tags if str(tag).strip()]
    if isinstance(raw_tags, str):
        return [tag.strip() for tag in raw_tags.split(",") if tag.strip()]
    return []


def _dedupe_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for row in rows:
        key = json.dumps(
            {
                "question": row.get("question"),
                "record_type": row.get("record_type"),
                "expected_answer_contains": row.get("expected_answer_contains"),
                "expected_source_contains": row.get("expected_source_contains"),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)
    return deduped


def _extract_lines(content: str) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for raw_line in str(content or "").splitlines():
        line = raw_line.strip()
        if not line.startswith("- ") or ":" not in line:
            continue
        key, value = line[2:].split(":", 1)
        mapping[key.strip()] = value.strip()
    return mapping


def _interaction_question_rows(limit: int = 36) -> list[dict[str, Any]]:
    rows = _load_jsonl(INTERACTION_CARDS_V2)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        metadata = row.get("metadata") or {}
        lines = _extract_lines(row.get("content", ""))
        interaction_id = str(metadata.get("interaction_id") or "").strip()
        canonical_name = str(lines.get("Canonical Name") or metadata.get("canonical_name") or "").strip()
        domain_name = str(lines.get("Domain Name") or "").strip()
        scaffold_type = str(lines.get("Scaffold Type") or "").strip()
        affinity_value = str(lines.get("INT-00001") or lines.get(interaction_id) or lines.get("Interaction ID") or "").strip()
        source_name = str(row.get("source") or "").strip()
        if not interaction_id or not canonical_name or not domain_name:
            continue
        question_specs = [
            {
                "question": f"What does interaction {interaction_id} report about protein {canonical_name} and domain {domain_name}? Summarize the grounded interaction context concisely.",
                "ground_truth": f"Interaction {interaction_id} connects protein {canonical_name} with domain {domain_name} in the current FBBP formal knowledge base.",
                "expected_answer_contains": [interaction_id, canonical_name],
                "tags": ["fbbp_formal", "interaction_card_v2", "csv", "formal_eval", "interaction_identity"],
            },
            {
                "question": f"For interaction {interaction_id}, which scaffold type is reported together with protein {canonical_name}?",
                "ground_truth": f"Interaction {interaction_id} is associated with protein {canonical_name} and scaffold type {scaffold_type or 'unknown'}.",
                "expected_answer_contains": [interaction_id, canonical_name] + ([scaffold_type] if scaffold_type else []),
                "tags": ["fbbp_formal", "interaction_card_v2", "csv", "formal_eval", "interaction_scaffold"],
            },
        ]
        for spec in question_specs:
            outputs.append(
                {
                    "question": spec["question"],
                    "record_type": "csv",
                    "ground_truth": spec["ground_truth"],
                    "expected_answer_contains": spec["expected_answer_contains"],
                    "expected_source_contains": [source_name],
                    "tags": spec["tags"],
                }
            )
            if len(outputs) >= limit:
                return outputs
    return outputs


def _protein_question_rows(limit: int = 24) -> list[dict[str, Any]]:
    rows = _load_jsonl(PROTEIN_CARDS_V2)
    outputs: list[dict[str, Any]] = []
    for row in rows:
        metadata = row.get("metadata") or {}
        lines = _extract_lines(row.get("content", ""))
        protein_id = str(metadata.get("protein_id") or "").strip()
        canonical_name = str(lines.get("Canonical Name") or metadata.get("canonical_name") or "").strip()
        organism = str(lines.get("Organism") or "").strip()
        sequence = str(lines.get("Sequence") or "").strip()
        source_name = str(row.get("source") or "").strip()
        if not protein_id or not canonical_name:
            continue
        question_specs = [
            {
                "question": f"Give a grounded summary of protein {canonical_name} ({protein_id}) from the current FBBP formal knowledge base, including identity context.",
                "ground_truth": f"Protein {canonical_name} ({protein_id}) is a tracked FBBP protein entry in the current formal knowledge base.",
                "expected_answer_contains": [protein_id, canonical_name],
                "tags": ["fbbp_formal", "protein_card_v2", "csv", "formal_eval", "protein_identity"],
            },
            {
                "question": f"Which organism is reported for protein {canonical_name} ({protein_id}) in the current FBBP formal knowledge base?",
                "ground_truth": f"Protein {canonical_name} ({protein_id}) is reported for organism {organism or 'unknown'}.",
                "expected_answer_contains": [protein_id, canonical_name] + ([organism] if organism else []),
                "tags": ["fbbp_formal", "protein_card_v2", "csv", "formal_eval", "protein_organism"],
            },
        ]
        for spec in question_specs:
            outputs.append(
                {
                    "question": spec["question"],
                    "record_type": "csv",
                    "ground_truth": spec["ground_truth"],
                    "expected_answer_contains": spec["expected_answer_contains"],
                    "expected_source_contains": [source_name],
                    "tags": spec["tags"],
                }
            )
            if len(outputs) >= limit:
                return outputs
    return outputs


def build_formal_eval_pack(output_root: Path = OUTPUT_ROOT) -> dict[str, str]:
    smoke_rows = _load_jsonl(SMOKE_PATH)
    smoke_rows = smoke_rows[:SMOKE_TARGET]
    formal_rows = _dedupe_rows(
        _interaction_question_rows(limit=80) + _protein_question_rows(limit=40)
    )[:FORMAL_TARGET]
    extended_rows = _dedupe_rows(
        _interaction_question_rows(limit=200) + _protein_question_rows(limit=100)
    )[:EXTENDED_TARGET]
    combined_rows = _dedupe_rows(smoke_rows + extended_rows)

    smoke_jsonl = output_root / "smoke_regression_eval.jsonl"
    formal_jsonl = output_root / "formal_eval_pack.jsonl"
    extended_jsonl = output_root / "extended_eval_pack.jsonl"
    combined_jsonl = output_root / "combined_eval_pack.jsonl"
    manifest_json = output_root / "formal_eval_pack_manifest.json"

    _write_jsonl(smoke_jsonl, smoke_rows)
    _write_jsonl(formal_jsonl, formal_rows)
    _write_jsonl(extended_jsonl, extended_rows)
    _write_jsonl(combined_jsonl, combined_rows)

    formal_tags = sorted({tag for row in formal_rows for tag in _normalize_tags(row.get("tags"))})
    formal_record_types = sorted({str(row.get("record_type") or "unknown") for row in formal_rows})
    extended_tags = sorted({tag for row in extended_rows for tag in _normalize_tags(row.get("tags"))})
    extended_record_types = sorted({str(row.get("record_type") or "unknown") for row in extended_rows})
    manifest = OrderedDict(
        [
            ("schema_version", "fbbp.rag.formal_eval_pack.v3"),
            ("smoke_samples", len(smoke_rows)),
            ("formal_samples", len(formal_rows)),
            ("extended_samples", len(extended_rows)),
            ("combined_samples", len(combined_rows)),
            ("formal_record_types", formal_record_types),
            ("formal_tags", formal_tags),
            ("extended_record_types", extended_record_types),
            ("extended_tags", extended_tags),
            (
                "sources",
                {
                    "smoke": str(SMOKE_PATH.relative_to(REPO_ROOT)),
                    "interaction_cards_v2": str(INTERACTION_CARDS_V2.relative_to(REPO_ROOT)),
                    "protein_cards_v2": str(PROTEIN_CARDS_V2.relative_to(REPO_ROOT)),
                },
            ),
        ]
    )
    manifest_json.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "smoke_jsonl": str(smoke_jsonl),
        "formal_jsonl": str(formal_jsonl),
        "extended_jsonl": str(extended_jsonl),
        "combined_jsonl": str(combined_jsonl),
        "manifest_json": str(manifest_json),
    }


def main() -> None:
    outputs = build_formal_eval_pack()
    print(json.dumps(outputs, ensure_ascii=False))


if __name__ == "__main__":
    main()
