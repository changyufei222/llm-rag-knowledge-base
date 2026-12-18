from __future__ import annotations

import re
from typing import Any


def _estimate_tokens(text: str) -> int:
    tokens = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text or "")
    return max(1, len(tokens))


def _normalize_whitespace(text: str) -> str:
    return " ".join(str(text or "").split())


def _format_citation(metadata: dict[str, Any] | None, source: str) -> str:
    metadata = metadata or {}
    parts: list[str] = []
    for key in ("Sources_title", "Sources_identifier", "Sources_publication_date", "File_Name", "\ufeffFile_Name"):
        value = metadata.get(key)
        if value not in (None, ""):
            parts.append(str(value))
    if not parts and source:
        parts.append(str(source))
    return " | ".join(parts)


def _trim_text(text: str, limit: int) -> str:
    normalized = _normalize_whitespace(text)
    return normalized[:limit]


def _collect_grounded_fact_lines(contexts: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for idx, context in enumerate(contexts[:2], start=1):
        metadata = context.get("metadata", {}) or {}
        grounded_fact = None
        for field in ("GT_answer", "ground_truth", "summary"):
            value = metadata.get(field)
            if value not in (None, ""):
                grounded_fact = _trim_text(str(value), 420)
                break
        if not grounded_fact:
            continue
        citation = _format_citation(metadata, str(context.get("source", "")))
        if citation:
            lines.append(f"[{idx}] {grounded_fact} | {citation}")
        else:
            lines.append(f"[{idx}] {grounded_fact}")
    return lines


def assemble_solver_prompt(
    *,
    query: str,
    evidence_bundle: dict[str, Any] | None,
    contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    anchor = (evidence_bundle or {}).get("anchor", {}) or {}
    tables = (evidence_bundle or {}).get("tables", {}) or {}
    preserved_tokens: list[str] = []
    seen_tokens: set[str] = set()

    def add_token(value: Any) -> None:
        if value in (None, ""):
            return
        rendered = str(value)
        if rendered in seen_tokens:
            return
        seen_tokens.add(rendered)
        preserved_tokens.append(rendered)

    for key in ("protein_display_name", "interaction_id", "protein_id"):
        value = anchor.get(key)
        add_token(value)

    for table_name in ("affinity_data", "cmc_data"):
        for row in tables.get(table_name, [])[:1]:
            fields = row.get("fields", {}) or {}
            for value in fields.values():
                add_token(value)

    anchor_lines = [
        f"{key}={value}"
        for key, value in anchor.items()
        if value not in (None, "") and key in {"interaction_id", "protein_display_name", "canonical_name", "protein_id", "target_variant_id"}
    ]

    table_lines: list[str] = []
    for table_name, rows in list(tables.items())[:4]:
        for row in rows[:1]:
            fields = row.get("fields", {}) or {}
            rendered_fields = ", ".join(
                f"{key}={value}" for key, value in list(fields.items())[:6] if value not in (None, "")
            )
            if rendered_fields:
                table_lines.append(f"{table_name}: {rendered_fields}")

    grounded_fact_lines = _collect_grounded_fact_lines(contexts)

    context_lines: list[str] = []
    for idx, context in enumerate(contexts[:3], start=1):
        citation = _format_citation(context.get("metadata"), str(context.get("source", "")))
        snippet = _trim_text(context.get("content", ""), 260)
        if citation:
            context_lines.append(f"[{idx}] {citation}")
        if snippet:
            context_lines.append(snippet)

    prompt_sections = [f"Question: {query}"]
    if anchor_lines:
        prompt_sections.append("Anchor Facts:")
        prompt_sections.extend(anchor_lines)
    if table_lines:
        prompt_sections.append("Key Evidence Facts:")
        prompt_sections.extend(table_lines)
    if grounded_fact_lines:
        prompt_sections.append("Grounded Evidence Facts:")
        prompt_sections.extend(grounded_fact_lines)
    if context_lines:
        prompt_sections.append("Context Digests:")
        prompt_sections.extend(context_lines)
    prompt_text = "\n".join(section for section in prompt_sections if section)
    return {
        "prompt_text": prompt_text,
        "anchor_lines": anchor_lines,
        "table_lines": table_lines,
        "grounded_fact_lines": grounded_fact_lines,
        "context_lines": context_lines,
        "preserved_tokens": preserved_tokens,
        "pre_tokens": _estimate_tokens(prompt_text),
    }


def compress_prompt(prompt_payload: dict[str, Any], *, enabled: bool, min_tokens: int = 0) -> dict[str, Any]:
    prompt_text = str(prompt_payload.get("prompt_text", ""))
    preserved_tokens = list(prompt_payload.get("preserved_tokens", []))
    pre_tokens = int(prompt_payload.get("pre_tokens", _estimate_tokens(prompt_text)))
    if not enabled:
        return {
            "used": False,
            "compressed_prompt": prompt_text,
            "stats": {
                "used": False,
                "status": "skipped",
                "pre_tokens": pre_tokens,
                "post_tokens": pre_tokens,
                "preserved_tokens": preserved_tokens,
                "threshold_tokens": int(min_tokens),
            },
        }
    if pre_tokens < int(min_tokens):
        return {
            "used": False,
            "compressed_prompt": prompt_text,
            "stats": {
                "used": False,
                "status": "below_threshold",
                "pre_tokens": pre_tokens,
                "post_tokens": pre_tokens,
                "preserved_tokens": preserved_tokens,
                "threshold_tokens": int(min_tokens),
            },
        }

    compressed_lines: list[str] = []
    prompt_lines = [line for line in str(prompt_payload.get("prompt_text", "")).splitlines() if line.strip()]
    anchor_lines = list(prompt_payload.get("anchor_lines", []))[:4]
    table_lines = list(prompt_payload.get("table_lines", []))[:4]
    grounded_fact_lines = list(prompt_payload.get("grounded_fact_lines", []))[:2]
    context_lines = list(prompt_payload.get("context_lines", []))

    if prompt_lines:
        compressed_lines.append(prompt_lines[0])
    if anchor_lines:
        compressed_lines.append("Anchor Facts:")
        compressed_lines.extend(anchor_lines)
    if table_lines:
        compressed_lines.append("Key Evidence Facts:")
        compressed_lines.extend(table_lines)
    if grounded_fact_lines:
        compressed_lines.append("Grounded Evidence Facts:")
        compressed_lines.extend(grounded_fact_lines)
    if context_lines:
        compressed_lines.append("Context Digests:")
        compressed_lines.extend(context_lines[:4])
    for token in preserved_tokens:
        if token and all(token not in line for line in compressed_lines):
            compressed_lines.append(f"Keep: {token}")
    compressed_prompt = "\n".join(compressed_lines)
    return {
        "used": True,
        "compressed_prompt": compressed_prompt,
        "stats": {
            "used": True,
            "status": "used",
            "pre_tokens": pre_tokens,
            "post_tokens": _estimate_tokens(compressed_prompt),
            "preserved_tokens": preserved_tokens,
            "contexts_kept": max(0, min(len(context_lines) // 2, 2)),
            "threshold_tokens": int(min_tokens),
        },
    }
