from __future__ import annotations

from typing import Any, Callable

from ragkb.config import Settings
from ragkb.reasoning.display import resolve_protein_display_name
from ragkb.storage.pgvector_store import fetch_related_rows


def compact_metadata(metadata: dict[str, Any] | None) -> dict[str, Any]:
    metadata = metadata or {}
    preferred_keys = [
        "record_type",
        "chunk_strategy",
        "parent_chunk_id",
        "card_type",
        "query_center",
        "table_name",
        "protein_id",
        "interaction_id",
        "primary_key_value",
        "Scaffold_Category",
        "Targets_gene_name",
        "Targets_species_name",
        "Sources_title",
        "Sources_identifier",
        "Sources_publication_date",
        "File_Name",
        "Sequence_UniProt_ID",
        "Sequence_PDB_ID",
    ]
    compact: dict[str, Any] = {}
    for key in preferred_keys:
        value = metadata.get(key)
        if value not in (None, ""):
            compact[key] = value
    return compact


def format_context(context: dict[str, Any], excerpt_chars: int = 400) -> dict[str, Any]:
    content = str(context.get("content", ""))
    payload = {
        "source": context.get("source"),
        "chunk_id": context.get("chunk_id"),
        "score": context.get("score"),
        "excerpt": content[:excerpt_chars],
        "metadata": compact_metadata(context.get("metadata")),
    }
    if context.get("matched_content"):
        payload["matched_excerpt"] = str(context["matched_content"])[:excerpt_chars]
    return payload


def _normalize_field_name(name: str) -> str:
    normalized = name.strip().lstrip("-* ").strip().lower().replace(" ", "_")
    return normalized


def _parse_content_fields(content: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for raw_line in (content or "").splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        field_name = _normalize_field_name(key)
        rendered_value = value.strip()
        if field_name == "primary_key" and "=" in rendered_value:
            pk_field, pk_value = [part.strip() for part in rendered_value.split("=", 1)]
            fields[_normalize_field_name(pk_field)] = pk_value
            continue
        fields[field_name] = rendered_value
    return fields


def _collect_related_ids(metadata: dict[str, Any]) -> dict[str, list[str]]:
    related: dict[str, list[str]] = {}
    singular_map = {
        "interaction_ids": "interaction_id",
        "domain_ids": "domain_id",
        "target_variant_ids": "target_variant_id",
    }
    for field in ("protein_id", "interaction_id", "domain_id", "target_variant_id", "target_concept_id", "source_id"):
        value = metadata.get(field)
        if value not in (None, ""):
            related.setdefault(field, []).append(str(value))
    for plural_field, singular_field in singular_map.items():
        values = metadata.get(plural_field) or []
        if not isinstance(values, list):
            continue
        for value in values:
            if value not in (None, ""):
                related.setdefault(singular_field, []).append(str(value))
    return related


def _structured_row(row: dict[str, Any]) -> dict[str, Any]:
    metadata = row.get("metadata", {}) or {}
    return {
        "source": row.get("source"),
        "chunk_id": row.get("chunk_id"),
        "table_name": metadata.get("table_name"),
        "primary_key_field": metadata.get("primary_key_field"),
        "primary_key_value": metadata.get("primary_key_value"),
        "foreign_keys": metadata.get("foreign_keys", {}) or {},
        "fields": _parse_content_fields(str(row.get("content", ""))),
    }


def assemble_evidence_bundle(
    query: str,
    contexts: list[dict[str, Any]],
    settings: Settings,
    fetch_related_rows_fn: Callable[..., list[dict[str, Any]]] = fetch_related_rows,
) -> dict[str, Any] | None:
    if not contexts:
        return None

    anchor = contexts[0]
    metadata = anchor.get("metadata", {}) or {}
    anchor_fields = _parse_content_fields(str(anchor.get("content", "")))
    query_center = metadata.get("query_center")
    if not query_center:
        return None

    rows = fetch_related_rows_fn(
        settings=settings,
        related_ids=_collect_related_ids(metadata),
        limit=64,
    )
    tables: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        structured = _structured_row(row)
        table_name = str(structured.get("table_name") or "unknown")
        tables.setdefault(table_name, []).append(structured)

    return {
        "query": query,
        "route": f"{query_center}-centered",
        "query_center": query_center,
        "anchor": {
            "source": anchor.get("source"),
            "chunk_id": anchor.get("chunk_id"),
            "score": anchor.get("score"),
            "protein_id": metadata.get("protein_id") or anchor_fields.get("protein_id"),
            "interaction_id": metadata.get("interaction_id") or anchor_fields.get("interaction_id"),
            "domain_id": metadata.get("domain_id") or anchor_fields.get("domain_id"),
            "target_variant_id": metadata.get("target_variant_id"),
            "target_concept_id": metadata.get("target_concept_id"),
            "canonical_name": metadata.get("canonical_name") or anchor_fields.get("canonical_name"),
            "protein_display_name": resolve_protein_display_name(
                {
                    "protein_id": metadata.get("protein_id") or anchor_fields.get("protein_id"),
                    "protein_display_name": metadata.get("protein_display_name") or anchor_fields.get("protein_display_name"),
                    "canonical_name": metadata.get("canonical_name") or anchor_fields.get("canonical_name"),
                    "protein_name": metadata.get("protein_name") or anchor_fields.get("protein_name"),
                    "display_name": metadata.get("display_name") or anchor_fields.get("display_name"),
                }
            ),
            "domain_name": anchor_fields.get("domain_name"),
        },
        "cards": [
            {
                "source": context.get("source"),
                "chunk_id": context.get("chunk_id"),
                "score": context.get("score"),
                "metadata": compact_metadata(context.get("metadata")),
            }
            for context in contexts
        ],
        "tables": tables,
    }
