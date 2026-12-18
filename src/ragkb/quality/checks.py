from __future__ import annotations

import re
from typing import Any, Iterable

from ragkb.answer.generator import _extract_document_constraints
from ragkb.quality.claim_verifier import verify_claim_evidence


REQUIRED_REASONING_STEPS = {
    "planner",
    "anchor_resolution",
    "worker_evidence_fetch",
    "solver_synthesis",
    "quality_checks",
}
_DOCUMENT_RECORD_TYPES = {"doc", "docx", "pdf", "text"}
_CITATION_HINTS = ("source itself", "source title", "source identifier", "publication timing", "publication date", "citation")
_UNCERTAINTY_HINTS = ("conflict", "conflicting", "uncertain", "disagree", "不同", "冲突", "不一致")
_AFFINITY_HINTS = ("affinity", "kd", "ki", "ic50", "ec50", "亲和力")
_DEVELOPABILITY_HINTS = ("developability", "cmc", "stability", "expression", "oral", "开发性")
_CONFLICT_TRACKED_FIELDS = {
    "affinity_data": {"value", "unit", "determination_method"},
    "cmc_data": {"expression_system", "oral_properties", "stability_rating"},
}
_STOPWORDS = {"the", "and", "for", "with", "that", "this", "during", "about", "what", "which", "form", "each", "other"}


def _extract_grounded_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    seen: set[str] = set()
    for token in re.findall(r"[A-Za-z0-9_-]+", str(text)):
        normalized = token.casefold()
        if normalized in _STOPWORDS:
            continue
        if len(normalized) < 3 and "-" not in normalized:
            continue
        if normalized in seen:
            continue
        seen.add(normalized)
        tokens.append(token)
    return tokens[:8]


def _iter_expected_evidence_tokens(
    query: str,
    contexts: list[dict[str, Any]] | None,
    evidence_bundle: dict[str, Any] | None,
) -> list[str]:
    lowered_query = str(query).casefold()
    tables = (evidence_bundle or {}).get("tables", {}) or {}
    tokens: list[str] = []

    if any(hint in lowered_query for hint in _AFFINITY_HINTS):
        for row in tables.get("affinity_data", [])[:1]:
            fields = row.get("fields", {}) or {}
            for key in ("value", "unit", "determination_method"):
                value = fields.get(key)
                if value not in (None, ""):
                    tokens.append(str(value))
    elif any(hint in lowered_query for hint in _DEVELOPABILITY_HINTS):
        for row in tables.get("cmc_data", [])[:1]:
            fields = row.get("fields", {}) or {}
            for key in ("expression_system", "oral_properties", "stability_rating"):
                value = fields.get(key)
                if value not in (None, ""):
                    tokens.append(str(value))

    if tokens:
        return tokens

    for context in contexts or []:
        metadata = context.get("metadata", {}) or {}
        for field in ("GT_answer", "ground_truth", "summary"):
            value = metadata.get(field)
            if value not in (None, ""):
                grounded_tokens = _extract_grounded_tokens(str(value))
                if grounded_tokens:
                    return grounded_tokens
    return tokens


def _contains_any(text: str, tokens: Iterable[str]) -> bool:
    return any(token and token in text for token in tokens)


def _contains_all(text: str, tokens: Iterable[str]) -> bool:
    normalized = str(text).casefold()
    return all(token and str(token).casefold() in normalized for token in tokens)


def _is_document_context(contexts: list[dict[str, Any]] | None, evidence_bundle: dict[str, Any] | None) -> bool:
    if evidence_bundle or not contexts:
        return False
    metadata = contexts[0].get("metadata", {}) or {}
    return str(metadata.get("record_type", "")).lower() in _DOCUMENT_RECORD_TYPES


def _has_retrieved_evidence(contexts: list[dict[str, Any]] | None, evidence_bundle: dict[str, Any] | None) -> bool:
    if contexts:
        return True
    if not evidence_bundle:
        return False
    if evidence_bundle.get("cards") or evidence_bundle.get("tables"):
        return True
    anchor = evidence_bundle.get("anchor", {}) or {}
    return any(value not in (None, "") for value in anchor.values())


def _document_constraint_payload(query: str, contexts: list[dict[str, Any]] | None, evidence_bundle: dict[str, Any] | None) -> dict[str, Any] | None:
    if not query or not _is_document_context(contexts, evidence_bundle):
        return None
    return _extract_document_constraints(query, contexts or [])


def _cross_table_join_mismatches(evidence_bundle: dict[str, Any] | None) -> list[dict[str, str]]:
    if not evidence_bundle:
        return []
    anchor = evidence_bundle.get("anchor", {}) or {}
    tables = evidence_bundle.get("tables", {}) or {}
    mismatches: list[dict[str, str]] = []
    tracked_fields = ("interaction_id", "protein_id", "domain_id", "target_variant_id", "target_concept_id", "source_id")
    for table_name, rows in tables.items():
        for row in rows:
            fields = row.get("fields", {}) or {}
            foreign_keys = row.get("foreign_keys", {}) or {}
            primary_key_field = str(row.get("primary_key_field") or "")
            primary_key_value = str(row.get("primary_key_value") or "")
            for field in tracked_fields:
                expected = str(anchor.get(field) or "").strip()
                if not expected:
                    continue
                observed = str(foreign_keys.get(field) or fields.get(field) or "").strip()
                if primary_key_field == field and primary_key_value:
                    observed = primary_key_value
                if observed and observed != expected:
                    mismatches.append(
                        {
                            "table": str(table_name),
                            "field": field,
                            "expected": expected,
                            "observed": observed,
                        }
                    )
    return mismatches


def _multi_hop_anchor_tokens(evidence_bundle: dict[str, Any] | None) -> list[str]:
    if not evidence_bundle:
        return []
    anchor = evidence_bundle.get("anchor", {}) or {}
    tables = evidence_bundle.get("tables", {}) or {}
    row_count = sum(len(rows or []) for rows in tables.values())
    if len(tables) < 2 and row_count < 2:
        return []
    tokens: list[str] = []
    for field in ("interaction_id", "protein_display_name", "canonical_name", "domain_id", "target_variant_id"):
        value = anchor.get(field)
        if value not in (None, ""):
            tokens.append(str(value))
    return tokens


def _conflicting_evidence_fields(evidence_bundle: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not evidence_bundle:
        return []
    tables = evidence_bundle.get("tables", {}) or {}
    conflicts: list[dict[str, Any]] = []
    for table_name, rows in tables.items():
        tracked_fields = _CONFLICT_TRACKED_FIELDS.get(str(table_name), set())
        if not tracked_fields:
            continue
        field_values: dict[str, set[str]] = {}
        for row in rows:
            fields = row.get("fields", {}) or {}
            for key, value in fields.items():
                if key not in tracked_fields:
                    continue
                if value in (None, ""):
                    continue
                field_values.setdefault(str(key), set()).add(str(value))
        for key, values in field_values.items():
            if len(values) > 1:
                conflicts.append(
                    {
                        "table": str(table_name),
                        "field": key,
                        "values": sorted(values),
                    }
                )
    return conflicts


def run_answer_quality_checks(
    *,
    query: str = "",
    answer: str,
    contexts: list[dict[str, Any]] | None = None,
    evidence_bundle: dict[str, Any] | None,
    reasoning_steps: list[dict[str, Any]] | None,
    compression_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    failed_checks: list[str] = []
    anchor = (evidence_bundle or {}).get("anchor", {}) or {}
    answer_text = answer or ""

    protein_id = str(anchor.get("protein_id") or "")
    protein_display_name = str(anchor.get("protein_display_name") or "")
    human_readable_ok = not (
        protein_id
        and protein_display_name
        and protein_display_name != protein_id
        and protein_id in answer_text
        and protein_display_name not in answer_text
    )
    checks.append(
        {
            "name": "human_readable_entity_name",
            "passed": human_readable_ok,
            "details": {
                "protein_id": protein_id,
                "protein_display_name": protein_display_name,
            },
        }
    )
    if not human_readable_ok:
        failed_checks.append("human_readable_entity_name")

    step_types = {str(step.get("step_type")) for step in (reasoning_steps or []) if step.get("step_type")}
    trace_complete_ok = REQUIRED_REASONING_STEPS.issubset(step_types)
    checks.append(
        {
            "name": "reasoning_trace_complete",
            "passed": trace_complete_ok,
            "details": {
                "required_step_types": sorted(REQUIRED_REASONING_STEPS),
                "observed_step_types": sorted(step_types),
            },
        }
    )
    if not trace_complete_ok:
        failed_checks.append("reasoning_trace_complete")

    evidence_available_ok = _has_retrieved_evidence(contexts, evidence_bundle)
    checks.append(
        {
            "name": "retrieval_evidence_available",
            "passed": evidence_available_ok,
            "details": {
                "context_count": len(contexts or []),
                "table_count": len(((evidence_bundle or {}).get("tables") or {})),
                "card_count": len(((evidence_bundle or {}).get("cards") or [])),
            },
        }
    )
    if not evidence_available_ok:
        failed_checks.append("retrieval_evidence_available")

    evidence_tokens = _iter_expected_evidence_tokens(query, contexts, evidence_bundle)
    evidence_alignment_ok = True
    if evidence_tokens:
        evidence_alignment_ok = _contains_any(answer_text, evidence_tokens)
    checks.append(
        {
            "name": "answer_evidence_alignment",
            "passed": evidence_alignment_ok,
            "details": {
                "expected_tokens": evidence_tokens[:6],
            },
        }
    )
    if not evidence_alignment_ok:
        failed_checks.append("answer_evidence_alignment")

    compression_status = "skipped"
    compression_ok = True
    if compression_stats and compression_stats.get("used"):
        kept_tokens = compression_stats.get("preserved_tokens", []) or []
        compression_status = "used"
        compression_ok = _contains_any(answer_text, kept_tokens) if kept_tokens else True
    checks.append(
        {
            "name": "compression_preservation",
            "passed": compression_ok,
            "details": {
                "status": compression_status,
            },
        }
    )
    if not compression_ok:
        failed_checks.append("compression_preservation")

    document_constraints = _document_constraint_payload(query, contexts, evidence_bundle)
    document_constraint_ok = True
    required_terms = list((document_constraints or {}).get("required_terms", []) or [])
    if required_terms:
        document_constraint_ok = _contains_all(answer_text, required_terms)
    checks.append(
        {
            "name": "document_constraint_alignment",
            "passed": document_constraint_ok,
            "details": {
                "required_terms": required_terms,
            },
        }
    )
    if not document_constraint_ok:
        failed_checks.append("document_constraint_alignment")

    citation_check_required = bool(query) and any(hint in query.casefold() for hint in _CITATION_HINTS)
    citation_ok = True
    if citation_check_required and required_terms:
        citation_ok = _contains_all(answer_text, required_terms)
    checks.append(
        {
            "name": "citation_field_correctness",
            "passed": citation_ok,
            "details": {
                "required": citation_check_required,
                "required_terms": required_terms,
            },
        }
    )
    if not citation_ok:
        failed_checks.append("citation_field_correctness")

    join_mismatches = _cross_table_join_mismatches(evidence_bundle)
    join_ok = not join_mismatches
    checks.append(
        {
            "name": "cross_table_join_consistency",
            "passed": join_ok,
            "details": {
                "mismatch_count": len(join_mismatches),
                "mismatches": join_mismatches[:8],
            },
        }
    )
    if not join_ok:
        failed_checks.append("cross_table_join_consistency")

    multi_hop_tokens = _multi_hop_anchor_tokens(evidence_bundle)
    multi_hop_ok = True
    if multi_hop_tokens:
        multi_hop_ok = _contains_any(answer_text, multi_hop_tokens)
    checks.append(
        {
            "name": "multi_hop_anchor_alignment",
            "passed": multi_hop_ok,
            "details": {
                "required_tokens": multi_hop_tokens,
            },
        }
    )
    if not multi_hop_ok:
        failed_checks.append("multi_hop_anchor_alignment")

    conflicts = _conflicting_evidence_fields(evidence_bundle)
    conflict_ok = True
    if conflicts:
        conflict_ok = any(hint in answer_text.casefold() for hint in _UNCERTAINTY_HINTS)
    checks.append(
        {
            "name": "conflicting_evidence_handling",
            "passed": conflict_ok,
            "details": {
                "conflict_count": len(conflicts),
                "conflicts": conflicts[:8],
            },
        }
    )
    if not conflict_ok:
        failed_checks.append("conflicting_evidence_handling")

    claim_verification = verify_claim_evidence(answer_text, contexts or [])
    claim_citations_ok = not claim_verification["invalid_citation_refs"]
    checks.append(
        {
            "name": "claim_evidence_verification",
            "passed": claim_citations_ok,
            "details": claim_verification,
        }
    )
    if not claim_citations_ok:
        failed_checks.append("claim_evidence_verification")

    return {
        "passed": not failed_checks,
        "failed_checks": failed_checks,
        "checks": checks,
        "claim_evidence": claim_verification,
    }
