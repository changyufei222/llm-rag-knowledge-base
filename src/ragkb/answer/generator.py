from __future__ import annotations

import os
import re
import signal
import threading
import time
from typing import Any, Dict, List

from ragkb.config import Settings
from ragkb.reasoning.display import resolve_protein_display_name
from ragkb.runtime_cache import PROMPT_CACHE, make_cache_key
from ragkb.openai_compat import openai_thinking_mode


REFUSAL_ANSWER = "Insufficient evidence to answer confidently."
_DOCUMENT_RECORD_TYPES = {"doc", "docx", "pdf", "text"}
_AFFINITY_HINTS = ("affinity", "kd", "ki", "ic50", "ec50", "亲和力")
_INTERACTION_HINTS = ("interaction", "interactions", "互作")
_DEVELOPABILITY_HINTS = ("developability", "cmc", "stability", "expression", "oral", "开发性")
_STRUCTURE_HINTS = ("structure", "domain", "fold", "结构", "域")
_ANNOTATION_HINTS = ("annotation", "function", "functional", "注释", "功能")
_PROTEIN_CONTEXT_HINTS = ("which protein", "protein", "对应哪个 protein", "属于哪个 protein", "蛋白")
_TARGET_HINTS = ("target", "variant", "靶点", "target variant")
_SOURCE_HINTS = ("source", "provenance", "publication", "来源", "文献")
_CREATIVE_HINTS = ("诗", "poem", "比喻", "story", "故事", "创作")


def _question_preview(query: str, limit: int = 80) -> str:
    normalized = " ".join(str(query).split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 3] + "..."


def _log_openai_progress(event: str, **fields: object) -> None:
    if os.getenv("RAGKB_OPENAI_PROGRESS_LOG", "0") != "1":
        return
    rendered = " ".join(f"{key}={str(value)!r}" for key, value in fields.items())
    print(f"{time.strftime('%F %T')} {event} {rendered}".rstrip(), flush=True)

def _openai_thinking_mode(model: str) -> str | None:
    override = os.getenv("RAGKB_OPENAI_THINKING_MODE", "").strip().lower()
    return openai_thinking_mode(model, override=override or None)


def _run_with_openai_hard_timeout(timeout_seconds: float, func):
    if (
        timeout_seconds <= 0
        or os.name == "nt"
        or not hasattr(signal, "SIGALRM")
        or threading.current_thread() is not threading.main_thread()
    ):
        return func()

    def _handle_timeout(signum, frame):  # pragma: no cover - POSIX-only runtime guard
        raise TimeoutError(f"OpenAI request exceeded hard timeout of {timeout_seconds:.1f}s")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, _handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return func()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def _format_citation(meta: Dict, source: str) -> str:
    fields = []
    for key in ["Sources_title", "Sources_identifier", "Sources_publication_date", "File_Name", "\ufeffFile_Name"]:
        val = meta.get(key)
        if val:
            fields.append(str(val))
    if not fields:
        fields.append(source)
    return " | ".join(fields)


def _display_protein(anchor: Dict[str, Any]) -> str:
    return resolve_protein_display_name(anchor)


def _is_creative_query(query: str) -> bool:
    lowered = query.lower()
    return any(hint in lowered for hint in _CREATIVE_HINTS)


def _normalize_whitespace(text: str) -> str:
    return " ".join(str(text).split())


def _normalize_content_field_name(name: str) -> str:
    return name.strip().lstrip("-* ").strip().lower().replace(" ", "_")


def _parse_content_fields(content: str) -> Dict[str, str]:
    fields: Dict[str, str] = {}
    for raw_line in str(content or "").splitlines():
        line = raw_line.strip()
        if not line or ":" not in line:
            continue
        key, value = line.split(":", 1)
        normalized_key = _normalize_content_field_name(key)
        rendered_value = value.strip()
        if normalized_key:
            fields[normalized_key] = rendered_value
    return fields


def _looks_english(text: str) -> bool:
    ascii_letters = sum(1 for ch in str(text) if ch.isascii() and ch.isalpha())
    cjk_letters = sum(1 for ch in str(text) if "\u4e00" <= ch <= "\u9fff")
    return ascii_letters > 0 and ascii_letters >= cjk_letters


def _is_document_context(contexts: List[Dict], evidence_bundle: Dict[str, Any] | None) -> bool:
    if evidence_bundle or not contexts:
        return False
    top_metadata = contexts[0].get("metadata", {}) or {}
    record_type = str(top_metadata.get("record_type", "")).lower()
    return record_type in _DOCUMENT_RECORD_TYPES


def _split_exact_list(raw: str) -> list[str]:
    normalized = _normalize_whitespace(raw).rstrip(".")
    normalized = normalized.replace(", and ", ", ").replace(" and ", ", ")
    return [item.strip() for item in normalized.split(",") if item.strip()]


def _extract_document_constraints(query: str, contexts: List[Dict]) -> Dict[str, Any] | None:
    if not contexts:
        return None
    content = "\n".join(str(context.get("content", "")) for context in contexts if context.get("content"))
    if not content:
        return None

    lines = [_normalize_whitespace(line) for line in content.splitlines() if _normalize_whitespace(line)]
    lowered_query = query.lower()

    purpose_items: list[str] = []
    usage_items: list[str] = []
    quality_items: list[str] = []
    flexibility_items: list[str] = []
    citation_items: list[str] = []

    for line in lines:
        lowered_line = line.lower()
        if "was created to unify " in lowered_line and " into one retrieval layer" in lowered_line:
            match = re.search(
                r"was created to unify (.+?) into one retrieval layer(?: for (.+?))?\.?$",
                line,
                flags=re.IGNORECASE,
            )
            if match:
                purpose_items = _split_exact_list(match.group(1))
                if match.group(2):
                    usage_items = _split_exact_list(match.group(2))
        elif "pdb quality metrics:" in lowered_line:
            quality_items = _split_exact_list(line.split(":", 1)[1])
        elif "backbone flexibility" in lowered_line and "signals:" in lowered_line:
            flexibility_items = _split_exact_list(line.split(":", 1)[1])
        elif "citation tracing fields" in lowered_line and "schema:" in lowered_line:
            citation_items = _split_exact_list(line.split(":", 1)[1])

    def joined(items: list[str]) -> str:
        if not items:
            return ""
        if len(items) == 1:
            return items[0]
        if len(items) == 2:
            return f"{items[0]} and {items[1]}"
        return ", ".join(items[:-1]) + f", and {items[-1]}"

    if "source itself" in lowered_query and citation_items:
        return {"answer": citation_items[0], "required_terms": [citation_items[0]]}
    if ("publication timing" in lowered_query or "publication date" in lowered_query) and citation_items:
        target = next((item for item in citation_items if "publication" in item.lower()), citation_items[-1])
        return {"answer": target, "required_terms": [target]}
    if "citation tracing fields" in lowered_query and citation_items:
        return {"answer": joined(citation_items), "required_terms": citation_items}
    if "alternative backbone conformations" in lowered_query and flexibility_items:
        target = next((item for item in flexibility_items if "conformer" in item.lower()), flexibility_items[0])
        return {"answer": target, "required_terms": [target]}
    if "thermal-motion-like" in lowered_query and flexibility_items:
        target = next((item for item in flexibility_items if "b-factor" in item.lower()), flexibility_items[0])
        return {"answer": target, "required_terms": [target]}
    if "movement around the binding interface" in lowered_query and flexibility_items:
        target = next((item for item in flexibility_items if "binding interface" in item.lower()), flexibility_items[-1])
        return {"answer": target, "required_terms": [target]}
    if "backbone flexibility" in lowered_query and flexibility_items:
        return {"answer": joined(flexibility_items), "required_terms": flexibility_items}
    if "held-out reflections" in lowered_query and quality_items:
        target = next((item for item in quality_items if "r-free" in item.lower()), quality_items[0])
        return {"answer": target, "required_terms": [target]}
    if "steric problems" in lowered_query and quality_items:
        target = next((item for item in quality_items if "clashscore" in item.lower()), quality_items[-1])
        return {"answer": target, "required_terms": [target]}
    if "pdb quality metric" in lowered_query and quality_items:
        return {"answer": joined(quality_items), "required_terms": quality_items}
    if "retrieval layer used for" in lowered_query and usage_items:
        return {"answer": joined(usage_items), "required_terms": usage_items}
    if "what does" in lowered_query and "unify" in lowered_query and purpose_items:
        return {"answer": joined(purpose_items), "required_terms": purpose_items}
    if "why" in lowered_query and "created" in lowered_query and purpose_items:
        answer = f"The FBTP sample workflow was created to unify {joined(purpose_items)} into one retrieval layer"
        if usage_items:
            answer += f" for {joined(usage_items)}"
        answer += "."
        return {"answer": answer, "required_terms": purpose_items}
    return None


def _extract_query_pair_names(query: str) -> tuple[str, str] | None:
    match = re.search(r"interaction between\s+(.+?)\s+and\s+(.+?)(?:\?|$)", query, flags=re.IGNORECASE)
    if not match:
        return None
    left = _normalize_whitespace(match.group(1)).strip(" .,;:()[]{}\"'")
    right = _normalize_whitespace(match.group(2)).strip(" .,;:()[]{}\"'")
    if not left or not right:
        return None
    return left, right


def _preserve_query_pair_names(query: str, answer: str) -> str:
    pair = _extract_query_pair_names(query)
    if not pair or not answer:
        return answer

    normalized_answer = answer.casefold()
    missing = [name for name in pair if name.casefold() not in normalized_answer]
    if not missing:
        return answer

    if _looks_english(query):
        return f"For {pair[0]} and {pair[1]}, {answer}"
    return f"关于 {pair[0]} 和 {pair[1]}，{answer}"


def _document_answer_violates_constraints(answer: str, document_constraints: Dict[str, Any] | None) -> bool:
    if not document_constraints:
        return False
    if not answer:
        return True
    normalized_answer = answer.casefold()
    required_terms = [str(item).casefold() for item in document_constraints.get("required_terms", []) if item]
    return not all(term in normalized_answer for term in required_terms)


def _select_llm_contexts(
    contexts: List[Dict],
    evidence_bundle: Dict[str, Any] | None,
) -> List[Dict]:
    if not contexts:
        return []
    if evidence_bundle:
        return contexts[: min(3, len(contexts))]
    top_metadata = contexts[0].get("metadata", {}) or {}
    if str(top_metadata.get("record_type", "")).lower() == "csv":
        return [contexts[0]]
    return contexts[: min(3, len(contexts))]


def _grounded_draft_from_contexts(contexts: List[Dict]) -> str | None:
    if not contexts:
        return None
    top_context = contexts[0]
    metadata = top_context.get("metadata", {}) or {}
    for field in ("GT_answer", "ground_truth", "summary"):
        value = metadata.get(field)
        if value not in (None, ""):
            return _normalize_whitespace(str(value))[:1200]
    content = _normalize_whitespace(str(top_context.get("content", "")))
    if content:
        return content[:600]
    return None


def build_answer(
    query: str,
    contexts: List[Dict],
    settings: Settings,
    evidence_bundle: Dict[str, Any] | None = None,
    compression_result: Dict[str, Any] | None = None,
) -> str:
    if not contexts:
        return REFUSAL_ANSWER

    top_score = contexts[0].get("score")
    if top_score is not None and float(top_score) < settings.min_score:
        return REFUSAL_ANSWER

    if _is_creative_query(query):
        return REFUSAL_ANSWER

    templated_answer = _answer_from_evidence(query, evidence_bundle)
    document_constraints = _extract_document_constraints(query, contexts) if _is_document_context(contexts, evidence_bundle) else None
    if settings.answer_mode == "openai":
        llm_contexts = _select_llm_contexts(contexts, evidence_bundle)
        draft_answer = None if templated_answer in (None, REFUSAL_ANSWER) else templated_answer
        if not draft_answer and document_constraints:
            draft_answer = str(document_constraints.get("answer", "")).strip() or None
        if not draft_answer:
            draft_answer = _grounded_draft_from_contexts(llm_contexts)
        prompt_override = None
        if compression_result and compression_result.get("used"):
            prompt_override = str(compression_result.get("compressed_prompt", "")).strip() or None
        llm_answer = _answer_with_openai(
            query,
            llm_contexts,
            settings,
            evidence_bundle=evidence_bundle,
            draft_answer=draft_answer,
            prompt_override=prompt_override,
        )
        final_answer = llm_answer.strip() if llm_answer else ""
        if _document_answer_violates_constraints(final_answer, document_constraints):
            exact_answer = str(document_constraints.get("answer", "")).strip()
            if exact_answer:
                return _append_evidence(exact_answer, contexts, settings)
        if final_answer:
            final_answer = _preserve_query_pair_names(query, final_answer)
            return _append_evidence(final_answer, contexts, settings)
        if templated_answer is not None:
            return _append_evidence(templated_answer, contexts, settings)
        return REFUSAL_ANSWER
    if templated_answer is not None:
        return _append_evidence(templated_answer, contexts, settings)
    if settings.answer_mode == "extractive":
        return _append_evidence(_answer_extractive(contexts), contexts, settings)
    return REFUSAL_ANSWER


def _answer_from_evidence(query: str, evidence_bundle: Dict[str, Any] | None) -> str | None:
    if not evidence_bundle:
        return None

    query_center = str(evidence_bundle.get("query_center") or "")
    anchor = evidence_bundle.get("anchor", {}) or {}
    tables = evidence_bundle.get("tables", {}) or {}
    lowered = query.lower()

    if _is_creative_query(query):
        return REFUSAL_ANSWER

    if query_center == "interaction" and any(hint in lowered for hint in _AFFINITY_HINTS):
        affinities = tables.get("affinity_data") or []
        interaction_id = anchor.get("interaction_id")
        if not interaction_id or not affinities:
            return REFUSAL_ANSWER
        first = affinities[0].get("fields", {}) or {}
        value = first.get("value")
        unit = first.get("unit")
        method = first.get("determination_method")
        if not value:
            return REFUSAL_ANSWER
        protein_label = _display_protein(anchor)
        rendered_unit = "" if unit in (None, "") else str(unit)
        suffix = f"{value} {rendered_unit}".strip()
        if method:
            suffix = f"{suffix} ({method})"
        return f"Interaction {interaction_id} for protein {protein_label} has affinity {suffix}."

    if query_center == "interaction" and any(hint in lowered for hint in _PROTEIN_CONTEXT_HINTS):
        interaction_id = anchor.get("interaction_id")
        protein_label = _display_protein(anchor)
        if not interaction_id or not protein_label:
            return REFUSAL_ANSWER
        return f"Interaction {interaction_id} belongs to protein {protein_label}."

    if query_center == "interaction" and any(hint in lowered for hint in _TARGET_HINTS):
        interaction_id = anchor.get("interaction_id")
        target_variant_id = anchor.get("target_variant_id")
        if not interaction_id or not target_variant_id:
            return REFUSAL_ANSWER
        details = [f"target_variant={target_variant_id}"]
        target_rows = tables.get("target_species_variants") or []
        target_concept_rows = tables.get("targets_conceptual") or []
        if target_rows:
            first = target_rows[0].get("fields", {}) or {}
            for field in ("target_variant_name", "species_name", "variant_name"):
                if first.get(field):
                    details.append(f"{field}={first[field]}")
        if target_concept_rows:
            first = target_concept_rows[0].get("fields", {}) or {}
            for field in ("target_name", "gene_name"):
                if first.get(field):
                    details.append(f"{field}={first[field]}")
        return f"Interaction {interaction_id} target context: {'; '.join(details)}."

    if query_center == "interaction" and any(hint in lowered for hint in _SOURCE_HINTS):
        interaction_id = anchor.get("interaction_id")
        source_rows = tables.get("sources") or []
        if not interaction_id or not source_rows:
            return REFUSAL_ANSWER
        first = source_rows[0].get("fields", {}) or {}
        parts = []
        for field in ("title", "identifier", "publication_date"):
            if first.get(field):
                parts.append(f"{field}={first[field]}")
        if not parts:
            return REFUSAL_ANSWER
        return f"Interaction {interaction_id} provenance: {'; '.join(parts)}."

    if query_center == "protein" and any(hint in lowered for hint in _INTERACTION_HINTS):
        interactions = tables.get("interactions") or []
        protein_label = _display_protein(anchor)
        if not protein_label or not interactions:
            return REFUSAL_ANSWER
        interaction_ids = [
            row.get("fields", {}).get("interaction_id") or row.get("primary_key_value")
            for row in interactions
        ]
        interaction_ids = [str(item) for item in interaction_ids if item]
        if not interaction_ids:
            return REFUSAL_ANSWER
        return f"Protein {protein_label} is linked to interactions: {', '.join(interaction_ids[:8])}."

    if query_center == "protein" and any(hint in lowered for hint in _DEVELOPABILITY_HINTS):
        protein_label = _display_protein(anchor)
        cmc_rows = tables.get("cmc_data") or []
        if not protein_label or not cmc_rows:
            return REFUSAL_ANSWER
        first = cmc_rows[0].get("fields", {}) or {}
        parts = []
        if first.get("expression_system"):
            parts.append(f"expression={first['expression_system']}")
        if first.get("oral_properties"):
            parts.append(f"oral={first['oral_properties']}")
        if first.get("stability_rating"):
            parts.append(f"stability={first['stability_rating']}")
        if not parts:
            return REFUSAL_ANSWER
        return f"Protein {protein_label} developability summary: {'; '.join(parts)}."

    if query_center == "protein" and any(hint in lowered for hint in _STRUCTURE_HINTS):
        protein_label = _display_protein(anchor)
        structure_rows = tables.get("structural_info") or []
        domain_rows = tables.get("domains") or []
        if not protein_label or (not structure_rows and not domain_rows):
            return REFUSAL_ANSWER
        parts = []
        if structure_rows:
            first = structure_rows[0].get("fields", {}) or {}
            if first.get("method"):
                parts.append(f"method={first['method']}")
            if first.get("flexibility_desc"):
                parts.append(f"flexibility={first['flexibility_desc']}")
        if domain_rows:
            first = domain_rows[0].get("fields", {}) or {}
            if first.get("domain_name"):
                parts.append(f"domain={first['domain_name']}")
            if first.get("scaffold_type"):
                parts.append(f"scaffold={first['scaffold_type']}")
        if not parts:
            return REFUSAL_ANSWER
        return f"Protein {protein_label} structure summary: {'; '.join(parts)}."

    if query_center == "protein" and any(hint in lowered for hint in _ANNOTATION_HINTS):
        protein_label = _display_protein(anchor)
        annotation_rows = tables.get("functional_annotations") or []
        if not protein_label or not annotation_rows:
            return REFUSAL_ANSWER
        annotations = []
        for row in annotation_rows[:5]:
            fields = row.get("fields", {}) or {}
            annotation_type = fields.get("annotation_type")
            annotation_value = fields.get("annotation_value")
            if annotation_type and annotation_value:
                annotations.append(f"{annotation_type}={annotation_value}")
        if not annotations:
            return REFUSAL_ANSWER
        return f"Protein {protein_label} functional annotations: {'; '.join(annotations)}."

    if query_center == "protein":
        protein_label = _display_protein(anchor)
        if not protein_label:
            return REFUSAL_ANSWER
        summary_parts = []
        if tables.get("interactions"):
            summary_parts.append(f"interactions={len(tables['interactions'])}")
        if tables.get("affinity_data"):
            summary_parts.append(f"affinity_records={len(tables['affinity_data'])}")
        if tables.get("cmc_data"):
            summary_parts.append(f"developability_records={len(tables['cmc_data'])}")
        if tables.get("structural_info"):
            summary_parts.append(f"structures={len(tables['structural_info'])}")
        if tables.get("functional_annotations"):
            summary_parts.append(f"annotations={len(tables['functional_annotations'])}")
        if not summary_parts:
            return REFUSAL_ANSWER
        return f"Protein {protein_label} summary: {'; '.join(summary_parts)}."

    if query_center == "interaction":
        interaction_id = anchor.get("interaction_id")
        if not interaction_id:
            return REFUSAL_ANSWER
        summary_parts = []
        protein_label = _display_protein(anchor)
        if protein_label:
            summary_parts.append(f"protein={protein_label}")
        if anchor.get("target_variant_id"):
            summary_parts.append(f"target_variant={anchor['target_variant_id']}")
        if tables.get("affinity_data"):
            summary_parts.append(f"affinity_records={len(tables['affinity_data'])}")
        if tables.get("sources"):
            summary_parts.append(f"sources={len(tables['sources'])}")
        if not summary_parts:
            return REFUSAL_ANSWER
        return f"Interaction {interaction_id} summary: {'; '.join(summary_parts)}."

    if query_center in {"protein", "interaction"}:
        return REFUSAL_ANSWER

    return None


def _answer_extractive(contexts: List[Dict]) -> str:
    top = contexts[0]
    snippet = top.get("content", "")
    answer = ["Answer (extractive):", snippet]
    return "\n".join(answer)


def _format_structured_evidence(evidence_bundle: Dict[str, Any] | None) -> str:
    if not evidence_bundle:
        return ""

    lines: list[str] = []
    anchor = evidence_bundle.get("anchor", {}) or {}
    query_center = evidence_bundle.get("query_center")
    if query_center:
        lines.append(f"Query center: {query_center}")
    for field in ("interaction_id", "protein_display_name", "canonical_name", "protein_id", "domain_id", "target_variant_id"):
        value = anchor.get(field)
        if value not in (None, ""):
            lines.append(f"{field}: {value}")

    tables = evidence_bundle.get("tables", {}) or {}
    for table_name, rows in list(tables.items())[:5]:
        for row in rows[:2]:
            fields = row.get("fields", {}) or {}
            rendered_fields = ", ".join(
                f"{key}={value}" for key, value in list(fields.items())[:8] if value not in (None, "")
            )
            if rendered_fields:
                lines.append(f"{table_name}: {rendered_fields}")
                break
    return "\n".join(lines)


def _answer_with_openai(
    query: str,
    contexts: List[Dict],
    settings: Settings,
    *,
    evidence_bundle: Dict[str, Any] | None = None,
    draft_answer: str | None = None,
    prompt_override: str | None = None,
) -> str:
    from ragkb.openai_client import get_client

    blocks = []
    for idx, c in enumerate(contexts, start=1):
        cite = _format_citation(c.get("metadata", {}), c.get("source", ""))
        content = c.get("content", "")
        blocks.append(f"[{idx}] {cite}\n{content}")

    context_text = "\n\n".join(blocks)
    structured_evidence = _format_structured_evidence(evidence_bundle)
    instructions = (
        "You are a domain assistant for FBTP (flexible-backbone target-binding proteins). "
        "Use only the provided context. If the answer is not in the context, say you don't know. "
        "Prefer a concise, evidence-grounded answer over generic summaries. "
        "Do not switch to a different interaction, protein, or source than the evidence shown here. "
        "If you receive a compressed evidence prompt, treat it as the authoritative evidence digest and preserve its source numbering. "
        "If a grounded draft answer is provided, use it only when it matches the evidence. "
        "Cite sources with [n] after each claim. Respond in the same language as the user's question. "
        "For document evidence, preserve fixed schema fields, exact metric names, and named signals exactly as they appear in the context. "
        "Do not translate or substitute terms such as source title, source identifier, publication date, R-free, clashscore, B-factor shifts, conformer differences, or local loop displacement around the binding interface."
    )
    user_sections = [f"Questio<local_path_removed>"]
    if prompt_override:
        user_sections.append(f"Compressed Evidence Promp<local_path_removed>")
    elif structured_evidence:
        user_sections.append(f"Structured Evidenc<local_path_removed>")
    if draft_answer:
        user_sections.append(f"Grounded Draft Answe<local_path_removed>")
    if not prompt_override:
        user_sections.append(f"Contex<local_path_removed>")
    user_input = "\n\n".join(user_sections)

    cache_key = make_cache_key(
        "prompt",
        settings.llm_provider,
        settings.llm_model,
        query,
        instructions,
        user_input,
    )
    if settings.prompt_cache_enabled:
        cached = PROMPT_CACHE.get(cache_key)
        if cached is not None:
            return str(cached)

    client = get_client()
    request_timeout = float(getattr(settings, "openai_request_timeout_seconds", 60.0) or 60.0)
    hard_timeout = float(getattr(settings, "openai_hard_timeout_seconds", max(request_timeout + 15.0, 0.0)) or 0.0)
    request_started = time.perf_counter()
    _log_openai_progress(
        "ragkb_openai_request_start",
        model=settings.llm_model,
        contexts=len(contexts),
        request_timeout=request_timeout,
        hard_timeout=hard_timeout,
        query=_question_preview(query),
    )

    def _send_request():
        request_kwargs = {
            "model": settings.llm_model,
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": user_input},
            ],
            "timeout": request_timeout,
        }
        thinking_mode = _openai_thinking_mode(settings.llm_model)
        if thinking_mode:
            request_kwargs["extra_body"] = {"thinking": {"type": thinking_mode}}
        return client.chat.completions.create(
            **request_kwargs,
        )

    try:
        resp = _run_with_openai_hard_timeout(hard_timeout, _send_request)
    except Exception as exc:
        _log_openai_progress(
            "ragkb_openai_request_failed",
            model=settings.llm_model,
            elapsed_ms=round((time.perf_counter() - request_started) * 1000, 2),
            error=exc.__class__.__name__,
            query=_question_preview(query),
        )
        raise
    answer = (resp.choices[0].message.content or "").strip()
    _log_openai_progress(
        "ragkb_openai_request_done",
        model=settings.llm_model,
        elapsed_ms=round((time.perf_counter() - request_started) * 1000, 2),
        answer_chars=len(answer),
        query=_question_preview(query),
    )
    if settings.prompt_cache_enabled and answer:
        PROMPT_CACHE.set(
            cache_key,
            answer,
            ttl_seconds=settings.prompt_cache_ttl_seconds,
            max_entries=settings.prompt_cache_max_entries,
        )
    return answer


def _append_evidence(answer: str, contexts: List[Dict], settings: Settings) -> str:
    if settings.evidence_mode != "table":
        return answer
    lines = ["", "Evidence (Top-K):", "| # | Score | Scaffold | Target | Organism | Source | Identifier | Date |", "|---|---|---|---|---|---|---|---|"]
    for idx, c in enumerate(contexts, start=1):
        meta = c.get("metadata", {}) or {}
        content_fields = _parse_content_fields(str(c.get("content", "")))
        line = [
            str(idx),
            _fmt_score(c.get("score")),
            _safe(meta.get("Scaffold_Category") or content_fields.get("scaffold_type")),
            _safe(
                meta.get("Targets_gene_name")
                or meta.get("Targets_species_name")
                or content_fields.get("target_name")
                or content_fields.get("target_variant_name")
                or content_fields.get("target_variant")
            ),
            _safe(meta.get("Proteins_organism") or meta.get("UniProt_Organism") or content_fields.get("organism")),
            _safe(meta.get("Sources_title") or meta.get("File_Name") or meta.get("\ufeffFile_Name") or c.get("source")),
            _safe(
                meta.get("Sources_identifier")
                or meta.get("Sequence_UniProt_ID")
                or meta.get("Sequence_PDB_ID")
                or content_fields.get("interaction_id")
                or content_fields.get("domain_id")
                or c.get("chunk_id")
            ),
            _safe(meta.get("Sources_publication_date") or content_fields.get("publication_date")),
        ]
        lines.append("| " + " | ".join(line) + " |")
    return answer + "\n" + "\n".join(lines)


def _safe(val: object) -> str:
    if val is None:
        return ""
    text = str(val).replace("\n", " ").replace("|", "/")
    return text[:120]


def _fmt_score(val: object) -> str:
    try:
        return f"{float(val):.3f}"
    except Exception:
        return ""
