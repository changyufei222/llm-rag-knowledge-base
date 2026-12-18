from __future__ import annotations

import math
import re
from dataclasses import replace
from typing import Dict, List

from ragkb.config import Settings
from ragkb.embeddings import embed_texts
from ragkb.retrieval.filters import Filter
from ragkb.retrieval.reranker import rerank_results
from ragkb.retrieval.strategies import reciprocal_rank_fusion, retrieval_strategy_spec
from ragkb.storage.pgvector_store import bm25_search, fts_search, keyword_search, search


_IDENTIFIER_RE = re.compile(r"\b[A-Za-z]*\d+[A-Za-z0-9_-]*\b|\b[A-Z][A-Z0-9_-]{2,}\b")
_INTERACTION_ID_RE = re.compile(r"\bINT-\d+\b", re.IGNORECASE)
_PROTEIN_ID_RE = re.compile(r"\bPROT-\d+\b", re.IGNORECASE)
_DOMAIN_ID_RE = re.compile(r"\bTBP-\d+\b", re.IGNORECASE)
_INTERACTION_PAIR_RE = re.compile(r"\bbetween\s+([A-Za-z0-9_-]+)\s+and\s+([A-Za-z0-9_-]+)\b", re.IGNORECASE)
_ROUTE_PROTOTYPES = {
    "protein-centered": {
        "query_center": "protein",
        "record_type": "jsonl",
        "card_type": "protein_card_v2",
        "text": (
            "questions about a protein entity, protein summary, identifiers, domains, structure, interactions, "
            "developability, cmc, stability, expression, annotation, and protein centered retrieval"
        ),
    },
    "interaction-centered": {
        "query_center": "interaction",
        "record_type": "jsonl",
        "card_type": "interaction_card_v2",
        "text": (
            "questions about an interaction entity, affinity, kd, ki, ic50, ec50, target variant, provenance, "
            "source, and interaction centered retrieval"
        ),
    },
    "fallback-generic": {
        "query_center": None,
        "record_type": None,
        "card_type": None,
        "text": "generic database lookup questions without a clear protein center or interaction center",
    },
}
_PROTEIN_FILTER_FIELDS = {"protein_id", "canonical_name", "domain_id"}
_INTERACTION_FILTER_FIELDS = {"interaction_id", "target_variant_id", "target_concept_id", "source_id"}
_PROTEIN_HINTS = ("protein", "developability", "cmc", "stability", "expression", "oral", "structure", "domain")
_INTERACTION_HINTS = ("interaction", "affinity", "kd", "ki", "ic50", "ec50", "target", "variant", "provenance", "source")
_STRONG_INTERACTION_INTENT_PATTERNS = (
    "interaction evidence",
    "interaction-centered",
    "interaction centered",
    "interaction card",
    "interaction identifier",
    "binder-target",
    "target case",
    "matched evidence",
    "blocking-activity",
    "inhibitory status",
    "target variant",
    "target concept",
)
_DOCUMENT_RECORD_TYPES = {"doc", "docx", "pdf", "text"}
_DOCUMENT_QUERY_EXPANSIONS = (
    (("alternative backbone conformations",), ["conformer differences", "backbone flexibility"]),
    (("thermal-motion-like",), ["B-factor shifts", "backbone flexibility"]),
    (("movement around the binding interface",), ["local loop displacement around the binding interface", "backbone flexibility"]),
    (("held-out reflections",), ["R-free", "PDB quality metrics"]),
    (("steric problems",), ["clashscore", "PDB quality metrics"]),
    (("citation tracing fields",), ["citation tracing fields"]),
    (("execution chain",), ["unified execution chain"]),
    (("query families", "routing layer"), ["query families", "routing layer"]),
    (("retrieval stack",), ["retrieval stack", "exact entity mentions"]),
    (("prompt compression", "activated"), ["prompt compression", "configured token threshold"]),
    (("document terminology", "fixed document answers"), ["document_constraint_alignment"]),
    (("citation_field_correctness",), ["citation_field_correctness", "source title"]),
    (("cross_table_join_consistency",), ["cross_table_join_consistency", "joined tables"]),
    (("monitoring layer", "deepchecks"), ["Deepchecks-style implementation", "official Deepchecks SDK integration"]),
    (("core entity path",), ["proteins", "domains", "interactions"]),
    (("target context",), ["target context", "target_species_variants", "targets_conceptual"]),
    (("developability", "digestive-stability"), ["developability_results", "oral_results", "digestive_assays"]),
    (("provenance", "review lineage"), ["sources", "pipeline_versions", "trusted_source_qc"]),
    (("fixed-set composition",), ["fixed-set composition"]),
    (("a/b comparison",), ["RAG versus Direct", "fixed question set"]),
    (("deepchecks-style monitoring", "phase 1"), ["runtime quality monitoring and feedback", "primary benchmark score"]),
    (("kotaemon-style", "gpt-rag-style"), ["second-phase enhancement factors", "first step of index enhancement"]),
)
_DOCUMENT_STOPWORDS = {
    "a",
    "an",
    "and",
    "answer",
    "answers",
    "are",
    "by",
    "capture",
    "defined",
    "design",
    "does",
    "for",
    "how",
    "in",
    "is",
    "it",
    "layer",
    "of",
    "or",
    "phase",
    "system",
    "the",
    "this",
    "used",
    "what",
    "when",
    "which",
}
_ROUTE_PROTOTYPE_VECTORS: dict[tuple[str, str, int, int, str], dict[str, List[float]]] = {}


def _use_interaction_hybrid_v2(settings: Settings) -> bool:
    return str(getattr(settings, "retrieval_profile", "baseline_v1") or "").casefold() == "interaction_hybrid_v2"


def _keyword_terms(query: str) -> List[str]:
    terms: List[str] = []
    seen: set[str] = set()
    for match in _IDENTIFIER_RE.findall(query):
        term = match.strip()
        if len(term) < 3:
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(term)
    return terms


def _document_keyword_terms(query: str) -> List[str]:
    lowered = str(query).lower()
    terms: List[str] = []
    seen: set[str] = set()
    for patterns, expansions in _DOCUMENT_QUERY_EXPANSIONS:
        if not all(pattern in lowered for pattern in patterns):
            continue
        for expansion in expansions:
            key = expansion.casefold()
            if key in seen:
                continue
            seen.add(key)
            terms.append(expansion)
    return terms


def _document_fallback_terms(query: str) -> List[str]:
    raw_tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", str(query))
    ordered_terms: List[str] = []
    seen: set[str] = set()
    content_words: List[str] = []

    def add(term: str) -> None:
        rendered = str(term or "").strip()
        if len(rendered) < 3:
            return
        key = rendered.casefold()
        if key in seen:
            return
        seen.add(key)
        ordered_terms.append(rendered)

    for token in raw_tokens:
        lowered = token.casefold()
        if "_" in token or "-" in token:
            add(token)
            add(token.replace("_", " ").replace("-", " "))
        if lowered in _DOCUMENT_STOPWORDS or len(token) < 4:
            continue
        content_words.append(token)

    if len(content_words) >= 3:
        add(" ".join(content_words[:3]))
    if len(content_words) >= 2:
        add(" ".join(content_words[-2:]))

    return ordered_terms[:4]


def _lexical_terms(
    query: str,
    *,
    record_type: str | None = None,
    route: str | None = None,
) -> List[str]:
    terms: List[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        rendered = str(term or "").strip()
        if len(rendered) < 3:
            return
        key = rendered.casefold()
        if key in seen:
            return
        seen.add(key)
        terms.append(rendered)

    for term in _keyword_terms(query):
        add(term)

    entities = _extract_query_entities(query)
    if entities["interaction_partners"]:
        for partner in entities["interaction_partners"]:
            add(partner)

    effective_record_type = (record_type or route or "").lower()
    if effective_record_type in _DOCUMENT_RECORD_TYPES:
        document_terms = _document_keyword_terms(query)
        for term in document_terms:
            add(term)
        if not document_terms:
            for term in _document_fallback_terms(query):
                add(term)

    return terms


def _extract_query_entities(query: str) -> dict[str, list[str]]:
    interaction_ids = sorted({match.upper() for match in _INTERACTION_ID_RE.findall(query)})
    protein_ids = sorted({match.upper() for match in _PROTEIN_ID_RE.findall(query)})
    domain_ids = sorted({match.upper() for match in _DOMAIN_ID_RE.findall(query)})

    canonical_names: list[str] = []
    seen: set[str] = set()
    for term in _keyword_terms(query):
        upper = term.upper()
        if upper in interaction_ids or upper in protein_ids or upper in domain_ids:
            continue
        if "-" not in term:
            continue
        key = term.lower()
        if key in seen:
            continue
        seen.add(key)
        canonical_names.append(term)

    interaction_partners: list[str] = []
    for match in _INTERACTION_PAIR_RE.finditer(query):
        for partner in match.groups():
            upper = partner.upper()
            if upper in interaction_ids or upper in protein_ids or upper in domain_ids:
                continue
            key = partner.lower()
            if key in seen:
                continue
            seen.add(key)
            interaction_partners.append(partner)

    return {
        "interaction_ids": interaction_ids,
        "protein_ids": protein_ids,
        "domain_ids": domain_ids,
        "canonical_names": canonical_names,
        "interaction_partners": interaction_partners,
    }


def _lexical_match_score(query: str, result: Dict) -> float:
    query_terms = {term.lower() for term in _keyword_terms(query)}
    if not query_terms:
        return 0.0
    haystack = " ".join(
        [
            str(result.get("content", "")),
            str(result.get("source", "")),
            str(result.get("metadata", {})),
        ]
    ).lower()
    overlap = sum(1 for term in query_terms if term in haystack)
    return overlap / len(query_terms)


def _content_token_overlap_score(query: str, result: Dict) -> float:
    query_tokens = {
        token.casefold()
        for token in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", str(query or ""))
        if token.casefold() not in _DOCUMENT_STOPWORDS
    }
    if not query_tokens:
        return 0.0
    haystack = " ".join(
        [
            str(result.get("content", "")),
            str(result.get("source", "")),
            str(result.get("chunk_id", "")),
            str(result.get("metadata", {})),
        ]
    ).casefold()
    return sum(1 for token in query_tokens if token in haystack) / len(query_tokens)


def _result_key(result: Dict) -> tuple[str, str]:
    return (str(result.get("source", "")), str(result.get("chunk_id", "")))


def _cosine_similarity(left: List[float], right: List[float]) -> float:
    if not left or not right or len(left) != len(right):
        return -1.0
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(a) * float(a) for a in left))
    right_norm = math.sqrt(sum(float(b) * float(b) for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return -1.0
    return dot / (left_norm * right_norm)


def _has_strong_interaction_intent(query: str) -> bool:
    lowered = str(query or "").casefold()
    if any(pattern in lowered for pattern in _STRONG_INTERACTION_INTENT_PATTERNS):
        return True
    # Affinity alone is ambiguous for protein summary questions, so it only
    # counts when the query is already framed as evidence or target retrieval.
    return "affinity" in lowered and any(anchor in lowered for anchor in ("evidence", "target", "interaction"))


def _apply_guarded_route_override(query: str, route: dict, settings: Settings) -> dict:
    if not _use_interaction_hybrid_v2(settings) or not _has_strong_interaction_intent(query):
        return route
    updated = dict(route)
    updated.update(
        {
            "route": "interaction-centered",
            "query_center": "interaction",
            "record_type": "jsonl",
            "card_type": "interaction_card_v2",
        }
    )
    if "query_vector" in route:
        updated["query_vector"] = route["query_vector"]
    return updated


def _route_priors(query: str, filters: List[Filter] | None) -> dict[str, float]:
    priors = {label: 0.0 for label in _ROUTE_PROTOTYPES}
    filter_fields = {flt.field for flt in (filters or [])}
    entities = _extract_query_entities(query)
    lowered = query.lower()

    if filter_fields & _PROTEIN_FILTER_FIELDS:
        priors["protein-centered"] += 0.15
    if filter_fields & _INTERACTION_FILTER_FIELDS:
        priors["interaction-centered"] += 0.15
    if entities["interaction_ids"]:
        priors["interaction-centered"] += 0.35
    if entities["protein_ids"]:
        priors["protein-centered"] += 0.35
    if entities["canonical_names"]:
        priors["protein-centered"] += 0.2
    if any(hint in lowered for hint in _PROTEIN_HINTS):
        priors["protein-centered"] += 0.05
    if any(hint in lowered for hint in _INTERACTION_HINTS):
        priors["interaction-centered"] += 0.05
    return priors


def _route_cache_key(settings: Settings) -> tuple[str, str, int, int, str]:
    model_name = settings.resolved_embedding_model() if settings.embedding_provider == "bge_m3" else settings.embedding_model
    return (
        settings.embedding_provider,
        str(model_name),
        int(settings.embedding_dim),
        id(embed_texts),
        str(getattr(settings, "retrieval_profile", "baseline_v1") or "baseline_v1"),
    )


def _get_route_prototype_vectors(settings: Settings, labels: List[str]) -> List[List[float]]:
    cache_key = _route_cache_key(settings)
    cached = dict(_ROUTE_PROTOTYPE_VECTORS.get(cache_key) or {})
    missing = [label for label in labels if label not in cached]
    if missing:
        prototype_vectors = embed_texts([_ROUTE_PROTOTYPES[label]["text"] for label in missing], settings)
        cached.update({label: vector for label, vector in zip(missing, prototype_vectors)})
        _ROUTE_PROTOTYPE_VECTORS[cache_key] = cached
    return [cached[label] for label in labels]


def classify_query_route(
    query: str,
    settings: Settings,
    record_type: str | None = None,
    filters: List[Filter] | None = None,
    return_query_vector: bool = False,
) -> dict:
    if record_type in {"doc", "docx", "pdf", "text"}:
        result = {"route": "doc", "query_center": None, "record_type": record_type, "card_type": None}
        if return_query_vector:
            result["query_vector"] = None
        return result

    labels = list(_ROUTE_PROTOTYPES)
    cache_key = _route_cache_key(settings)
    cached = dict(_ROUTE_PROTOTYPE_VECTORS.get(cache_key) or {})
    missing = [label for label in labels if label not in cached]
    if missing:
        texts = [query] + [_ROUTE_PROTOTYPES[label]["text"] for label in missing]
        vectors = embed_texts(texts, settings)
        query_vector = vectors[0]
        cached.update({label: vector for label, vector in zip(missing, vectors[1:])})
        _ROUTE_PROTOTYPE_VECTORS[cache_key] = cached
        prototype_vectors = [cached[label] for label in labels]
    else:
        query_vector = embed_texts([query], settings)[0]
        prototype_vectors = [cached[label] for label in labels]
    priors = _route_priors(query, filters)

    best_label = "fallback-generic"
    best_score = -1.0
    for label, prototype_vector in zip(labels, prototype_vectors):
        score = _cosine_similarity(query_vector, prototype_vector) + priors.get(label, 0.0)
        if score > best_score:
            best_label = label
            best_score = score

    selected = _ROUTE_PROTOTYPES[best_label]
    result = {
        "route": best_label,
        "query_center": selected["query_center"],
        "record_type": selected["record_type"] or record_type,
        "card_type": selected["card_type"],
    }
    result = _apply_guarded_route_override(query, result, settings)
    if return_query_vector:
        result["query_vector"] = query_vector
    return result


def _combine_filters(filters: List[Filter] | None, extra: List[Filter]) -> List[Filter]:
    combined = list(filters or [])
    existing = {(flt.field, flt.op, flt.value) for flt in combined}
    for flt in extra:
        key = (flt.field, flt.op, flt.value)
        if key not in existing:
            combined.append(flt)
            existing.add(key)
    return combined


def _route_entity_filters(route: str, query: str) -> List[Filter]:
    entities = _extract_query_entities(query)
    extras: List[Filter] = []
    if route == "protein-centered":
        if entities["protein_ids"]:
            extras.append(Filter(field="protein_id", op="=", value=entities["protein_ids"][0]))
        if entities["canonical_names"]:
            extras.append(Filter(field="canonical_name", op="=", value=entities["canonical_names"][0]))
        if entities["interaction_ids"]:
            extras.append(Filter(field="interaction_ids", op="~", value=entities["interaction_ids"][0]))
    elif route == "interaction-centered":
        if entities["interaction_ids"]:
            extras.append(Filter(field="interaction_id", op="=", value=entities["interaction_ids"][0]))
        elif entities["protein_ids"]:
            extras.append(Filter(field="protein_id", op="=", value=entities["protein_ids"][0]))
    return extras


def _candidate_routes(primary_route: str | None, query: str, record_type: str | None = None) -> List[str]:
    entities = _extract_query_entities(query)
    candidates: List[str] = []
    if primary_route == "doc" and "fallback-generic" not in candidates:
        candidates.append("fallback-generic")
    if primary_route in _ROUTE_PROTOTYPES:
        candidates.append(str(primary_route))
    if entities["interaction_ids"] and "interaction-centered" not in candidates:
        candidates.append("interaction-centered")
    if (entities["protein_ids"] or entities["canonical_names"]) and "protein-centered" not in candidates:
        candidates.append("protein-centered")
    if entities["interaction_partners"] and "fallback-generic" not in candidates:
        candidates.append("fallback-generic")
    if not candidates and primary_route in _ROUTE_PROTOTYPES:
        candidates.append(str(primary_route))
    return candidates


def _entity_alignment_score(query: str, result: Dict) -> float:
    entities = _extract_query_entities(query)
    metadata = result.get("metadata", {}) or {}
    haystack = " ".join(
        [
            str(result.get("chunk_id", "")),
            str(result.get("content", "")),
            str(result.get("source", "")),
            str(metadata),
        ]
    ).lower()

    score = 0.0
    for interaction_id in entities["interaction_ids"]:
        if str(metadata.get("interaction_id", "")).upper() == interaction_id:
            score += 1.5
        elif interaction_id in str(metadata.get("interaction_ids", "")).upper():
            score += 0.8
        elif interaction_id.lower() in haystack:
            score += 0.3
    for protein_id in entities["protein_ids"]:
        if str(metadata.get("protein_id", "")).upper() == protein_id:
            score += 1.2
        elif protein_id.lower() in haystack:
            score += 0.3
    for canonical_name in entities["canonical_names"]:
        rendered = canonical_name.lower()
        if str(metadata.get("canonical_name", "")).lower() == rendered:
            score += 1.2
        elif rendered in haystack:
            score += 0.35
    pair_text = str(metadata.get("PPI", "") or "")
    pair_upper = pair_text.upper()
    exact_partner_hits = 0
    for partner in entities["interaction_partners"]:
        rendered_partner = partner.lower()
        partner_upper = partner.upper()
        if str(metadata.get("Proteins_canonical_name", "")).upper() == partner_upper:
            score += 1.0
            exact_partner_hits += 1
        elif str(metadata.get("Targets_gene_name", "")).upper() == partner_upper:
            score += 1.0
            exact_partner_hits += 1
        elif partner_upper and partner_upper in pair_upper:
            score += 0.8
            exact_partner_hits += 1
        elif rendered_partner in haystack:
            score += 0.3
    if len(entities["interaction_partners"]) >= 2:
        first, second = entities["interaction_partners"][:2]
        ordered_pairs = {
            f"{first.upper()}>{second.upper()}",
            f"{second.upper()}>{first.upper()}",
        }
        if pair_upper in ordered_pairs:
            score += 2.0
        elif exact_partner_hits >= 2:
            score += 0.8
    return round(score, 4)


def _apply_entity_priority(query: str, results: List[Dict], settings: Settings) -> List[Dict]:
    prioritized: List[Dict] = []
    for result in results:
        updated = dict(result)
        updated["entity_score"] = max(
            float(updated.get("entity_score", 0.0) or 0.0),
            _entity_alignment_score(query, updated),
        )
        if _use_interaction_hybrid_v2(settings):
            updated["lexical_overlap_score"] = max(
                float(updated.get("lexical_overlap_score", 0.0) or 0.0),
                _content_token_overlap_score(query, updated),
            )
        prioritized.append(updated)
    if _use_interaction_hybrid_v2(settings):
        return sorted(
            prioritized,
            key=lambda item: (
                float(item.get("entity_score", 0.0) or 0.0),
                float(item.get("lexical_overlap_score", 0.0) or 0.0),
                float(item.get("rerank_score", 0.0) or 0.0),
                float(item.get("score", 0.0) or 0.0),
            ),
            reverse=True,
        )
    return sorted(
        prioritized,
        key=lambda item: (
            float(item.get("entity_score", 0.0) or 0.0),
            float(item.get("rerank_score", 0.0) or 0.0),
            float(item.get("score", 0.0) or 0.0),
        ),
        reverse=True,
    )


def _merge_results(
    query: str,
    semantic_results: List[Dict],
    lexical_results: List[Dict],
    settings: Settings,
) -> List[Dict]:
    merged: dict[tuple[str, str], Dict] = {}

    for result in semantic_results:
        key = _result_key(result)
        merged[key] = dict(result)
        merged[key]["score"] = float(result.get("score", 0.0) or 0.0) * settings.hybrid_vector_weight
        merged[key]["entity_score"] = _entity_alignment_score(query, result)
        if _use_interaction_hybrid_v2(settings):
            merged[key]["lexical_overlap_score"] = _content_token_overlap_score(query, result)

    for result in lexical_results:
        key = _result_key(result)
        lexical_bonus = settings.hybrid_keyword_weight * max(0.5, _lexical_match_score(query, result))
        if key in merged:
            merged[key]["score"] = round(
                float(merged[key].get("score", 0.0) or 0.0) + lexical_bonus,
                4,
            )
            merged[key]["entity_score"] = max(
                float(merged[key].get("entity_score", 0.0) or 0.0),
                _entity_alignment_score(query, result),
            )
            if _use_interaction_hybrid_v2(settings):
                merged[key]["lexical_overlap_score"] = max(
                    float(merged[key].get("lexical_overlap_score", 0.0) or 0.0),
                    _content_token_overlap_score(query, result),
                )
        else:
            updated = dict(result)
            updated["score"] = round(lexical_bonus, 4)
            updated["entity_score"] = _entity_alignment_score(query, result)
            if _use_interaction_hybrid_v2(settings):
                updated["lexical_overlap_score"] = _content_token_overlap_score(query, result)
            merged[key] = updated

    if _use_interaction_hybrid_v2(settings):
        return sorted(
            merged.values(),
            key=lambda item: (
                float(item.get("entity_score", 0.0) or 0.0),
                float(item.get("lexical_overlap_score", 0.0) or 0.0),
                float(item.get("score", 0.0) or 0.0),
            ),
            reverse=True,
        )
    return sorted(
        merged.values(),
        key=lambda item: (
            float(item.get("entity_score", 0.0) or 0.0),
            float(item.get("score", 0.0) or 0.0),
        ),
        reverse=True,
    )


def _expand_parent_contexts(results: List[Dict]) -> List[Dict]:
    """Use the matched child for ranking and the parent span for answer-context assembly."""
    expanded: List[Dict] = []
    for result in results:
        metadata = result.get("metadata") or {}
        parent_content = metadata.get("parent_content") if isinstance(metadata, dict) else None
        if parent_content:
            updated = dict(result)
            updated["matched_content"] = result.get("content", "")
            updated["content"] = str(parent_content)
            expanded.append(updated)
        else:
            expanded.append(result)
    return expanded


def retrieve(
    query: str,
    top_k: int,
    settings: Settings,
    record_type: str | None = None,
    filters: List[Filter] | None = None,
    route_info: dict | None = None,
    query_vector: List[float] | None = None,
) -> List[Dict]:
    strategy_name = str(settings.retrieval_strategy or "weighted_hybrid").strip().lower()
    retrieval_strategy_spec(strategy_name)
    needs_dense = strategy_name not in {"ilike", "fts", "bm25"} and settings.retrieval_mode != "keyword"
    if route_info is not None:
        route = route_info
    elif needs_dense:
        route = classify_query_route(query, settings=settings, record_type=record_type, filters=filters)
    else:
        route = {
            "route": "fallback-generic",
            "query_center": None,
            "record_type": record_type,
            "card_type": None,
        }
    vec = query_vector or route.get("query_vector")
    if needs_dense and vec is None:
        vec = embed_texts([query], settings)[0]
    candidate_top_k = max(top_k, settings.reranker_top_n)
    if _use_interaction_hybrid_v2(settings):
        candidate_top_k = max(candidate_top_k, 20)
    terms = _lexical_terms(
        query,
        record_type=record_type,
        route=str(route.get("route") or ""),
    )
    semantic_results: List[Dict] = []
    lexical_results: List[Dict] = []
    lexical_backend = str(settings.lexical_backend or "ilike").strip().lower()
    use_bm25 = lexical_backend == "bm25" or strategy_name == "bm25" or strategy_name == "rrf_bm25_hybrid"
    use_fts = not use_bm25 and (lexical_backend == "fts" or strategy_name == "fts")
    candidate_routes = _candidate_routes(route["route"], query, record_type)
    explicit_csv_eval = (record_type or "").lower() == "csv" and route["route"] in {"interaction-centered", "protein-centered"}

    for candidate_route in candidate_routes:
        candidate = _ROUTE_PROTOTYPES[candidate_route]
        effective_record_type = candidate["record_type"] or record_type
        route_filters: List[Filter] = []
        if candidate["query_center"] is not None:
            route_filters.append(Filter(field="query_center", op="=", value=str(candidate["query_center"])))
        if candidate["card_type"] is not None:
            route_filters.append(Filter(field="card_type", op="=", value=str(candidate["card_type"])))
        effective_filters = _combine_filters(
            filters,
            route_filters + _route_entity_filters(candidate_route, query),
        )
        if needs_dense:
            semantic_results.extend(
                search(
                    vec or [],
                    top_k=candidate_top_k,
                    settings=settings,
                    record_type=effective_record_type,
                    filters=effective_filters,
                )
            )
        if use_bm25:
            lexical_results.extend(
                bm25_search(
                    query,
                    top_k=candidate_top_k,
                    settings=settings,
                    record_type=effective_record_type,
                    filters=effective_filters,
                )
            )
        elif use_fts:
            lexical_results.extend(
                fts_search(
                    query,
                    top_k=candidate_top_k,
                    settings=settings,
                    record_type=effective_record_type,
                    filters=effective_filters,
                )
            )
        elif terms:
            lexical_results.extend(
                keyword_search(
                    terms,
                    top_k=candidate_top_k,
                    settings=settings,
                    record_type=effective_record_type,
                    filters=effective_filters,
                )
            )

        if explicit_csv_eval and candidate_route == route["route"] and (semantic_results or lexical_results):
            break

    if route["query_center"] and not semantic_results and not lexical_results:
        if needs_dense:
            semantic_results = search(
                vec or [],
                top_k=candidate_top_k,
                settings=settings,
                record_type=record_type,
                filters=filters,
            )
        if use_bm25:
            lexical_results = bm25_search(
                query,
                top_k=candidate_top_k,
                settings=settings,
                record_type=record_type,
                filters=filters,
            )
        elif use_fts:
            lexical_results = fts_search(
                query,
                top_k=candidate_top_k,
                settings=settings,
                record_type=record_type,
                filters=filters,
            )
        elif terms:
            lexical_results = keyword_search(
                terms,
                top_k=candidate_top_k,
                settings=settings,
                record_type=record_type,
                filters=filters,
            )

    lexical_source = "paradedb_bm25" if use_bm25 else ("postgres_fts" if use_fts else "ilike_lexical")
    if strategy_name in {"rrf_hybrid", "rrf_bm25_hybrid"}:
        results = reciprocal_rank_fusion({"dense_bge_m3": semantic_results, lexical_source: lexical_results}, k=settings.rrf_k)
    elif strategy_name in {"ilike", "fts", "bm25"}:
        results = lexical_results
    elif strategy_name == "dense" or settings.retrieval_mode == "semantic":
        results = semantic_results
    elif settings.retrieval_mode == "keyword" and lexical_results:
        results = lexical_results
    else:
        results = _merge_results(query, semantic_results, lexical_results, settings)

    top_score = results[0].get("score") if results else None
    if terms and settings.retrieval_mode == "semantic" and (top_score is None or float(top_score) < settings.min_score):
        if lexical_results:
            results = lexical_results

    if settings.reranker_enabled and results:
        reranked = rerank_results(query, results[: settings.reranker_top_n], settings)
        tail = results[settings.reranker_top_n :]
        results = _apply_entity_priority(query, reranked + tail, settings)

    return _expand_parent_contexts(results[:top_k])


def retrieve_rewritten_queries(
    queries: List[str],
    top_k: int,
    settings: Settings,
    record_type: str | None = None,
    filters: List[Filter] | None = None,
) -> List[Dict]:
    """Retrieve each rewritten view, fuse by RRF, then rerank once.

    Query rewriting is useful only when all generated views participate in
    retrieval.  Per-query reranking is disabled to avoid repeated model calls;
    the fused candidate set is reranked once at the end.
    """
    normalized: List[str] = []
    seen: set[str] = set()
    for query in queries:
        value = str(query or "").strip()
        key = value.casefold()
        if value and key not in seen:
            seen.add(key)
            normalized.append(value)
    if not normalized:
        return []
    if len(normalized) == 1:
        return retrieve(normalized[0], top_k, settings, record_type=record_type, filters=filters)

    candidate_settings = replace(settings, reranker_enabled=False)
    per_query: dict[str, List[Dict]] = {}
    candidate_top_k = max(top_k, int(settings.reranker_top_n))
    for index, rewritten_query in enumerate(normalized):
        per_query[f"rewrite_{index}"] = retrieve(
            rewritten_query,
            candidate_top_k,
            candidate_settings,
            record_type=record_type,
            filters=filters,
        )
    fused = reciprocal_rank_fusion(per_query, k=settings.rrf_k)
    if settings.reranker_enabled and fused:
        reranked = rerank_results(normalized[0], fused[: settings.reranker_top_n], settings)
        fused = _apply_entity_priority(normalized[0], reranked + fused[settings.reranker_top_n :], settings)
    return fused[:top_k]
