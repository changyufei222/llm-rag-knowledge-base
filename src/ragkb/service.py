from __future__ import annotations

import asyncio
from dataclasses import replace
import os
import re
import time
from typing import Any

import psycopg

from ragkb.answer.generator import build_answer
from ragkb.config import Settings
from ragkb.ingest.pipeline import run_ingest
from ragkb.quality import deepchecks
from ragkb.quality.checks import run_answer_quality_checks
from ragkb.quality.evidence_gate import EvidenceGatePolicy, evaluate_query_evidence_gate
from ragkb.reasoning.compression import assemble_solver_prompt, compress_prompt
from ragkb.reasoning.steps import make_reasoning_step
from ragkb.retrieval.filters import Filter, parse_filters
from ragkb.retrieval.query_rewrite import primary_retrieval_query, rewrite_query
from ragkb.retrieval.retriever import classify_query_route, retrieve, retrieve_rewritten_queries
from ragkb.runtime_cache import QUERY_CACHE, clear_all_runtime_caches, make_cache_key, runtime_cache_summary
from ragkb.runtime_status import bootstrap_status, index_status, readiness_status
from ragkb.search_payloads import assemble_evidence_bundle as _assemble_evidence_bundle, compact_metadata, format_context
from ragkb.storage.pgvector_store import fetch_related_rows, get_chunk, keyword_search, list_sources
from ragkb.wsl_pg import resolve_loopback_pg_host, warm_wsl_postgres_route


def assemble_evidence_bundle(
    query: str,
    contexts: list[dict[str, Any]],
    settings: Settings,
) -> dict[str, Any] | None:
    return _assemble_evidence_bundle(
        query=query,
        contexts=contexts,
        settings=settings,
        fetch_related_rows_fn=fetch_related_rows,
    )


def _fallback_keyword_terms(query: str) -> list[str]:
    seen: set[str] = set()
    terms: list[str] = []
    for token in re.findall(r"[A-Za-z0-9_-]{3,}", query):
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(token)
    return terms[:12]


def _build_query_diagnostics(settings: Settings, engine: str) -> dict[str, Any]:
    return {
        "engine": engine,
        "providers": {
            "embedding_provider": settings.embedding_provider,
            "reranker_provider": settings.reranker_provider if settings.reranker_enabled else "disabled",
            "llm_provider": settings.llm_provider,
            "answer_mode": settings.answer_mode,
        },
        "stage_timings_ms": {},
        "degradations": [],
        "failures": [],
        "cache": {
            "query": "disabled" if not settings.query_cache_enabled else "miss",
            "rerank": "disabled" if not settings.rerank_cache_enabled else "cold",
            "prompt": "disabled" if not settings.prompt_cache_enabled else "cold",
        },
    }


def _record_stage_timing(diagnostics: dict[str, Any], stage: str, started: float) -> None:
    diagnostics.setdefault("stage_timings_ms", {})[stage] = round((time.perf_counter() - started) * 1000, 2)


def _build_query_cache_key(
    *,
    settings: Settings,
    query: str,
    top_k: int,
    record_type: str | None,
    filters: list[str],
    include_answer: bool,
    include_evidence: bool,
    include_reasoning_steps: bool,
    enable_prompt_compression: bool,
    answer_mode: str | None,
    engine: str,
) -> str:
    return make_cache_key(
        "query",
        settings.pg_table,
        settings.embedding_provider,
        settings.embedding_model,
        settings.reranker_provider if settings.reranker_enabled else "disabled",
        settings.reranker_model,
        settings.llm_provider,
        settings.llm_model,
        answer_mode or settings.answer_mode,
        engine,
        settings.query_rewrite_mode,
        query,
        top_k,
        record_type,
        filters,
        include_answer,
        include_evidence,
        include_reasoning_steps,
        enable_prompt_compression,
    )


def _mark_cache_status(diagnostics: dict[str, Any], *, query: str | None = None, rerank: str | None = None, prompt: str | None = None) -> None:
    cache_state = diagnostics.setdefault("cache", {})
    if query is not None:
        cache_state["query"] = query
    if rerank is not None:
        cache_state["rerank"] = rerank
    if prompt is not None:
        cache_state["prompt"] = prompt


def _apply_cached_response_metadata(
    *,
    cached_response: dict[str, Any],
    settings: Settings,
    engine: str,
    enable_online_quality_monitoring: bool,
    cache_lookup_ms: float,
) -> dict[str, Any]:
    response = dict(cached_response)
    diagnostics = dict(response.get("diagnostics") or {})
    original_stage_timings = dict(diagnostics.get("stage_timings_ms") or {})
    diagnostics["origin_stage_timings_ms"] = original_stage_timings
    diagnostics["stage_timings_ms"] = {"cache_lookup": round(cache_lookup_ms, 2)}
    diagnostics["cache_saved_ms"] = round(
        max(0.0, sum(float(value) for value in original_stage_timings.values()) - float(cache_lookup_ms)),
        2,
    )
    diagnostics["served_from_cache"] = True
    diagnostics.setdefault("providers", {}).update(
        {
            "embedding_provider": settings.embedding_provider,
            "reranker_provider": settings.reranker_provider if settings.reranker_enabled else "disabled",
            "llm_provider": settings.llm_provider,
            "answer_mode": settings.answer_mode,
        }
    )
    diagnostics["engine"] = engine
    _mark_cache_status(
        diagnostics,
        query="hit",
        rerank=(diagnostics.get("cache") or {}).get("rerank"),
        prompt=(diagnostics.get("cache") or {}).get("prompt"),
    )
    if enable_online_quality_monitoring:
        diagnostics.setdefault("monitoring", {})
    response["diagnostics"] = diagnostics
    return response


def _record_degradation(
    diagnostics: dict[str, Any],
    *,
    stage: str,
    message: str,
    error: Exception | str | None = None,
    fallback: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "stage": stage,
        "message": message,
    }
    if fallback:
        payload["fallback"] = fallback
    if error is not None:
        payload["error"] = str(error)
    diagnostics.setdefault("degradations", []).append(payload)


def _record_failure(diagnostics: dict[str, Any], *, stage: str, error: Exception | str) -> None:
    diagnostics.setdefault("failures", []).append(
        {
            "stage": stage,
            "error": str(error),
        }
    )


def plan_query_execution(
    query: str,
    *,
    settings: Settings,
    record_type: str | None,
    parsed_filters: list[Filter],
    include_reasoning_steps: bool,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    lexical_only = str(settings.retrieval_strategy or "").strip().lower() in {"ilike", "fts"} or settings.retrieval_mode == "keyword"
    try:
        route_info = (
            {
                "route": "fallback-generic",
                "query_center": None,
                "record_type": record_type,
                "card_type": None,
                "query_vector": None,
            }
            if lexical_only
            else classify_query_route(
                query,
                settings=settings,
                record_type=record_type,
                filters=parsed_filters,
                return_query_vector=True,
            )
        )
    except Exception as exc:
        route = "doc" if record_type in {"doc", "docx", "pdf", "text"} else "fallback-generic"
        route_info = {
            "route": route,
            "query_center": None,
            "record_type": record_type,
            "card_type": None,
            "query_vector": None,
        }
        _record_degradation(
            diagnostics,
            stage="planner",
            message="Route classification failed; falling back to a generic route.",
            error=exc,
            fallback=route,
        )
    _record_stage_timing(diagnostics, "planner", started)
    route = route_info.get("route") or record_type
    reasoning_steps: list[dict[str, Any]] = []
    if include_reasoning_steps:
        reasoning_steps.append(
            make_reasoning_step(
                "planner",
                f"Selected route {route or record_type or 'default'} for the incoming query.",
                status="degraded" if diagnostics.get("degradations") else "ok",
                data={
                    "route": route,
                    "query_center": route_info.get("query_center"),
                    "record_type": route_info.get("record_type"),
                },
            )
        )
    diagnostics["route_info"] = {
        "route": route,
        "query_center": route_info.get("query_center"),
        "record_type": route_info.get("record_type"),
    }
    return {
        "route_info": route_info,
        "route": route,
        "reasoning_steps": reasoning_steps,
    }


def retrieve_query_contexts(
    query: str,
    *,
    top_k: int,
    settings: Settings,
    record_type: str | None,
    parsed_filters: list[Filter],
    route_info: dict[str, Any],
    include_reasoning_steps: bool,
    diagnostics: dict[str, Any],
    reasoning_steps: list[dict[str, Any]] | None = None,
    retrieval_queries: list[str] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    contexts: list[dict[str, Any]] = []
    retrieval_settings = settings
    try:
        if retrieval_queries and len(retrieval_queries) > 1:
            contexts = retrieve_rewritten_queries(
                retrieval_queries,
                top_k=top_k,
                settings=settings,
                record_type=record_type,
                filters=parsed_filters,
            )
        else:
            contexts = retrieve(
                query=query,
                top_k=top_k,
                settings=settings,
                record_type=record_type,
                filters=parsed_filters,
                route_info=route_info,
                query_vector=route_info.get("query_vector"),
            )
    except Exception as exc:
        rerank_retry_error: Exception | None = None
        if settings.reranker_enabled:
            retrieval_settings = replace(settings, reranker_enabled=False)
            try:
                if retrieval_queries and len(retrieval_queries) > 1:
                    contexts = retrieve_rewritten_queries(
                        retrieval_queries,
                        top_k=top_k,
                        settings=retrieval_settings,
                        record_type=record_type,
                        filters=parsed_filters,
                    )
                else:
                    contexts = retrieve(
                        query=query,
                        top_k=top_k,
                        settings=retrieval_settings,
                        record_type=record_type,
                        filters=parsed_filters,
                        route_info=route_info,
                        query_vector=route_info.get("query_vector"),
                    )
                _record_degradation(
                    diagnostics,
                    stage="retrieval",
                    message="Primary retrieval failed with reranking enabled; retried without reranking.",
                    error=exc,
                    fallback="reranker_disabled",
                )
            except Exception as retry_exc:
                rerank_retry_error = retry_exc
        if not contexts:
            terms = _fallback_keyword_terms(query)
            if terms:
                try:
                    contexts = keyword_search(
                        terms,
                        top_k=top_k,
                        settings=replace(retrieval_settings, reranker_enabled=False),
                        record_type=record_type,
                        filters=parsed_filters,
                    )
                    _record_degradation(
                        diagnostics,
                        stage="retrieval",
                        message="Vector retrieval failed; fell back to keyword-only retrieval.",
                        error=rerank_retry_error or exc,
                        fallback="keyword_only",
                    )
                except Exception as keyword_exc:
                    _record_failure(diagnostics, stage="retrieval", error=keyword_exc)
            else:
                _record_failure(diagnostics, stage="retrieval", error=rerank_retry_error or exc)
    _record_stage_timing(diagnostics, "retrieval", started)

    evidence_bundle = assemble_evidence_bundle(query, contexts, retrieval_settings)
    updated_steps = list(reasoning_steps or [])
    if include_reasoning_steps:
        anchor = (evidence_bundle or {}).get("anchor", {})
        status = "degraded" if any(item.get("stage") == "retrieval" for item in diagnostics.get("degradations", [])) else "ok"
        updated_steps.extend(
            [
                make_reasoning_step(
                    "anchor_resolution",
                    f"Resolved anchor identifiers for the {(evidence_bundle or {}).get('query_center', 'unknown')} query.",
                    status=status,
                    data={
                        "query_center": (evidence_bundle or {}).get("query_center"),
                        "interaction_id": anchor.get("interaction_id"),
                        "protein_id": anchor.get("protein_id"),
                        "protein_display_name": anchor.get("protein_display_name"),
                    },
                ),
                make_reasoning_step(
                    "worker_evidence_fetch",
                    f"Fetched {len(contexts)} contexts and {len(((evidence_bundle or {}).get('tables') or {}))} related tables.",
                    status=status,
                    data={
                        "context_count": len(contexts),
                        "table_names": sorted((((evidence_bundle or {}).get("tables")) or {}).keys()),
                    },
                ),
            ]
        )
    diagnostics["result_count"] = len(contexts)
    return {
        "contexts": contexts,
        "evidence_bundle": evidence_bundle,
        "reasoning_steps": updated_steps,
    }


def evaluate_pre_generation_evidence(
    query: str,
    *,
    contexts: list[dict[str, Any]],
    settings: Settings,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    if not settings.evidence_gate_enabled:
        result = {"passed": True, "reason": None, "action": "answer", "disabled": True}
    else:
        policy = EvidenceGatePolicy(
            min_evidence_items=settings.evidence_gate_min_items,
            min_rerank_score=settings.evidence_gate_min_rerank_score,
            min_score_margin=settings.evidence_gate_min_score_margin,
            min_entity_match_rate=settings.evidence_gate_min_entity_match_rate,
        )
        result = evaluate_query_evidence_gate(query, contexts, policy=policy)
    diagnostics["pre_generation_evidence_gate"] = result
    return result


def build_evidence_gate_response(gate: dict[str, Any]) -> str:
    reason = str(gate.get("reason") or "insufficient_evidence")
    action = str(gate.get("action") or "clarify")
    return f"Unable to produce an evidence-grounded answer: {reason}. Recommended next action: {action}."


def generate_query_answer(
    query: str,
    *,
    contexts: list[dict[str, Any]],
    settings: Settings,
    evidence_bundle: dict[str, Any] | None,
    include_reasoning_steps: bool,
    enable_prompt_compression: bool,
    diagnostics: dict[str, Any],
    reasoning_steps: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()
    compression_result = compress_prompt(
        assemble_solver_prompt(
            query=query,
            evidence_bundle=evidence_bundle,
            contexts=contexts,
        ),
        enabled=enable_prompt_compression,
        min_tokens=settings.prompt_compression_min_tokens,
    )
    compression_stats = compression_result["stats"]

    answer: str | None = None
    try:
        build_answer_kwargs: dict[str, Any] = {
            "evidence_bundle": evidence_bundle,
        }
        if enable_prompt_compression:
            build_answer_kwargs["compression_result"] = compression_result
        answer = build_answer(
            query,
            contexts,
            settings,
            **build_answer_kwargs,
        )
    except Exception as exc:
        if settings.answer_mode == "openai":
            fallback_settings = replace(settings, answer_mode="extractive")
            try:
                answer = build_answer(
                    query,
                    contexts,
                    fallback_settings,
                    evidence_bundle=evidence_bundle,
                )
                _record_degradation(
                    diagnostics,
                    stage="answer",
                    message="LLM answer generation failed; fell back to extractive answering.",
                    error=exc,
                    fallback="extractive_answer",
                )
            except Exception as fallback_exc:
                _record_failure(diagnostics, stage="answer", error=fallback_exc)
        else:
            _record_failure(diagnostics, stage="answer", error=exc)

    _record_stage_timing(diagnostics, "answer", started)
    updated_steps = list(reasoning_steps or [])
    if include_reasoning_steps:
        status = "degraded" if any(item.get("stage") == "answer" for item in diagnostics.get("degradations", [])) else "ok"
        updated_steps.append(
            make_reasoning_step(
                "solver_synthesis",
                "Generated the final structured answer from the assembled evidence bundle.",
                status=status,
                data={
                    "answer_mode": settings.answer_mode,
                    "answer_preview": (answer or "")[:120],
                },
            )
        )
        if enable_prompt_compression:
            updated_steps.append(
                make_reasoning_step(
                    "prompt_compression",
                    "Compressed the assembled solver prompt while preserving critical evidence tokens.",
                    data=compression_stats,
                )
            )
    return {
        "answer": answer,
        "compression_stats": compression_stats,
        "reasoning_steps": updated_steps,
    }


def evaluate_query_quality(
    query: str,
    *,
    contexts: list[dict[str, Any]],
    answer: str | None,
    evidence_bundle: dict[str, Any] | None,
    reasoning_steps: list[dict[str, Any]] | None,
    compression_stats: dict[str, Any] | None,
    include_reasoning_steps: bool,
    diagnostics: dict[str, Any],
) -> dict[str, Any]:
    started = time.perf_counter()
    try:
        projected_steps = list(reasoning_steps or []) + [{"step_type": "quality_checks"}]
        quality_result = run_answer_quality_checks(
            query=query,
            answer=answer or "",
            contexts=contexts,
            evidence_bundle=evidence_bundle or {},
            reasoning_steps=projected_steps,
            compression_stats=compression_stats,
        )
    except Exception as exc:
        _record_failure(diagnostics, stage="quality_checks", error=exc)
        quality_result = {
            "passed": False,
            "failed_checks": ["quality_check_runtime_error"],
            "checks": [
                {
                    "name": "quality_check_runtime_error",
                    "passed": False,
                    "details": {"error": str(exc)},
                }
            ],
        }
    _record_stage_timing(diagnostics, "quality_checks", started)
    updated_steps = list(reasoning_steps or [])
    if include_reasoning_steps:
        status = "degraded" if diagnostics.get("failures") else "ok"
        updated_steps.append(
            make_reasoning_step(
                "quality_checks",
                "Recorded the local answer-quality checks for this response.",
                status=status,
                data=quality_result,
            )
        )
    diagnostics["quality_passed"] = bool(quality_result.get("passed"))
    return {
        "quality_checks": quality_result,
        "reasoning_steps": updated_steps,
    }


def probe_database(settings: Settings) -> dict[str, Any]:
    try:
        warm_wsl_postgres_route(settings.pg_host)
        resolved_host = resolve_loopback_pg_host(settings.pg_host)
        conn = psycopg.connect(
            host=resolved_host,
            port=settings.pg_port,
            dbname=settings.pg_db,
            user=settings.pg_user,
            password=settings.pg_password,
            connect_timeout=settings.pg_connect_timeout,
        )
        cur = conn.cursor()
        cur.execute("select 1")
        result = cur.fetchone()[0]
        conn.close()
        return {"ok": True, "result": result}
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def server_status(
    settings: Settings,
    *,
    runtime_warmup: dict[str, Any] | None = None,
    index_tables: list[str] | None = None,
    include_index_plan: bool = False,
) -> dict[str, Any]:
    db_probe = probe_database(settings)
    bootstrap = bootstrap_status(settings)
    indexes = index_status(settings, tables=index_tables, include_plan=include_index_plan)
    ready = readiness_status(
        settings,
        db_probe=db_probe,
        runtime_warmup=runtime_warmup,
        tables=index_tables,
    )
    warmup_ok = bool((runtime_warmup or {}).get("ok"))
    if ready.get("ok"):
        heat_state = "hot"
    elif db_probe.get("ok") and bootstrap.get("ok") and indexes.get("ok"):
        heat_state = "warming"
    else:
        heat_state = "degraded"
    return {
        "status": "ok",
        "pg_host": settings.pg_host,
        "pg_port": settings.pg_port,
        "pg_db": settings.pg_db,
        "pg_table": settings.pg_table,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_provider": settings.embedding_provider,
        "embedding_model": settings.embedding_model,
        "answer_mode": settings.answer_mode,
        "auth_enabled": bool(os.getenv("RAGKB_API_TOKEN")),
        "db_probe": db_probe,
        "bootstrap": bootstrap,
        "indexes": indexes,
        "runtime_warmup": runtime_warmup or {},
        "ready": ready,
        "heat_state": {
            "state": heat_state,
            "is_hot": ready.get("ok", False),
            "warmup_ok": warmup_ok,
            "ann_ready": bool(indexes.get("ok")),
            "cache": runtime_cache_summary(),
        },
        "monitoring": deepchecks.summarize_monitoring_activity(),
    }


def bootstrap_runtime_status(settings: Settings) -> dict[str, Any]:
    return bootstrap_status(settings)


def index_runtime_status(
    settings: Settings,
    *,
    tables: list[str] | None = None,
    include_plan: bool = False,
) -> dict[str, Any]:
    return index_status(settings, tables=tables, include_plan=include_plan)


def monitoring_runtime_status() -> dict[str, Any]:
    return deepchecks.summarize_monitoring_activity()


def readiness_report(
    settings: Settings,
    *,
    runtime_warmup: dict[str, Any] | None = None,
    tables: list[str] | None = None,
) -> dict[str, Any]:
    return readiness_status(
        settings,
        db_probe=probe_database(settings),
        runtime_warmup=runtime_warmup,
        tables=tables,
    )


def list_available_sources(
    settings: Settings,
    record_type: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    sources = list_sources(settings=settings, record_type=record_type, limit=limit)
    return {
        "count": len(sources),
        "record_type": record_type,
        "sources": sources,
    }


def get_document_chunk(
    settings: Settings,
    source: str,
    chunk_id: str,
) -> dict[str, Any]:
    row = get_chunk(settings=settings, source=source, chunk_id=chunk_id)
    if not row:
        return {"found": False, "source": source, "chunk_id": chunk_id}
    return {
        "found": True,
        "source": row["source"],
        "chunk_id": row["chunk_id"],
        "content": row["content"],
        "metadata": compact_metadata(row.get("metadata")),
    }


def query_knowledge(
    settings: Settings,
    query: str,
    top_k: int = 5,
    record_type: str | None = None,
    filters: list[str] | None = None,
    include_answer: bool = True,
    include_evidence: bool = False,
    include_reasoning_steps: bool = False,
    enable_prompt_compression: bool = False,
    enable_online_quality_monitoring: bool = False,
    answer_mode: str | None = None,
    engine: str = "langgraph",
) -> dict[str, Any]:
    parsed_filters = parse_filters(filters or [])
    effective_settings = replace(settings)
    effective_settings.answer_mode = answer_mode or effective_settings.answer_mode
    effective_settings.evidence_mode = "table" if include_evidence else "none"
    diagnostics = _build_query_diagnostics(effective_settings, engine)
    rewrite_result = rewrite_query(query, mode=effective_settings.query_rewrite_mode)
    retrieval_query = primary_retrieval_query(rewrite_result)
    diagnostics["query_rewrite"] = rewrite_result
    diagnostics["retrieval_queries"] = rewrite_result.get("rewritten_queries", [retrieval_query])
    cache_lookup_started = time.perf_counter()
    cache_key = _build_query_cache_key(
        settings=effective_settings,
        query=retrieval_query,
        top_k=top_k,
        record_type=record_type,
        filters=filters or [],
        include_answer=include_answer,
        include_evidence=include_evidence,
        include_reasoning_steps=include_reasoning_steps,
        enable_prompt_compression=enable_prompt_compression,
        answer_mode=answer_mode,
        engine=engine,
    )
    if effective_settings.query_cache_enabled:
        cached_response = QUERY_CACHE.get(cache_key)
        _record_stage_timing(diagnostics, "cache_lookup", cache_lookup_started)
        if cached_response is not None:
            cache_lookup_ms = float((diagnostics.get("stage_timings_ms") or {}).get("cache_lookup") or 0.0)
            response = _apply_cached_response_metadata(
                cached_response=cached_response,
                settings=effective_settings,
                engine=engine,
                enable_online_quality_monitoring=enable_online_quality_monitoring,
                cache_lookup_ms=cache_lookup_ms,
            )
            if enable_online_quality_monitoring:
                monitoring_summary = deepchecks.record_monitoring_result(
                    query=query,
                    response=response,
                    reasoning_steps=response.get("reasoning_steps"),
                    quality_checks=response.get("quality_checks"),
                    diagnostics=response.get("diagnostics"),
                    compression_stats=(response.get("diagnostics") or {}).get("compression"),
                    latency_alert_ms=effective_settings.monitor_latency_alert_ms,
                )
                response.setdefault("diagnostics", {})["monitoring"] = monitoring_summary
            return response
    else:
        _record_stage_timing(diagnostics, "cache_lookup", cache_lookup_started)

    contexts: list[dict[str, Any]] = []
    route: str | None = record_type
    answer: str | None = None
    evidence_bundle: dict[str, Any] | None = None
    reasoning_steps: list[dict[str, Any]] = []
    compression_stats: dict[str, Any] | None = None
    quality_checks: dict[str, Any] | None = None

    plan_result = plan_query_execution(
        retrieval_query,
        settings=effective_settings,
        record_type=record_type,
        parsed_filters=parsed_filters,
        include_reasoning_steps=include_reasoning_steps,
        diagnostics=diagnostics,
    )
    route_info = plan_result["route_info"]
    route = plan_result["route"]
    reasoning_steps = plan_result["reasoning_steps"]

    use_langgraph = include_answer and engine == "langgraph"
    if use_langgraph:
        from ragkb.graph.workflow import invoke_graph

        state = invoke_graph(
            query=query,
            retrieval_query=retrieval_query,
            settings=effective_settings,
            top_k=top_k,
            filters=parsed_filters,
            forced_route=record_type,
            diagnostics=diagnostics,
            retrieval_queries=rewrite_result.get("rewritten_queries"),
        )
        route = state.get("route")
        contexts = state.get("contexts", []) or []
        answer = state.get("answer")
        evidence_bundle = state.get("evidence_bundle")
        quality_checks = state.get("quality_checks")
        compression_stats = state.get("compression_stats")
        diagnostics = state.get("diagnostics") or diagnostics
        if include_reasoning_steps and state.get("reasoning_steps"):
            reasoning_steps = state.get("reasoning_steps", [])
        if quality_checks is None and reasoning_steps and reasoning_steps[-1].get("step_type") == "quality_checks":
            quality_checks = reasoning_steps[-1].get("data", {})
    else:
        retrieval_result = retrieve_query_contexts(
            retrieval_query,
            top_k=top_k,
            settings=effective_settings,
            record_type=record_type,
            parsed_filters=parsed_filters,
            route_info=route_info,
            include_reasoning_steps=include_reasoning_steps,
            diagnostics=diagnostics,
            reasoning_steps=reasoning_steps,
            retrieval_queries=rewrite_result.get("rewritten_queries"),
        )
        contexts = retrieval_result["contexts"]
        evidence_bundle = retrieval_result["evidence_bundle"]
        reasoning_steps = retrieval_result["reasoning_steps"]
        if include_answer:
            gate = evaluate_pre_generation_evidence(
                query,
                contexts=contexts,
                settings=effective_settings,
                diagnostics=diagnostics,
            )
            if gate["passed"]:
                answer_result = generate_query_answer(
                    query,
                    contexts=contexts,
                    settings=effective_settings,
                    evidence_bundle=evidence_bundle,
                    include_reasoning_steps=include_reasoning_steps,
                    enable_prompt_compression=enable_prompt_compression,
                    diagnostics=diagnostics,
                    reasoning_steps=reasoning_steps,
                )
                answer = answer_result["answer"]
                compression_stats = answer_result["compression_stats"]
                reasoning_steps = answer_result["reasoning_steps"]
            else:
                answer = build_evidence_gate_response(gate)
                if include_reasoning_steps:
                    reasoning_steps.append(
                        make_reasoning_step(
                            "pre_generation_evidence_gate",
                            "Blocked answer generation because retrieved evidence did not satisfy the gate.",
                            status="blocked",
                            data=gate,
                        )
                    )
            quality_result = evaluate_query_quality(
                query,
                contexts=contexts,
                answer=answer,
                evidence_bundle=evidence_bundle,
                reasoning_steps=reasoning_steps,
                compression_stats=compression_stats,
                include_reasoning_steps=include_reasoning_steps,
                diagnostics=diagnostics,
            )
            quality_checks = quality_result["quality_checks"]
            reasoning_steps = quality_result["reasoning_steps"]

    diagnostics["result_count"] = len(contexts)
    if compression_stats is not None:
        diagnostics["compression"] = compression_stats

    response = {
        "query": query,
        "record_type": record_type,
        "route": route,
        "filters": filters or [],
        "top_k": top_k,
        "engine": engine,
        "answer_mode": effective_settings.answer_mode,
        "answer": answer,
        "result_count": len(contexts),
        "results": [format_context(context) for context in contexts],
        "diagnostics": diagnostics,
        "evidence_gate": diagnostics.get("pre_generation_evidence_gate"),
    }
    if include_evidence:
        response["evidence"] = evidence_bundle or {}
    if include_reasoning_steps:
        response["reasoning_steps"] = reasoning_steps
    if quality_checks is not None:
        response["quality_checks"] = quality_checks
    if effective_settings.query_cache_enabled:
        QUERY_CACHE.set(
            cache_key,
            response,
            ttl_seconds=effective_settings.query_cache_ttl_seconds,
            max_entries=effective_settings.query_cache_max_entries,
        )
    if enable_online_quality_monitoring:
        monitoring_summary = deepchecks.record_monitoring_result(
            query=query,
            response=response,
            reasoning_steps=reasoning_steps,
            quality_checks=quality_checks,
            diagnostics=diagnostics,
            compression_stats=compression_stats,
            latency_alert_ms=effective_settings.monitor_latency_alert_ms,
        )
        response.setdefault("diagnostics", {})["monitoring"] = monitoring_summary
    return response


async def query_knowledge_async(**kwargs: Any) -> dict[str, Any]:
    return await asyncio.to_thread(query_knowledge, **kwargs)


async def batch_query_knowledge_async(
    *,
    settings: Settings,
    requests: list[dict[str, Any]],
    max_concurrency: int | None = None,
) -> dict[str, Any]:
    concurrency = max(1, min(max_concurrency or settings.batch_query_max_concurrency, max(1, len(requests))))
    semaphore = asyncio.Semaphore(concurrency)

    async def _run_one(index: int, payload: dict[str, Any]) -> dict[str, Any]:
        queued_started = time.perf_counter()
        try:
            async with semaphore:
                started = time.perf_counter()
                response = await query_knowledge_async(settings=settings, **payload)
            execution_ms = round((time.perf_counter() - started) * 1000, 2)
            return {
                "index": index,
                "ok": True,
                "elapsed_ms": execution_ms,
                "queue_wait_ms": round((started - queued_started) * 1000, 2),
                "request": payload,
                "response": response,
            }
        except Exception as exc:
            finished = time.perf_counter()
            return {
                "index": index,
                "ok": False,
                "elapsed_ms": round((finished - queued_started) * 1000, 2),
                "queue_wait_ms": 0.0,
                "request": payload,
                "error": str(exc),
            }

    items = await asyncio.gather(*[_run_one(index, payload) for index, payload in enumerate(requests)])
    return {
        "count": len(items),
        "completed": sum(1 for item in items if item.get("ok")),
        "error_count": sum(1 for item in items if not item.get("ok")),
        "max_concurrency": concurrency,
        "results": items,
    }


def batch_query_knowledge(
    *,
    settings: Settings,
    requests: list[dict[str, Any]],
    max_concurrency: int | None = None,
) -> dict[str, Any]:
    return asyncio.run(
        batch_query_knowledge_async(
            settings=settings,
            requests=requests,
            max_concurrency=max_concurrency,
        )
    )


def ingest_sources(
    settings: Settings,
    input_path: str,
    limit: int | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    batch_size: int = 64,
) -> dict[str, Any]:
    inserted = run_ingest(
        input_path=input_path,
        settings=settings,
        limit=limit,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        batch_size=batch_size,
    )
    clear_all_runtime_caches()
    return {
        "ok": True,
        "input_path": input_path,
        "inserted": inserted,
        "pg_table": settings.pg_table,
    }
