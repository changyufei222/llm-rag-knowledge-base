from __future__ import annotations

import time
from typing import Any

from ragkb.config import Settings
from ragkb.embeddings import embed_texts
from ragkb.openai_client import get_client
from ragkb.openai_compat import adjusted_completion_max_tokens
from ragkb.retrieval.reranker import rerank_results
from ragkb.retrieval.retriever import classify_query_route


_WARMUP_CACHE: dict[tuple[Any, ...], dict[str, Any]] = {}


def clear_warmup_cache() -> None:
    _WARMUP_CACHE.clear()


def _warmup_cache_key(settings: Settings) -> tuple[Any, ...]:
    return (
        settings.embedding_provider,
        settings.resolved_embedding_model(),
        settings.embedding_dim,
        settings.reranker_enabled,
        settings.reranker_provider,
        settings.resolved_reranker_model(),
        settings.answer_mode,
        settings.llm_provider,
        settings.llm_model,
    )


def _probe_embedding(settings: Settings) -> dict[str, Any]:
    vectors = embed_texts(
        [
            "Warm up embedding retrieval for FBTP protein interaction reasoning.",
        ],
        settings,
    )
    first = vectors[0] if vectors else []
    return {
        "vector_count": len(vectors),
        "dimension": len(first),
        "provider": settings.embedding_provider,
    }


def _probe_routing(settings: Settings) -> dict[str, Any]:
    route = classify_query_route(
        "What interactions does protein ITI-D2 have?",
        settings=settings,
        return_query_vector=True,
    )
    return {
        "route": route.get("route"),
        "query_center": route.get("query_center"),
        "record_type": route.get("record_type"),
        "has_query_vector": bool(route.get("query_vector")),
    }


def _probe_reranker(settings: Settings) -> dict[str, Any]:
    reranked = rerank_results(
        "Which structure quality metrics include R-free and clashscore?",
        [
            {
                "source": "warmup.docx",
                "chunk_id": "warmup:1",
                "content": "Structure quality checks resolution, R-free, and clashscore.",
                "metadata": {"record_type": "docx"},
                "score": 0.51,
            },
            {
                "source": "warmup.docx",
                "chunk_id": "warmup:2",
                "content": "Backbone flexibility uses B-factor shifts.",
                "metadata": {"record_type": "docx"},
                "score": 0.47,
            },
        ],
        settings,
    )
    return {
        "provider": settings.reranker_provider,
        "result_count": len(reranked),
        "top_chunk_id": reranked[0].get("chunk_id") if reranked else None,
    }


def _probe_llm(settings: Settings) -> dict[str, Any]:
    client = get_client()
    requested_max_tokens = adjusted_completion_max_tokens(
        settings.llm_model,
        settings.runtime_warmup_chat_max_tokens,
    )
    base_kwargs = {
        "model": settings.llm_model,
        "messages": [
            {"role": "system", "content": "You are a runtime warm-up probe. Reply briefly."},
            {"role": "user", "content": "Reply with OK."},
        ],
    }

    last_exc: Exception | None = None
    for token_field in ("max_completion_tokens", "max_tokens"):
        try:
            response = client.chat.completions.create(
                **base_kwargs,
                **{token_field: requested_max_tokens},
            )
            content = (response.choices[0].message.content or "").strip()
            return {
                "model": settings.llm_model,
                "token_field": token_field,
                "reply_preview": content[:64],
            }
        except Exception as exc:  # pragma: no cover - exercised via live warm-up
            last_exc = exc
            message = str(exc).lower()
            unsupported = token_field in message or "unexpected keyword" in message
            if token_field == "max_completion_tokens" and unsupported:
                continue
            raise
    if last_exc is not None:
        raise last_exc
    raise RuntimeError("LLM warm-up did not execute.")


def warm_runtime(
    settings: Settings,
    *,
    force: bool = False,
    include_reranker: bool | None = None,
    include_llm: bool | None = None,
) -> dict[str, Any]:
    cache_key = _warmup_cache_key(settings)
    cached = _WARMUP_CACHE.get(cache_key)
    if cached is not None and not force:
        return {
            **cached,
            "cached": True,
        }

    started = time.perf_counter()
    steps: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    should_warm_reranker = settings.reranker_enabled if include_reranker is None else bool(include_reranker)
    should_warm_llm = settings.answer_mode == "openai" if include_llm is None else bool(include_llm)

    probes: list[tuple[str, Any]] = [
        ("embeddings", _probe_embedding),
        ("routing", _probe_routing),
    ]
    if should_warm_reranker:
        probes.append(("reranker", _probe_reranker))
    if should_warm_llm:
        probes.append(("llm", _probe_llm))

    timings_ms: dict[str, float] = {}
    for name, probe in probes:
        step_started = time.perf_counter()
        try:
            details = probe(settings)
            status = "ok"
        except Exception as exc:
            details = {"error": str(exc)}
            status = "error"
            errors.append({"name": name, "error": str(exc)})
        elapsed_ms = round((time.perf_counter() - step_started) * 1000, 2)
        timings_ms[name] = elapsed_ms
        steps.append(
            {
                "name": name,
                "status": status,
                "elapsed_ms": elapsed_ms,
                "details": details,
            }
        )

    summary = {
        "ok": not errors,
        "cached": False,
        "steps": steps,
        "errors": errors,
        "timings_ms": timings_ms,
        "total_ms": round((time.perf_counter() - started) * 1000, 2),
    }
    if summary["ok"]:
        _WARMUP_CACHE[cache_key] = summary
    return summary
