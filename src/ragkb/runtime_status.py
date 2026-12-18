from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path
from typing import Any

from ragkb.config import Settings
from ragkb.embeddings import embed_texts
from ragkb.storage.pgvector_store import explain_search_plan, get_index_status


def _module_ready(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def bootstrap_status(settings: Settings) -> dict[str, Any]:
    required_env = {
        "embedding_api_key": settings.embedding_provider != "bge_m3",
        "openai_api_key": settings.answer_mode == "openai",
    }
    env_status = {
        "embedding_api_key": bool(
            os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        ),
        "openai_api_key": bool(os.getenv("OPENAI_API_KEY")),
    }
    modules = {
        "FlagEmbedding": _module_ready("FlagEmbedding"),
        "langgraph": _module_ready("langgraph"),
        "fastapi": _module_ready("fastapi"),
        "psycopg": _module_ready("psycopg"),
        "pgvector": _module_ready("pgvector"),
    }
    embedding_ready = settings.embedding_provider != "bge_m3" or modules["FlagEmbedding"]
    reranker_ready = (not settings.reranker_enabled) or settings.reranker_provider != "flagembedding" or modules["FlagEmbedding"]
    llm_ready = settings.answer_mode != "openai" or env_status["openai_api_key"]

    missing_requirements: list[str] = []
    if not embedding_ready:
        missing_requirements.append("FlagEmbedding for embedding provider bge_m3")
    if not reranker_ready:
        missing_requirements.append("FlagEmbedding for reranker provider flagembedding")
    for key, required in required_env.items():
        if required and not env_status[key]:
            missing_requirements.append(key)

    return {
        "ok": not missing_requirements,
        "python": {
            "executable": sys.executable,
            "version": sys.version.split()[0],
        },
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "workspace": str(Path(__file__).resolve().parents[2]),
        "providers": {
            "embedding_provider": settings.embedding_provider,
            "reranker_provider": settings.reranker_provider,
            "llm_provider": settings.llm_provider,
            "answer_mode": settings.answer_mode,
        },
        "modules": modules,
        "environment": env_status,
        "missing_requirements": missing_requirements,
    }


def index_status(settings: Settings, tables: list[str] | None = None, *, include_plan: bool = False) -> dict[str, Any]:
    status = get_index_status(settings, tables=tables)
    if not include_plan:
        return status
    try:
        probe_vector = embed_texts(["ITI-D2 ANN readiness probe"], settings)[0]
        plan = explain_search_plan(settings, probe_vector, top_k=3)
    except Exception as exc:
        plan = {
            "ann_index_used": False,
            "error": str(exc),
        }
    status["plan"] = plan
    return status


def readiness_status(
    settings: Settings,
    *,
    db_probe: dict[str, Any],
    runtime_warmup: dict[str, Any] | None = None,
    tables: list[str] | None = None,
) -> dict[str, Any]:
    bootstrap = bootstrap_status(settings)
    indexes = index_status(settings, tables=tables, include_plan=False)
    warmup = runtime_warmup or {"ok": False, "steps": [], "errors": [{"name": "warmup", "error": "not_run"}]}
    ok = bool(db_probe.get("ok")) and bootstrap["ok"] and indexes["ok"] and bool(warmup.get("ok"))
    return {
        "ok": ok,
        "db_probe": db_probe,
        "bootstrap": bootstrap,
        "indexes": indexes,
        "runtime_warmup": warmup,
    }
