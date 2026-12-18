from __future__ import annotations

import os
from typing import Optional

from openai import OpenAI

_client: Optional[OpenAI] = None
_embedding_client: Optional[OpenAI] = None


def _is_vllm_mode() -> bool:
    return os.getenv("LLM_PROVIDER", "").strip().lower() == "vllm" or bool(os.getenv("VLLM_BASE_URL"))


def _resolve_base_url(keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = os.getenv(key)
        if value:
            return value.rstrip("/")
    return None


def _resolve_api_key(keys: tuple[str, ...]) -> str | None:
    for key in keys:
        value = os.getenv(key)
        if value:
            return value
    return None


def _resolve_timeout(keys: tuple[str, ...], default: float) -> float:
    for key in keys:
        value = os.getenv(key)
        if value:
            return float(value)
    return float(default)


def _resolve_max_retries(keys: tuple[str, ...], default: int) -> int:
    for key in keys:
        value = os.getenv(key)
        if value:
            return int(value)
    return int(default)


def get_chat_client() -> OpenAI:
    global _client
    if _client is None:
        api_key = _resolve_api_key(("VLLM_API_KEY", "OPENAI_API_KEY")) if _is_vllm_mode() else _resolve_api_key(("OPENAI_API_KEY",))
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY is not set. Add it to .env or environment.")
        kwargs = {
            "api_key": api_key,
            "timeout": _resolve_timeout(("VLLM_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS"), 60.0),
            "max_retries": _resolve_max_retries(("VLLM_MAX_RETRIES", "OPENAI_MAX_RETRIES"), 0),
        }
        base_url = _resolve_base_url(("VLLM_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE", "BASE_URL"))
        if base_url:
            kwargs["base_url"] = base_url
        _client = OpenAI(**kwargs)
    return _client


def chat_endpoint_metadata() -> dict[str, object]:
    base_url = _resolve_base_url(("VLLM_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE", "BASE_URL"))
    provider = "vllm" if _is_vllm_mode() else "openai-compatible"
    return {
        "provider": provider,
        "base_url_configured": bool(base_url),
        "base_url": base_url,
        "api_key_configured": bool(_resolve_api_key(("VLLM_API_KEY", "OPENAI_API_KEY"))),
        "timeout_seconds": _resolve_timeout(("VLLM_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS"), 60.0),
        "max_retries": _resolve_max_retries(("VLLM_MAX_RETRIES", "OPENAI_MAX_RETRIES"), 0),
    }


def get_embedding_client() -> OpenAI:
    global _embedding_client
    if _embedding_client is None:
        api_key = _resolve_api_key(("EMBEDDING_API_KEY", "OPENAI_EMBEDDING_API_KEY", "OPENAI_API_KEY"))
        if not api_key:
            raise RuntimeError(
                "Embedding API key is not set. Configure EMBEDDING_API_KEY or OPENAI_API_KEY in .env."
            )
        kwargs = {
            "api_key": api_key,
            "timeout": _resolve_timeout(
                ("OPENAI_EMBEDDING_TIMEOUT_SECONDS", "EMBEDDING_TIMEOUT_SECONDS", "OPENAI_TIMEOUT_SECONDS"),
                60.0,
            ),
            "max_retries": _resolve_max_retries(("OPENAI_EMBEDDING_MAX_RETRIES", "OPENAI_MAX_RETRIES"), 0),
        }
        base_url = _resolve_base_url(
            ("EMBEDDING_BASE_URL", "OPENAI_EMBEDDING_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE", "BASE_URL")
        )
        if base_url:
            kwargs["base_url"] = base_url
        _embedding_client = OpenAI(**kwargs)
    return _embedding_client


def get_client() -> OpenAI:
    return get_chat_client()
