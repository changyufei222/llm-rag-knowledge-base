from __future__ import annotations

import os
import re


_THINKING_DISABLED_PREFIXES: tuple[str, ...] = (
    "deepseekv3",
    "glm",
    "kimi",
    "qwen",
    "minimax",
    "ernie",
)
_THINKING_CONTROL_UNSUPPORTED_PREFIXES: tuple[str, ...] = ("baichuan",)
_DEFAULT_BAICHUAN_VISIBLE_ANSWER_MAX_TOKENS = 512


def normalized_model_name(model: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(model).lower())


def supports_explicit_thinking_control(model: str) -> bool:
    normalized = normalized_model_name(model)
    return not any(normalized.startswith(prefix) for prefix in _THINKING_CONTROL_UNSUPPORTED_PREFIXES)


def openai_thinking_mode(model: str, *, override: str | None = None) -> str | None:
    normalized = normalized_model_name(model)
    if normalized.startswith("deepseekr1"):
        return None
    if not supports_explicit_thinking_control(model):
        return None
    if override in {"enabled", "disabled"}:
        return override
    if any(normalized.startswith(prefix) for prefix in _THINKING_DISABLED_PREFIXES):
        return "disabled"
    return None


def adjusted_completion_max_tokens(model: str, requested_max_tokens: int) -> int:
    normalized = normalized_model_name(model)
    if normalized.startswith("baichuan"):
        floor = int(
            os.getenv(
                "BAICHUAN_VISIBLE_ANSWER_MAX_TOKENS",
                str(_DEFAULT_BAICHUAN_VISIBLE_ANSWER_MAX_TOKENS),
            )
        )
        return max(int(requested_max_tokens), floor)
    return int(requested_max_tokens)
