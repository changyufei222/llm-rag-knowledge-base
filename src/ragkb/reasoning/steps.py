from __future__ import annotations

from typing import Any


def make_reasoning_step(
    step_type: str,
    summary: str,
    *,
    status: str = "ok",
    data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "step_type": step_type,
        "status": status,
        "summary": summary,
        "data": data or {},
    }
