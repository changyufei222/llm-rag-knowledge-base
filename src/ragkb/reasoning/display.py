from __future__ import annotations

from typing import Any, Mapping


def resolve_protein_display_name(anchor: Mapping[str, Any]) -> str:
    for key in ("protein_display_name", "canonical_name", "protein_name", "display_name"):
        value = anchor.get(key)
        if value not in (None, ""):
            return str(value)
    return str(anchor.get("protein_id") or "unknown protein")
