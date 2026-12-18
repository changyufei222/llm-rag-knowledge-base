from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List


_FILTER_RE = re.compile(r"^([A-Za-z0-9_]+)\s*(>=|<=|!=|=|>|<|~|:)\s*(.+)$")


@dataclass
class Filter:
    field: str
    op: str
    value: str


def parse_filters(raw_filters: List[str]) -> List[Filter]:
    filters: List[Filter] = []
    for raw in raw_filters:
        raw = raw.strip()
        if not raw:
            continue
        m = _FILTER_RE.match(raw)
        if not m:
            raise ValueError(f"Invalid filter: {raw}. Use field=val, field~substr, field>=1.0, etc.")
        field, op, value = m.group(1), m.group(2), m.group(3).strip()
        if op == ":":
            op = "="
        if (value.startswith('"') and value.endswith('"')) or (value.startswith("'") and value.endswith("'")):
            value = value[1:-1]
        filters.append(Filter(field=field, op=op, value=value))
    return filters
