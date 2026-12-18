from __future__ import annotations

import copy
import json
import threading
import time
from typing import Any


class TTLCache:
    def __init__(self, name: str) -> None:
        self.name = name
        self._entries: dict[str, tuple[float, Any]] = {}
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._sets = 0

    def _purge_expired(self) -> None:
        now = time.time()
        expired = [key for key, (expires_at, _) in self._entries.items() if expires_at <= now]
        for key in expired:
            self._entries.pop(key, None)

    def get(self, key: str) -> Any | None:
        with self._lock:
            self._purge_expired()
            entry = self._entries.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value = entry
            if expires_at <= time.time():
                self._entries.pop(key, None)
                self._misses += 1
                return None
            self._hits += 1
            return copy.deepcopy(value)

    def set(self, key: str, value: Any, *, ttl_seconds: int, max_entries: int) -> None:
        if ttl_seconds <= 0 or max_entries <= 0:
            return
        with self._lock:
            self._purge_expired()
            if len(self._entries) >= max_entries:
                oldest_key = min(self._entries.items(), key=lambda item: item[1][0])[0]
                self._entries.pop(oldest_key, None)
            self._entries[key] = (time.time() + ttl_seconds, copy.deepcopy(value))
            self._sets += 1

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._hits = 0
            self._misses = 0
            self._sets = 0

    def summary(self) -> dict[str, Any]:
        with self._lock:
            self._purge_expired()
            return {
                "name": self.name,
                "entry_count": len(self._entries),
                "hits": self._hits,
                "misses": self._misses,
                "sets": self._sets,
            }


QUERY_CACHE = TTLCache("query")
RERANK_CACHE = TTLCache("rerank")
PROMPT_CACHE = TTLCache("prompt")


def make_cache_key(*parts: Any) -> str:
    payload = json.dumps(parts, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))
    return payload


def clear_all_runtime_caches() -> None:
    QUERY_CACHE.clear()
    RERANK_CACHE.clear()
    PROMPT_CACHE.clear()


def runtime_cache_summary() -> dict[str, Any]:
    return {
        "query": QUERY_CACHE.summary(),
        "rerank": RERANK_CACHE.summary(),
        "prompt": PROMPT_CACHE.summary(),
    }
