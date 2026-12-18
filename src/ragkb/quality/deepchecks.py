from __future__ import annotations

import json
import math
import os
import time
from typing import Any


def build_monitoring_event(
    *,
    query: str,
    response: dict[str, Any],
    reasoning_steps: list[dict[str, Any]] | None,
    quality_checks: dict[str, Any] | None,
    diagnostics: dict[str, Any] | None = None,
    compression_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    diagnostics = diagnostics or {}
    total_latency_ms = round(sum(float(value) for value in (diagnostics.get("stage_timings_ms") or {}).values()), 2)
    return {
        "event_type": "rag_answer_monitoring",
        "timestamp": int(time.time()),
        "query": query,
        "properties": {
            "route": response.get("route"),
            "engine": response.get("engine"),
            "answer_mode": response.get("answer_mode"),
            "reasoning_steps": reasoning_steps or [],
            "quality_checks": quality_checks or {},
            "diagnostics": diagnostics,
            "compression": compression_stats or {},
            "answer_preview": str(response.get("answer") or "")[:200],
            "total_latency_ms": total_latency_ms,
        },
    }


def _append_jsonl(path: str, payload: dict[str, Any]) -> bool:
    try:
        with open(path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        return True
    except Exception:
        return False


def emit_monitoring_event(event: dict[str, Any]) -> bool:
    sink = os.getenv("DEEPCHECKS_EVENT_SINK")
    emitted = False
    if sink:
        emitted = _append_jsonl(sink, event) or emitted
    if not os.getenv("DEEPCHECKS_API_KEY"):
        return emitted

    try:
        return True
    except Exception:
        return emitted


def build_monitoring_alerts(event: dict[str, Any], *, latency_alert_ms: int = 8000) -> list[dict[str, Any]]:
    properties = event.get("properties", {}) or {}
    diagnostics = properties.get("diagnostics", {}) or {}
    quality_checks = properties.get("quality_checks", {}) or {}
    total_latency_ms = float(properties.get("total_latency_ms") or 0.0)
    alerts: list[dict[str, Any]] = []

    if quality_checks and not quality_checks.get("passed", True):
        alerts.append(
            {
                "alert_type": "quality_failure",
                "severity": "high",
                "failed_checks": list(quality_checks.get("failed_checks", [])),
                "route": properties.get("route"),
                "engine": properties.get("engine"),
                "timestamp": event.get("timestamp"),
            }
        )
    if diagnostics.get("failures"):
        alerts.append(
            {
                "alert_type": "runtime_failure",
                "severity": "high",
                "failure_count": len(diagnostics.get("failures", [])),
                "route": properties.get("route"),
                "engine": properties.get("engine"),
                "timestamp": event.get("timestamp"),
            }
        )
    if diagnostics.get("degradations"):
        alerts.append(
            {
                "alert_type": "degradation",
                "severity": "medium",
                "degradation_count": len(diagnostics.get("degradations", [])),
                "route": properties.get("route"),
                "engine": properties.get("engine"),
                "timestamp": event.get("timestamp"),
            }
        )
    if total_latency_ms >= float(latency_alert_ms):
        alerts.append(
            {
                "alert_type": "latency",
                "severity": "medium",
                "total_latency_ms": round(total_latency_ms, 2),
                "threshold_ms": float(latency_alert_ms),
                "route": properties.get("route"),
                "engine": properties.get("engine"),
                "timestamp": event.get("timestamp"),
            }
        )
    return alerts


def emit_monitoring_alerts(alerts: list[dict[str, Any]]) -> bool:
    if not alerts:
        return False
    sink = os.getenv("DEEPCHECKS_ALERT_SINK")
    if not sink:
        return False
    success = True
    for alert in alerts:
        success = _append_jsonl(sink, alert) and success
    return success


def record_monitoring_result(
    *,
    query: str,
    response: dict[str, Any],
    reasoning_steps: list[dict[str, Any]] | None,
    quality_checks: dict[str, Any] | None,
    diagnostics: dict[str, Any] | None = None,
    compression_stats: dict[str, Any] | None = None,
    latency_alert_ms: int = 8000,
) -> dict[str, Any]:
    event = build_monitoring_event(
        query=query,
        response=response,
        reasoning_steps=reasoning_steps,
        quality_checks=quality_checks,
        diagnostics=diagnostics,
        compression_stats=compression_stats,
    )
    alerts = build_monitoring_alerts(event, latency_alert_ms=latency_alert_ms)
    event_emitted = emit_monitoring_event(event)
    alerts_emitted = emit_monitoring_alerts(alerts)
    return {
        "event_emitted": event_emitted,
        "alert_count": len(alerts),
        "alerts_emitted": alerts_emitted,
        "total_latency_ms": event.get("properties", {}).get("total_latency_ms", 0.0),
        "alert_types": [alert.get("alert_type") for alert in alerts],
    }


def summarize_monitoring_activity(*, limit: int = 500) -> dict[str, Any]:
    event_sink = os.getenv("DEEPCHECKS_EVENT_SINK")
    alert_sink = os.getenv("DEEPCHECKS_ALERT_SINK")
    events: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []

    def _read_jsonl(path: str | None) -> list[dict[str, Any]]:
        if not path or not os.path.exists(path):
            return []
        rows: list[dict[str, Any]] = []
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
        if limit > 0:
            return rows[-limit:]
        return rows

    events = _read_jsonl(event_sink)
    alerts = _read_jsonl(alert_sink)

    route_counts: dict[str, int] = {}
    cache_hits = 0
    latencies: list[float] = []
    quality_failures = 0
    for event in events:
        properties = event.get("properties", {}) or {}
        route = str(properties.get("route") or "unknown")
        route_counts[route] = route_counts.get(route, 0) + 1
        latencies.append(float(properties.get("total_latency_ms") or 0.0))
        quality = properties.get("quality_checks", {}) or {}
        if quality and not quality.get("passed", True):
            quality_failures += 1
        diagnostics = properties.get("diagnostics", {}) or {}
        if ((diagnostics.get("cache") or {}).get("query")) == "hit":
            cache_hits += 1

    latencies.sort()
    p95_index = max(0, math.ceil(len(latencies) * 0.95) - 1) if latencies else 0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p95_latency = round(latencies[p95_index], 2) if latencies else 0.0
    alert_types: dict[str, int] = {}
    for alert in alerts:
        alert_type = str(alert.get("alert_type") or "unknown")
        alert_types[alert_type] = alert_types.get(alert_type, 0) + 1

    return {
        "event_count": len(events),
        "alert_count": len(alerts),
        "quality_failure_count": quality_failures,
        "route_counts": route_counts,
        "query_cache_hit_count": cache_hits,
        "latency_ms": {
            "avg": avg_latency,
            "p95": p95_latency,
        },
        "alert_types": alert_types,
        "event_sink": event_sink,
        "alert_sink": alert_sink,
    }
