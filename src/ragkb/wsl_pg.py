from __future__ import annotations

from functools import lru_cache
import ipaddress
import os
import subprocess


def _should_warm_wsl_route(host: str | None) -> bool:
    if os.name != "nt":
        return False

    normalized = str(host or "").strip().lower()
    if not normalized:
        return False

    if normalized in {"localhost", "127.0.0.1", "::1"}:
        return True

    try:
        return ipaddress.ip_address(normalized).is_private
    except ValueError:
        return False


@lru_cache(maxsize=16)
def _warm_wsl_route_once(host: str) -> None:
    subprocess.check_output(
        ["wsl", "hostname", "-I"],
        text=True,
        timeout=10,
    )


def warm_wsl_postgres_route(host: str | None) -> None:
    if not _should_warm_wsl_route(host):
        return

    try:
        _warm_wsl_route_once(str(host))
    except Exception:
        # Warm-up is best-effort. Real connection errors should still surface
        # from the PostgreSQL client with the original details.
        return


def resolve_loopback_pg_host(host: str | None) -> str | None:
    normalized = str(host or "").strip().lower()
    if os.name == "nt" and normalized in {"localhost", "::1"}:
        return "127.0.0.1"
    return str(host or "").strip() or None
