from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ragkb import wsl_pg


class WslPgWarmupTests(unittest.TestCase):
    def test_should_warm_for_loopback_and_private_hosts_on_windows(self) -> None:
        with mock.patch.object(wsl_pg.os, "name", "nt"):
            self.assertTrue(wsl_pg._should_warm_wsl_route("localhost"))
            self.assertTrue(wsl_pg._should_warm_wsl_route("127.0.0.1"))
            self.assertTrue(wsl_pg._should_warm_wsl_route("172.25.32.199"))
            self.assertFalse(wsl_pg._should_warm_wsl_route("8.8.8.8"))

    def test_warm_route_calls_wsl_once_for_supported_host(self) -> None:
        wsl_pg._warm_wsl_route_once.cache_clear()
        with (
            mock.patch.object(wsl_pg.os, "name", "nt"),
            mock.patch.object(wsl_pg, "_warm_wsl_route_once") as mocked_warm,
        ):
            wsl_pg.warm_wsl_postgres_route("172.25.32.199")

        mocked_warm.assert_called_once_with("172.25.32.199")

    def test_warm_route_skips_non_windows_public_hosts(self) -> None:
        with (
            mock.patch.object(wsl_pg.os, "name", "nt"),
            mock.patch.object(wsl_pg, "_warm_wsl_route_once") as mocked_warm,
        ):
            wsl_pg.warm_wsl_postgres_route("8.8.8.8")

        mocked_warm.assert_not_called()

    def test_resolve_loopback_pg_host_prefers_ipv4_on_windows(self) -> None:
        with mock.patch.object(wsl_pg.os, "name", "nt"):
            self.assertEqual(wsl_pg.resolve_loopback_pg_host("localhost"), "127.0.0.1")
            self.assertEqual(wsl_pg.resolve_loopback_pg_host("::1"), "127.0.0.1")
            self.assertEqual(wsl_pg.resolve_loopback_pg_host("127.0.0.1"), "127.0.0.1")

    def test_resolve_loopback_pg_host_preserves_non_loopback_values(self) -> None:
        with mock.patch.object(wsl_pg.os, "name", "nt"):
            self.assertEqual(wsl_pg.resolve_loopback_pg_host("172.25.32.199"), "172.25.32.199")


if __name__ == "__main__":
    unittest.main()
