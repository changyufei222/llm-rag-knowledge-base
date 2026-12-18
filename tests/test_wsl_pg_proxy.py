from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "sync_wsl_postgres_portproxy.py"


def _load_script_module():
    spec = importlib.util.spec_from_file_location("sync_wsl_postgres_portproxy", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load sync_wsl_postgres_portproxy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WslPgProxyScriptTests(unittest.TestCase):
    def test_decode_output_ignores_invalid_bytes(self) -> None:
        module = _load_script_module()

        decoded = module._decode_output(b"\xc0noise 172.25.32.199\n")

        self.assertIn("172.25.32.199", decoded)

    def test_extract_ipv4_returns_first_ipv4_address(self) -> None:
        module = _load_script_module()

        output = "172.25.32.199 10.0.0.5\n"

        self.assertEqual(module._extract_ipv4(output), "172.25.32.199")

    def test_build_portproxy_commands_uses_target_ip_and_ports(self) -> None:
        module = _load_script_module()

        commands = module._build_portproxy_commands(
            target_ip="172.25.32.199",
            listen_address="127.0.0.1",
            listen_port=5432,
            connect_port=5432,
        )

        self.assertEqual(
            commands,
            [
                [
                    "netsh",
                    "interface",
                    "portproxy",
                    "delete",
                    "v4tov4",
                    "listenaddress=127.0.0.1",
                    "listenport=5432",
                ],
                [
                    "netsh",
                    "interface",
                    "portproxy",
                    "add",
                    "v4tov4",
                    "listenaddress=127.0.0.1",
                    "listenport=5432",
                    "connectaddress=172.25.32.199",
                    "connectport=5432",
                ],
            ],
        )


if __name__ == "__main__":
    unittest.main()
