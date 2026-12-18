from __future__ import annotations

import argparse
import re
import socket
import subprocess
import sys


_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


def _decode_output(output: bytes | str | None) -> str:
    if output is None:
        return ""
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="ignore")
    return output


def _extract_ipv4(output: str) -> str:
    match = _IPV4_RE.search(output)
    if not match:
        raise RuntimeError("Unable to determine WSL IPv4 address.")
    return match.group(0)


def _build_portproxy_commands(
    *,
    target_ip: str,
    listen_address: str,
    listen_port: int,
    connect_port: int,
) -> list[list[str]]:
    return [
        [
            "netsh",
            "interface",
            "portproxy",
            "delete",
            "v4tov4",
            f"listenaddress={listen_address}",
            f"listenport={listen_port}",
        ],
        [
            "netsh",
            "interface",
            "portproxy",
            "add",
            "v4tov4",
            f"listenaddress={listen_address}",
            f"listenport={listen_port}",
            f"connectaddress={target_ip}",
            f"connectport={connect_port}",
        ],
    ]


def _get_wsl_ip(distro: str) -> str:
    proc = subprocess.run(
        ["wsl.exe", "-d", distro, "--", "bash", "-lc", "hostname -I"],
        capture_output=True,
        check=True,
    )
    combined = f"{_decode_output(proc.stdout)}\n{_decode_output(proc.stderr)}"
    return _extract_ipv4(combined)


def _run_portproxy_sync(
    *,
    target_ip: str,
    listen_address: str,
    listen_port: int,
    connect_port: int,
) -> None:
    commands = _build_portproxy_commands(
        target_ip=target_ip,
        listen_address=listen_address,
        listen_port=listen_port,
        connect_port=connect_port,
    )
    for index, command in enumerate(commands, start=1):
        completed = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        # Deleting a missing rule returns non-zero; keep the sync idempotent.
        if index == 1:
            continue
        if completed.returncode != 0:
            raise RuntimeError(_decode_output(completed.stderr).strip() or "portproxy add failed")


def _probe_local_port(host: str, port: int, timeout: float = 3.0) -> None:
    sock = socket.socket()
    sock.settimeout(timeout)
    try:
        sock.connect((host, port))
    finally:
        sock.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="sync_wsl_postgres_portproxy")
    parser.add_argument("--distro", default="Ubuntu-24.04")
    parser.add_argument("--listen-address", default="127.0.0.1")
    parser.add_argument("--listen-port", type=int, default=5432)
    parser.add_argument("--connect-port", type=int, default=5432)
    args = parser.parse_args()

    target_ip = _get_wsl_ip(args.distro)
    _run_portproxy_sync(
        target_ip=target_ip,
        listen_address=args.listen_address,
        listen_port=args.listen_port,
        connect_port=args.connect_port,
    )
    _probe_local_port(args.listen_address, args.listen_port)
    print(
        f"Synchronized localhost:{args.listen_port} to WSL {args.distro} "
        f"({target_ip}:{args.connect_port})."
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1)
