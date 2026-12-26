"""Real loopback lifecycle check. Run from the repository root, outside unit tests."""

from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tempfile
from time import monotonic, sleep
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

HOST = "127.0.0.1"
ROOT = Path(__file__).resolve().parents[2]
OPENER = build_opener(ProxyHandler({}))


def available_port() -> int:
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        return listener.getsockname()[1]


def fetch(port: int, path: str) -> tuple[bytes, str | None]:
    with OPENER.open(f"http://{HOST}:{port}{path}", timeout=1) as response:
        return response.read(), response.headers.get("X-Content-SHA256")


def main() -> None:
    env = os.environ | {"NEUROTRACE_PYTHON": sys.executable}
    web_port = available_port()
    with socket.socket() as unrelated:
        unrelated.bind((HOST, 0))
        unrelated.listen()
        foreign_port = unrelated.getsockname()[1]
        conflict = subprocess.run(
            [
                str(ROOT / "studio/launch-fedora"),
                "--check",
                "--api-port",
                str(foreign_port),
                "--web-port",
                str(web_port),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        assert conflict.returncode == 1 and "unavailable" in conflict.stderr
        with socket.create_connection((HOST, foreign_port), timeout=1):
            pass

    api_port = available_port()
    while api_port == web_port:
        api_port = available_port()
    with tempfile.TemporaryFile(mode="w+t") as log:
        proc = subprocess.Popen(
            [
                str(ROOT / "studio/launch-fedora"),
                "--api-port",
                str(api_port),
                "--web-port",
                str(web_port),
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = monotonic() + 45
            while monotonic() < deadline and proc.poll() is None:
                log.seek(0)
                if "Studio ready:" in log.read():
                    break
                sleep(0.2)
            else:
                log.seek(0)
                raise AssertionError(log.read())
            state, _ = fetch(web_port, "/api/v1/readiness")
            assert json.loads(state)["ready"] is True
            payload, checksum = fetch(web_port, "/api/v1/research/export")
            assert checksum == sha256(payload).hexdigest()
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
            result = proc.wait(timeout=14)
            if result:
                log.seek(0)
                raise AssertionError(log.read())
    for port in (api_port, web_port):
        try:
            fetch(port, "/")
        except URLError:
            continue
        raise AssertionError("A launcher-owned endpoint remained active after shutdown")
    print(
        "Clean launch, real API proxy, verified export, port refusal and owned shutdown passed."
    )


if __name__ == "__main__":
    main()
