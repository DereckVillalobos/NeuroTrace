"""Fedora launcher for a single local Studio session."""

import argparse
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
from threading import Event
from time import monotonic
from urllib.error import URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "studio" / "web"
CONTRACT = json.loads((WEB / "src" / "studio-contract.json").read_text())
HOST = "127.0.0.1"
MAX_RESPONSE = 2 * 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


OPENER = build_opener(ProxyHandler({}), NoRedirect())


class LaunchError(RuntimeError):
    pass


def port_number(value: str) -> int:
    try:
        port = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected an integer port") from error
    if not 1024 <= port <= 65535:
        raise argparse.ArgumentTypeError("expected a port from 1024 to 65535")
    return port


def check_dependencies() -> str:
    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise LaunchError("Use a Python 3.12 virtual environment. See README.md.")
    dependencies = (
        "neurotrace-research",
        "numpy",
        "scipy",
        "scikit-learn",
        "matplotlib",
        "fastapi",
        "pydantic",
        "uvicorn",
    )
    pins = dict(
        line.split("==", 1)
        for line in (ROOT / "studio" / "requirements-runtime.lock")
        .read_text()
        .splitlines()
        if line and not line.startswith("#")
    )
    violations = []
    for name in dependencies:
        try:
            current = version(name)
            expected = pins.get(name, CONTRACT["engine_version"])
            if current != expected:
                violations.append(f"{name} {current} (expected {expected})")
        except PackageNotFoundError:
            violations.append(f"{name} missing")
    if violations:
        raise LaunchError("Python dependency check failed: " + ", ".join(violations))
    node = shutil.which("node")
    if not node:
        raise LaunchError("Node 22.12+ is required. See studio/web/.node-version.")
    result = subprocess.run(
        [node, "--version"], capture_output=True, text=True, check=True
    )
    major, minor, _ = result.stdout.strip().lstrip("v").split(".")
    if major != "22" or int(minor) < 12:
        raise LaunchError("Use Node 22.12 or newer within major version 22 for the RC.")
    for entry in ("vite/bin/vite.js", "typescript/bin/tsc"):
        if not (WEB / "node_modules" / entry).is_file():
            raise LaunchError(
                "Install frontend dependencies with npm --prefix studio/web ci."
            )
    return node


def check_ports(api: int, web: int) -> None:
    if api == web:
        raise LaunchError("The API and frontend need different ports.")
    with ExitStack() as stack:
        for port in (api, web):
            probe = stack.enter_context(socket.socket())
            try:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind((HOST, port))
                probe.listen()
            except OSError as error:
                raise LaunchError(
                    f"Port {HOST}:{port} is unavailable. Choose another port."
                ) from error


@dataclass
class Session:
    env: dict[str, str]
    stop: Event = field(default_factory=Event)
    children: list[subprocess.Popen] = field(default_factory=list)

    def start(self, command: list[str], cwd: Path) -> subprocess.Popen:
        child = subprocess.Popen(command, cwd=cwd, env=self.env, start_new_session=True)
        self.children.append(child)
        return child

    def finite(self, command: list[str], cwd: Path, name: str) -> None:
        child = self.start(command, cwd)
        while child.poll() is None:
            if self.stop.wait(0.1):
                return
        if child.returncode:
            raise LaunchError(f"{name} failed (exit {child.returncode}).")

    def close(self) -> None:
        for child in reversed(self.children):
            if child.poll() is None:
                self.send(child, signal.SIGTERM)
        for child in reversed(self.children):
            try:
                child.wait(timeout=6)
            except subprocess.TimeoutExpired:
                self.send(child, signal.SIGKILL)
                child.wait(timeout=3)

    @staticmethod
    def send(child: subprocess.Popen, sig: signal.Signals) -> None:
        # start_new_session created this process group. Never signal processes by name or port.
        if child.poll() is None:
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                pass


def request(base: str, path: str, method: str = "GET", payload: dict | None = None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    with OPENER.open(
        Request(base + path, method=method, data=data, headers=headers), timeout=4
    ) as response:
        body = response.read(MAX_RESPONSE + 1)
        if len(body) > MAX_RESPONSE:
            raise LaunchError("A readiness response exceeded its size limit.")
        return response.status, response.headers, body


def verify_ready(base: str, instance: str) -> None:
    _, _, body = request(base, "/api/v1/readiness")
    state = json.loads(body)
    expected = ("studio_version", "api_schema", "report_schema", "engine_version")
    if state.get("ready") is not True or any(
        state.get(key) != CONTRACT[key] for key in expected
    ):
        raise LaunchError("The running API is not compatible with this release.")
    if state.get("instance") != instance:
        raise LaunchError("The API on this port does not belong to this launcher.")
    for path, method in CONTRACT["required_routes"].items():
        status, headers, _ = request(base, path, "HEAD")
        if status != 204 or headers.get("X-NeuroTrace-Method") != method:
            raise LaunchError(f"Required endpoint unavailable: {method} {path}")


def wait_for(
    session: Session, label: str, processes: list[subprocess.Popen], probe
) -> None:
    deadline = monotonic() + 25
    last_error: Exception | None = None
    while not session.stop.is_set() and monotonic() < deadline:
        if any(child.poll() is not None for child in processes):
            raise LaunchError(f"A service exited while starting {label}.")
        try:
            probe()
            return
        except (URLError, OSError, ValueError) as error:
            last_error = error
            session.stop.wait(0.2)
    if not session.stop.is_set():
        raise LaunchError(f"{label} readiness timed out: {last_error}")


def run(api_port: int, web_port: int, check_only: bool, require_torch: bool) -> None:
    node = check_dependencies()
    check_ports(api_port, web_port)
    if require_torch:
        from studio.api.phase_b import verified_autoencoder

        if verified_autoencoder() is None:
            raise LaunchError(
                "The verified synthetic autoencoder is unavailable. Install PyTorch CPU in this environment."
            )
    if check_only:
        print("Studio prerequisites and both loopback ports are available.")
        return

    instance = uuid4().hex
    session = Session(
        os.environ
        | {
            "NEUROTRACE_STUDIO_INSTANCE": instance,
            "NEUROTRACE_API_PORT": str(api_port),
            "NEUROTRACE_WEB_PORT": str(web_port),
        }
    )
    previous = {
        sig: signal.signal(sig, lambda *_: session.stop.set())
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    api_base, web_base = (f"http://{HOST}:{port}" for port in (api_port, web_port))
    vite = str(WEB / "node_modules/vite/bin/vite.js")
    try:
        session.finite(
            [node, str(WEB / "node_modules/typescript/bin/tsc"), "--noEmit"],
            WEB,
            "TypeScript",
        )
        if session.stop.is_set():
            return
        session.finite([node, vite, "build"], WEB, "Vite build")
        if session.stop.is_set():
            return
        api = session.start(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "studio.api.main:app",
                "--host",
                HOST,
                "--port",
                str(api_port),
                "--no-access-log",
                "--timeout-graceful-shutdown",
                "4",
            ],
            ROOT,
        )
        wait_for(session, "API", [api], lambda: verify_ready(api_base, instance))
        if session.stop.is_set():
            return
        web = session.start([node, vite, "preview", "--mode", "release"], WEB)

        def frontend_ready():
            _, headers, page = request(web_base, "/")
            if (
                headers.get("X-NeuroTrace-Instance") != instance
                or b'id="root"' not in page
            ):
                raise LaunchError(
                    "The frontend on this port does not belong to this launcher."
                )
            verify_ready(web_base, instance)
            _, _, body = request(
                web_base,
                "/api/v1/compression/compare",
                "POST",
                {"codecs": ["zlib"], "start_s": 0, "target": 8},
            )
            result = json.loads(body)
            if (
                result["source"] != "interface_run"
                or result["trials"][0]["metrics"]["rmse_uv"] != 0
            ):
                raise LaunchError("The synthetic lossless smoke test failed.")

        wait_for(session, "frontend and API proxy", [api, web], frontend_ready)
        if session.stop.is_set():
            return
        print(f"Studio ready: {web_base}   (Ctrl+C to stop this session)", flush=True)
        while not session.stop.wait(0.2):
            if api.poll() is not None or web.poll() is not None:
                raise LaunchError(
                    "A Studio service exited. The launcher is stopping its remaining service."
                )
    finally:
        try:
            session.close()
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-port", type=port_number, default=8765)
    parser.add_argument("--web-port", type=port_number, default=5173)
    parser.add_argument(
        "--check", action="store_true", help="Check prerequisites and port availability"
    )
    parser.add_argument(
        "--require-torch",
        action="store_true",
        help="Require a verified synthetic autoencoder",
    )
    args = parser.parse_args()
    try:
        run(args.api_port, args.web_port, args.check, args.require_torch)
    except (LaunchError, OSError, subprocess.SubprocessError) as error:
        print(f"Studio launcher: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
