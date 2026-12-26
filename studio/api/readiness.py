"""Release compatibility shared by the browser and local launcher."""

import json
import os
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse

from neurotrace import __version__ as engine_version

from .intelligence import authorized_report
from .phase_b import example

CONTRACT_PATH = (
    Path(__file__).resolve().parents[1] / "web" / "src" / "studio-contract.json"
)
CONTRACT: dict[str, Any] = json.loads(CONTRACT_PATH.read_text())
REQUIRED_ROUTES: dict[str, str] = CONTRACT["required_routes"]
router = APIRouter()


def has_route(request: Request, path: str, method: str) -> bool:
    return any(
        getattr(route, "path", None) == path
        and method in (getattr(route, "methods", None) or ())
        for route in request.app.routes
    )


@router.get("/api/v1/readiness")
def readiness(request: Request) -> JSONResponse:
    missing = [
        f"{method} {path}"
        for path, method in REQUIRED_ROUTES.items()
        if not has_route(request, path, method)
    ]
    problems = missing[:]
    report_schema = None
    try:
        _, report, _ = authorized_report()
        report_schema = report.get("schema")
        if report_schema != CONTRACT["report_schema"]:
            problems.append("Research report schema mismatch")
    except HTTPException:
        problems.append("Verified synthetic research report unavailable")
    try:
        if example().source != "precomputed":
            problems.append("Invalid precomputed comparison")
    except (OSError, ValueError):
        problems.append("Precomputed comparison unavailable")
    if CONTRACT["engine_version"] != engine_version:
        problems.append("Engine version mismatch")
    return JSONResponse(
        {
            "ready": not problems,
            "studio_version": CONTRACT["studio_version"],
            "api_schema": CONTRACT["api_schema"],
            "report_schema": report_schema,
            "engine_version": engine_version,
            "instance": os.environ.get("NEUROTRACE_STUDIO_INSTANCE"),
            "problems": problems,
        },
        status_code=503 if problems else 200,
    )
