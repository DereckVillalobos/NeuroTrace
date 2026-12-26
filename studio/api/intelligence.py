"""Serve the release's authorized, aggregate synthetic report and runtime status."""

from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
import json
import platform

from fastapi import APIRouter, HTTPException, Response

from .phase_b import FIXTURES, verified_autoencoder

router = APIRouter(prefix="/api/v1/research")
REPORT_ID = "synthetic-grouped-v08"
MAX_REPORT_SIZE = 1024 * 1024


def authorized_report() -> tuple[bytes, dict, str]:
    try:
        with (FIXTURES / "research-v08.json").open("rb") as source:
            payload = source.read(MAX_REPORT_SIZE + 1)
        with (FIXTURES / "research-v08.sha256").open("rb") as source:
            expected = source.read(66).strip()
        digest = sha256(payload).hexdigest()
        if len(payload) > MAX_REPORT_SIZE or digest.encode() != expected:
            raise ValueError("Invalid report size or digest")
        report = json.loads(payload)
        if not isinstance(report, dict) or any(
            report.get(key) != value
            for key, value in {
                "mode": "synthetic",
                "schema": 1,
                "experiment": REPORT_ID,
                "source": "precomputed",
            }.items()
        ):
            raise ValueError("Report is not the authorized synthetic release")
        return payload, report, digest
    except (OSError, ValueError) as error:
        raise HTTPException(
            503, "Verified synthetic research report unavailable"
        ) from error


def installed(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


@router.get("/report")
def get_report() -> dict:
    _, report, digest = authorized_report()
    return {"report": report, "sha256": digest}


@router.get("/export")
def export_report() -> Response:
    payload, _, digest = authorized_report()
    return Response(
        payload,
        media_type="application/json",
        headers={
            "Content-Disposition": 'attachment; filename="neurotrace-synthetic-v0.8.json"',
            "X-Content-SHA256": digest,
        },
    )


@router.get("/status")
def runtime_status() -> dict:
    try:
        authorized_report()
        report_available = True
    except HTTPException:
        report_available = False
    model = verified_autoencoder()
    return {
        "python": platform.python_version(),
        "dependencies": {
            package: installed(package)
            for package in (
                "numpy",
                "scipy",
                "scikit-learn",
                "fastapi",
                "uvicorn",
                "mne",
                "torch",
            )
        },
        "autoencoder_available": model is not None,
        "autoencoder_sha256": model[1] if model else None,
        "verified_report_available": report_available,
        "mode": "synthetic",
        "api_binding": "loopback",
        "telemetry": False,
        "private_mode": False,
        "reserved_evaluation": True,
    }
