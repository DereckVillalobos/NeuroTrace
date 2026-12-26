"""Loopback API for the fixed synthetic recording and bounded processing."""

from threading import BoundedSemaphore
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .intelligence import router as research_router
from .phase_b import (
    CompressionCapabilities,
    CompressionRequest,
    CompressionResult,
    PreprocessedWindow,
    compare,
    example,
    filtered_window,
    verified_autoencoder,
)
from .readiness import CONTRACT, REQUIRED_ROUTES, has_route, router as readiness_router
from .synthetic import (
    WINDOW_SECONDS,
    Overview,
    SignalWindow,
    overview,
    recording,
    signal_window,
)

app = FastAPI(
    title="NeuroTrace Research Studio",
    version=CONTRACT["studio_version"],
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)

app.include_router(research_router)
app.include_router(readiness_router)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])


@app.middleware("http")
async def response_headers(request: Request, call_next) -> Response:
    path = request.url.path
    if request.method == "HEAD" and path in REQUIRED_ROUTES:
        method = REQUIRED_ROUTES[path]
        available = has_route(request, path, method)
        response = Response(
            status_code=204 if available else 404,
            headers={"X-NeuroTrace-Method": method} if available else {},
        )
    elif request.method == "POST" and request.url.path == "/api/v1/compression/compare":
        length = request.headers.get("content-length", "")
        if (
            not length.isascii()
            or not length.isdecimal()
            or len(length) > 4
            or int(length) > 1024
        ):
            response = JSONResponse(
                {"detail": "A bounded JSON request body is required"}, status_code=413
            )
        else:
            response = await call_next(request)
    else:
        response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/api/v1/overview")
def get_overview() -> Overview:
    return overview()


class WindowQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_s: int = Field(default=0, ge=0)


@app.get("/api/v1/synthetic/window")
def get_window(query: Annotated[WindowQuery, Query()]) -> SignalWindow:
    fixture = recording()
    if (query.start_s + WINDOW_SECONDS) * fixture.sfreq > fixture.eeg_uv.shape[1]:
        raise HTTPException(status_code=422, detail="Window exceeds fixture duration")
    return signal_window(query.start_s)


@app.get("/api/v1/synthetic/preprocessed")
def get_preprocessed(query: Annotated[WindowQuery, Query()]) -> PreprocessedWindow:
    try:
        return filtered_window(query.start_s)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@app.get("/api/v1/compression/capabilities")
def get_compression_capabilities() -> CompressionCapabilities:
    return CompressionCapabilities(
        autoencoder_available=verified_autoencoder() is not None
    )


@app.get("/api/v1/compression/example")
def get_compression_example() -> CompressionResult:
    return example()


compression_slot = BoundedSemaphore(1)


@app.post("/api/v1/compression/compare")
def run_comparison(config: CompressionRequest, request: Request) -> CompressionResult:
    if request.headers.get("content-type", "").split(";", 1)[0] != "application/json":
        raise HTTPException(status_code=415, detail="Use application/json")
    if not compression_slot.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="A comparison is already running")
    try:
        return compare(config)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        compression_slot.release()
