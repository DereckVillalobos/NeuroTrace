"""Bounded adapter for synthetic EEG inspection and codec comparisons."""

from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.signal import butter, sosfiltfilt, welch

from neurotrace import __version__ as engine_version
from neurotrace.eeg_codec import reference_parameter
from neurotrace.eeg_compression_metrics import Measurements, roundtrip

from .synthetic import SEED, WINDOW_SECONDS, recording

FIXTURES = Path(__file__).with_name("fixtures")
Codec = Literal["zlib", "uniform", "haar", "autoencoder"]
TARGETS = Literal[2, 4, 8, 16, 32]
LATENT_WIDTH = 8
LOW_HZ = 0.5
HIGH_HZ = 45
FILTER_ORDER = 4


class CompressionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    start_s: int = Field(ge=0)
    target: TARGETS = 8
    codecs: list[Codec] = Field(min_length=1, max_length=4)

    @model_validator(mode="after")
    def unique_codecs(self):
        if len(set(self.codecs)) != len(self.codecs):
            raise ValueError("Select distinct codecs")
        return self


class PreprocessedWindow(BaseModel):
    start_s: int
    end_s: int
    samples_uv: list[list[float]]
    low_hz: float = LOW_HZ
    high_hz: float = HIGH_HZ
    filter_order: int = FILTER_ORDER


class Metrics(BaseModel):
    encoded_bytes: int
    float32_reference_bytes: int
    effective_ratio: float
    storage_reduction: float
    bits_per_sample: float
    decoder_artifact_bytes: int
    full_autoencoder_artifact_bytes: int
    ratio_with_decoder: float
    rmse_uv: float
    prd_percent: float | None
    encode_ms_per_window_p50: float
    decode_ms_per_window_p50: float


class Trial(BaseModel):
    codec: Codec
    nominal_target: int | None
    parameter: int
    restored_uv: list[list[float]]
    residual_uv: list[list[float]]
    spectrum: list[list[float]]
    metrics: Metrics


class CompressionResult(BaseModel):
    source: Literal["precomputed", "interface_run"]
    recording_id: str
    engine_version: str
    seed: int
    start_s: int
    end_s: int
    target: TARGETS
    sample_rate_hz: int
    channel_names: list[str]
    original_uv: list[list[float]]
    frequency_hz: list[float]
    original_spectrum: list[list[float]]
    trials: list[Trial]
    autoencoder_sha256: str | None = None


class CompressionCapabilities(BaseModel):
    autoencoder_available: bool
    autoencoder_target: int = 8


def bounds(start_s: int) -> tuple[int, int]:
    fixture = recording()
    first = start_s * int(fixture.sfreq)
    end = first + WINDOW_SECONDS * int(fixture.sfreq)
    if start_s < 0 or end > fixture.eeg_uv.shape[1]:
        raise ValueError("Window exceeds fixture duration")
    return first, end


@lru_cache(maxsize=1)
def filtered_recording() -> np.ndarray:
    fixture = recording()
    sos = butter(
        FILTER_ORDER,
        [LOW_HZ, HIGH_HZ],
        btype="bandpass",
        fs=fixture.sfreq,
        output="sos",
    )
    filtered = sosfiltfilt(sos, fixture.eeg_uv, axis=-1).astype(np.float32)
    filtered.setflags(write=False)
    return filtered


def filtered_window(start_s: int) -> PreprocessedWindow:
    first, end = bounds(start_s)
    return PreprocessedWindow(
        start_s=start_s,
        end_s=start_s + WINDOW_SECONDS,
        samples_uv=filtered_recording()[:, first:end].tolist(),
    )


@lru_cache(maxsize=1)
def verified_autoencoder():
    """Only the bundled numeric fixture can be loaded, with a size and digest check."""
    try:
        manifest_path = FIXTURES / "autoencoder.json"
        artifact_path = FIXTURES / "autoencoder.nta"
        if (
            manifest_path.stat().st_size > 4096
            or artifact_path.stat().st_size > 1024**2
        ):
            return None
        manifest = json.loads(manifest_path.read_bytes())
        payload = artifact_path.read_bytes()
        digest = sha256(payload).hexdigest()
        if (
            len(payload) > 1024**2
            or manifest["sha256"] != digest
            or manifest["training_seed"] != 43
            or manifest["engine"] != engine_version
            or manifest["latent_width"] != LATENT_WIDTH
        ):
            return None
        from neurotrace.eeg_autoencoder import load_model

        model = load_model(payload)
        decoder_bytes = model.to_bytes(decoder_only=True)
        if (
            not model.has_encoder
            or model.channels != LATENT_WIDTH
            or sha256(decoder_bytes).hexdigest() != manifest["decoder_sha256"]
        ):
            return None
        return model, digest, len(decoder_bytes), len(payload)
    except (OSError, ValueError, KeyError, TypeError, ImportError):
        return None


@lru_cache(maxsize=1)
def example() -> CompressionResult:
    return CompressionResult.model_validate_json(
        (FIXTURES / "comparison.json").read_bytes()
    )


def compare(request: CompressionRequest) -> CompressionResult:
    first, end = bounds(request.start_s)
    fixture = recording()
    rate = int(fixture.sfreq)
    original = np.ascontiguousarray(fixture.eeg_uv[None, :2, first:end])
    frequencies, original_power = welch(
        original[0].astype(np.float64), fs=rate, nperseg=256
    )
    trials = []
    artifact_digest = None
    for codec in request.codecs:
        parameter = reference_parameter(codec, request.target)
        model = None
        measurements = Measurements()
        if codec == "autoencoder":
            artifact = verified_autoencoder()
            if artifact is None or parameter != LATENT_WIDTH:
                raise ValueError(
                    "Verified synthetic autoencoder requires the 8× target"
                )
            (
                model,
                artifact_digest,
                measurements.decoder_bytes,
                measurements.full_model_bytes,
            ) = artifact
        restored = roundtrip(
            original, codec, parameter, model, measurements, profile_allocation=False
        )[0]
        _, power = welch(restored.astype(np.float64), fs=rate, nperseg=256)
        trials.append(
            Trial(
                codec=codec,
                nominal_target=None if codec == "zlib" else request.target,
                parameter=parameter,
                restored_uv=restored.tolist(),
                residual_uv=(original[0].astype(np.float64) - restored).tolist(),
                spectrum=power.tolist(),
                metrics=Metrics.model_validate(measurements.summary()),
            )
        )
    return CompressionResult(
        source="interface_run",
        recording_id=fixture.record_id,
        engine_version=engine_version,
        seed=SEED,
        start_s=request.start_s,
        end_s=request.start_s + WINDOW_SECONDS,
        target=request.target,
        sample_rate_hz=rate,
        channel_names=list(fixture.channel_names[:2]),
        original_uv=original[0].tolist(),
        frequency_hz=frequencies.tolist(),
        original_spectrum=original_power.tolist(),
        trials=trials,
        autoencoder_sha256=artifact_digest,
    )
