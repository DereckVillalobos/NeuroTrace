"""Read-only access to a single deterministic engineering fixture."""

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel

from neurotrace import __version__ as engine_version
from neurotrace.data import Recording, synthetic_recordings

SEED = 42
WINDOW_SECONDS = 4


class Capability(BaseModel):
    name: str
    kind: Literal["Model", "Codec"]


class Overview(BaseModel):
    studio_version: Literal["0.9.0-rc.1"] = "0.9.0-rc.1"
    engine_version: str = engine_version
    mode: Literal["synthetic"] = "synthetic"
    recording_id: str
    seed: int = SEED
    sample_rate_hz: int
    duration_s: int
    channel_names: list[str]
    window_s: int = WINDOW_SECONDS
    inventory: list[Capability]
    active_runs: int = 0


class Marker(BaseModel):
    start_s: float
    end_s: float
    kind: Literal["synthetic_annotation"] = "synthetic_annotation"


class SignalWindow(BaseModel):
    recording_id: str
    mode: Literal["synthetic"] = "synthetic"
    start_s: int
    end_s: int
    sample_rate_hz: int
    channel_names: list[str]
    samples_uv: list[list[float]]
    markers: list[Marker]


@lru_cache(maxsize=1)
def recording() -> Recording:
    fixture = next(synthetic_recordings(seed=SEED, subjects=1))
    fixture.eeg_uv.setflags(write=False)
    return fixture


def overview() -> Overview:
    fixture = recording()
    return Overview(
        recording_id=fixture.record_id,
        sample_rate_hz=int(fixture.sfreq),
        duration_s=int(fixture.eeg_uv.shape[1] / fixture.sfreq),
        channel_names=list(fixture.channel_names),
        inventory=[
            Capability(name=name, kind="Model")
            for name in (
                "Dummy classifier",
                "Logistic regression",
                "Random forest",
                "RBF SVM",
                "Gradient boosting",
                "Compact CNN",
            )
        ]
        + [
            Capability(name=name, kind="Codec")
            for name in ("Zlib", "Uniform quantization", "Haar wavelet", "Autoencoder")
        ],
    )


def signal_window(start_s: int) -> SignalWindow:
    fixture = recording()
    rate = int(fixture.sfreq)
    end_s = start_s + WINDOW_SECONDS
    return SignalWindow(
        recording_id=fixture.record_id,
        start_s=start_s,
        end_s=end_s,
        sample_rate_hz=rate,
        channel_names=list(fixture.channel_names),
        samples_uv=fixture.eeg_uv[:, start_s * rate : end_s * rate].tolist(),
        markers=[
            Marker(start_s=start, end_s=end)
            for start, end in fixture.events
            if start < end_s and end > start_s
        ],
    )
