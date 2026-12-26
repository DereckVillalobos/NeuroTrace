"""Effective rate, distortion, spectral preservation and codec resource measures."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import floor, log10, sqrt
from time import perf_counter_ns
import tracemalloc
from typing import Any

import numpy as np
from scipy.signal import welch

from .eeg_codec import SAMPLES, NeuralCodec, decode, encode
from .features import BANDS

_SPECTRAL_BANDS = (*BANDS, (2.5, 4))
_BAND_NAMES = ("delta", "theta", "alpha", "beta", "gamma", "2p5_to_4_hz")


def _band_fractions(x: np.ndarray) -> np.ndarray:
    hz, power = welch(x.astype(np.float64), fs=128, nperseg=256, axis=-1)
    bands = np.stack(
        [power[..., (hz >= lo) & (hz < hi)].sum(axis=-1) for lo, hi in _SPECTRAL_BANDS],
        axis=-1,
    )
    total = bands[..., : len(BANDS)].sum(axis=-1, keepdims=True)
    return bands / np.where(total > 0, total, 1.0)


@dataclass
class Measurements:
    windows: int = 0
    streams: int = 0
    encoded: int = 0
    signal_energy: float = 0.0
    error_energy: float = 0.0
    band_error: np.ndarray = field(
        default_factory=lambda: np.zeros(len(_SPECTRAL_BANDS))
    )
    encode_ns: list[float] = field(default_factory=list)
    decode_ns: list[float] = field(default_factory=list)
    peak_python_bytes: int = 0
    decoder_bytes: int = 0
    full_model_bytes: int = 0

    def update(
        self,
        original: np.ndarray,
        restored: np.ndarray,
        encoded: int,
        enc_ns: int,
        dec_ns: int,
    ) -> None:
        n = len(original)
        self.windows += n
        self.streams += 1
        self.encoded += encoded
        orig64 = original.astype(np.float64)
        self.signal_energy += float(np.square(orig64).sum())
        self.error_energy += float(np.square(orig64 - restored).sum())
        self.band_error += np.abs(
            _band_fractions(original) - _band_fractions(restored)
        ).sum(axis=(0, 1))
        self.encode_ns.append(enc_ns / n)
        self.decode_ns.append(dec_ns / n)

    def summary(self) -> dict[str, Any]:
        samples = self.windows * SAMPLES
        raw = samples * 4
        mse = self.error_energy / samples
        savings = (raw - self.encoded) / self.windows
        return {
            "windows": self.windows,
            "streams": self.streams,
            "float32_reference_bytes": raw,
            "encoded_bytes": self.encoded,
            "effective_ratio": raw / self.encoded,
            "storage_reduction": 1 - self.encoded / raw,
            "bits_per_sample": self.encoded * 8 / samples,
            "decoder_artifact_bytes": self.decoder_bytes,
            "full_autoencoder_artifact_bytes": self.full_model_bytes,
            "ratio_with_decoder": raw / (self.encoded + self.decoder_bytes),
            "ratio_with_full_model": raw / (self.encoded + self.full_model_bytes),
            "bits_per_sample_with_decoder": (self.encoded + self.decoder_bytes)
            * 8
            / samples,
            "bits_per_sample_with_full_model": (self.encoded + self.full_model_bytes)
            * 8
            / samples,
            "estimated_decoder_break_even_windows": (
                floor(self.decoder_bytes / savings) + 1 if savings > 0 else None
            ),
            "mse_uv2": mse,
            "rmse_uv": sqrt(mse),
            "prd_percent": 100 * sqrt(self.error_energy / self.signal_energy)
            if self.signal_energy
            else None,
            "snr_db": 10 * (log10(self.signal_energy) - log10(self.error_energy))
            if self.signal_energy and self.error_energy
            else None,
            "zero_squared_error": self.error_energy == 0,
            "band_fraction_mae": dict(
                zip(_BAND_NAMES, (self.band_error / (2 * self.windows)).tolist())
            ),
            "encode_ms_per_window_p50": float(np.median(self.encode_ns)) / 1e6,
            "decode_ms_per_window_p50": float(np.median(self.decode_ns)) / 1e6,
            "encode_ms_per_window_p95": float(np.percentile(self.encode_ns, 95)) / 1e6,
            "decode_ms_per_window_p95": float(np.percentile(self.decode_ns, 95)) / 1e6,
            "representative_python_peak_bytes": self.peak_python_bytes,
        }


def roundtrip(
    windows: np.ndarray,
    codec: str,
    parameter: int,
    model: NeuralCodec | None,
    aggregate: Measurements,
    *,
    profile_allocation: bool,
) -> np.ndarray:
    start = perf_counter_ns()
    payload = encode(windows, codec, parameter, model)
    middle = perf_counter_ns()
    restored = decode(payload, model)
    end = perf_counter_ns()
    aggregate.update(windows, restored, len(payload), middle - start, end - middle)
    if profile_allocation and not tracemalloc.is_tracing():
        tracemalloc.start()
        try:
            decode(encode(windows, codec, parameter, model), model)
            aggregate.peak_python_bytes = max(
                aggregate.peak_python_bytes, tracemalloc.get_traced_memory()[1]
            )
        finally:
            tracemalloc.stop()
    return restored


def pareto(
    points: dict[str, dict[str, Any]], *, rate: str = "bits_per_sample"
) -> list[str]:
    """Compute train non-dominance over stream rate, RMSE, AP loss and codec time."""
    vectors = {
        key: (
            result[rate],
            result["rmse_uv"],
            -result["mean_fold_ap"],
            result["encode_ms_per_window_p50"] + result["decode_ms_per_window_p50"],
        )
        for key, result in points.items()
    }
    return [
        key
        for key, point in vectors.items()
        if not any(
            all(a <= b for a, b in zip(other, point))
            and any(a < b for a, b in zip(other, point))
            for other in vectors.values()
        )
    ]
