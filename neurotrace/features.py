"""Non-overlapping window features with a fixed schema across channel montages."""

import numpy as np

from .data import Recording
from .windowing import window_layout

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
FEATURE_NAMES = tuple(
    f"{n}_{agg}"
    for n in [
        "log_rms",
        "log_line_length",
        "rel_delta",
        "rel_theta",
        "rel_alpha",
        "rel_beta",
        "rel_gamma",
    ]
    for agg in ("median", "p90")
)


def eeg_window_features(signal: np.ndarray, sfreq: float) -> np.ndarray:
    """Summarize [window, channel, sample] EEG over channels."""
    from scipy.signal import welch

    signal = signal - np.median(signal, axis=-1, keepdims=True)
    rms = np.log1p(np.sqrt(np.mean(signal**2, axis=-1)))
    ll = np.log1p(np.mean(np.abs(np.diff(signal, axis=-1)), axis=-1))
    f, p = welch(
        signal,
        fs=sfreq,
        nperseg=min(signal.shape[-1], int(2 * sfreq)),
        axis=-1,
        detrend="constant",
    )
    powers = [p[..., (f >= lo) & (f < hi)].sum(axis=-1) for lo, hi in BANDS]
    denominator = sum(powers) + 1e-12
    return np.stack(
        [
            stat
            for value in [rms, ll] + [power / denominator for power in powers]
            for stat in (
                np.median(value, axis=-1),
                np.percentile(value, 90, axis=-1),
            )
        ],
        axis=1,
    )


def windows(rec: Recording, window_sec: float = 4.0):
    """Return spectral and amplitude features, binary labels, and intervals."""
    width, y, times = window_layout(rec, window_sec)
    count = len(y)
    # Batch features in bounded groups without normalization across patients.
    blocks = []
    for start_i in range(0, count, 128):
        stop_i = min(count, start_i + 128)
        signal = (
            rec.eeg_uv[:, start_i * width : stop_i * width]
            .reshape(rec.eeg_uv.shape[0], stop_i - start_i, width)
            .transpose(1, 0, 2)
        )
        blocks.append(eeg_window_features(signal, rec.sfreq))
    return np.concatenate(blocks), y, times
