"""A single window and label convention for spectral and raw EEG models."""

from bisect import bisect_right
from collections.abc import Iterable
from operator import index

import numpy as np

from .data import Recording


def window_layout(
    rec: Recording, window_sec: float = 4.0
) -> tuple[int, np.ndarray, np.ndarray]:
    """Return sample width, binary labels and half-open intervals in seconds.

    Discard the incomplete tail. A single annotated event must overlap a
    window by at least one second to make that window positive.
    """
    if not np.isfinite(window_sec) or window_sec < 2 or rec.sfreq < 100:
        raise ValueError("Baseline requires >=100 Hz and windows >=2 seconds")
    width = round(window_sec * rec.sfreq)
    count = rec.eeg_uv.shape[1] // width
    if not count:
        raise ValueError("Recording too short for a complete window")
    edges = np.arange(count + 1) * width / rec.sfreq
    starts, stops = edges[:-1], edges[1:]
    labels = np.zeros(count, dtype=np.int64)
    for start, stop in rec.events:
        overlap = np.minimum(stops, stop) - np.maximum(starts, start)
        labels[overlap >= 1.0] = 1
    return width, labels, np.column_stack((starts, stops))


class WindowDataset:
    """Map-style dataset for one pre-split, in-memory partition.

    Give each partition its own instance after splitting by subject. Raw
    windows stay in microvolts and are copied on access, so a training
    transform cannot mutate the recording. PyTorch's default DataLoader
    collates the NumPy arrays and integer labels into [B, C, T] and [B].
    """

    def __init__(self, records: Iterable[Recording], window_sec: float = 4.0):
        self._records = tuple(records)
        if not self._records:
            raise ValueError("A partition must contain at least one recording")
        first = self._records[0]
        self.sfreq = first.sfreq
        self.channel_names = first.channel_names
        if not self.channel_names:
            raise ValueError("Raw windows require named channels")

        self._offsets = [0]
        self._labels: list[np.ndarray] = []
        for rec in self._records:
            if rec.source != first.source:
                raise ValueError("A partition must use a single data source")
            if rec.sfreq != self.sfreq or rec.channel_names != self.channel_names:
                raise ValueError("Inconsistent sampling rate or ordered channel names")
            width, labels, _ = window_layout(rec, window_sec)
            self.window_samples = width
            self._labels.append(labels)
            self._offsets.append(self._offsets[-1] + len(labels))

    def __len__(self) -> int:
        return self._offsets[-1]

    def __getitem__(self, item: int) -> tuple[np.ndarray, int]:
        i = index(item)
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError("Window index out of range")
        record = bisect_right(self._offsets, i) - 1
        local = i - self._offsets[record]
        start = local * self.window_samples
        eeg = self._records[record].eeg_uv[:, start : start + self.window_samples]
        return eeg.astype(np.float32, order="C", copy=True), int(
            self._labels[record][local]
        )
