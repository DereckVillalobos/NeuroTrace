"""Offline TUSZ window preparation and evaluation-safe normalization."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from math import isclose, isfinite
from operator import index
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .features import eeg_window_features
from .tusz import SEIZURE_LABELS, EDFInfo, Event, inspect_edf, read_eeg

if TYPE_CHECKING:
    from torch import Generator

    from .tusz_cohort import TuszRecording

_SPLITS = {"train", "dev", "eval"}
_OTHER_SEIZURES = SEIZURE_LABELS - {"absz", "seiz", "nesz"}
_TIME_TOL = 1e-8
References = tuple[str | None, ...]


@dataclass(frozen=True)
class PipelineConfig:
    """Explicit ordered montage and parameters for offline preprocessing."""

    channels: tuple[str, ...]
    target_sfreq: int = 128
    window_seconds: float = 4.0
    stride_seconds: float = 4.0
    low_hz: float = 0.5
    high_hz: float = 45.0
    filter_order: int = 4
    mixed_policy: Literal["drop", "threshold"] = "drop"
    min_absence_fraction: float = 0.25
    include_other_seizures: bool = True
    cache_bytes: int = 128 * 1024**2
    max_record_bytes: int = 512 * 1024**2
    seed: int = 42
    exclude_nonspecific: bool = False

    def __post_init__(self) -> None:
        if (
            not isinstance(self.channels, tuple)
            or not self.channels
            or any(not name.strip() for name in self.channels)
            or len(set(self.channels)) != len(self.channels)
        ):
            raise ValueError("Specify a nonempty tuple of unique ordered EEG channels")
        if (
            type(self.target_sfreq) is not int
            or self.target_sfreq < 2
            or not 0 < self.low_hz < self.high_hz < self.target_sfreq / 2
        ):
            raise ValueError("Filter passband must be inside target Nyquist")
        if (
            any(
                not isfinite(seconds) or seconds <= 0
                for seconds in (self.window_seconds, self.stride_seconds)
            )
            or self.window_samples < 2
            or self.stride_samples < 1
        ):
            raise ValueError("Invalid window or stride duration on target sample grid")
        if type(self.filter_order) is not int or not 1 <= self.filter_order <= 12:
            raise ValueError("Filter order must be an integer between 1 and 12")
        if self.mixed_policy not in {"drop", "threshold"} or not (
            0 < self.min_absence_fraction <= 1
        ):
            raise ValueError("Invalid mixed window policy or absence fraction")
        if (
            type(self.cache_bytes) is not int
            or type(self.max_record_bytes) is not int
            or self.cache_bytes < 0
            or self.max_record_bytes <= 0
        ):
            raise ValueError("Invalid recording memory budgets")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an unsigned 32-bit integer")

    @property
    def window_samples(self) -> int:
        return round(self.window_seconds * self.target_sfreq)

    @property
    def stride_samples(self) -> int:
        return round(self.stride_seconds * self.target_sfreq)

    def _signal_key(self) -> tuple[tuple[str, ...], int, float, float, int]:
        return (
            self.channels,
            self.target_sfreq,
            self.low_hz,
            self.high_hz,
            self.filter_order,
        )


def cnn_reference_pipeline(seed: int = 42) -> PipelineConfig:
    """The common 2 × 512 research input and v0.4.1 label policy."""
    return PipelineConfig(
        ("FP1-F7", "FP2-F8"),
        target_sfreq=128,
        window_seconds=4.0,
        stride_seconds=4.0,
        low_hz=0.5,
        high_hz=45.0,
        mixed_policy="threshold",
        min_absence_fraction=0.25,
        exclude_nonspecific=True,
        seed=seed,
    )


@dataclass(frozen=True)
class _SignalPlan:
    info: EDFInfo
    up: int
    down: int
    n_samples: int


def _signal_plan(info: EDFInfo, config: PipelineConfig) -> _SignalPlan:
    if config.high_hz >= min(info.source_sfreqs) / 2:
        raise ValueError("Filter passband exceeds the native Nyquist of an EEG channel")
    ratio = config.target_sfreq / info.sfreq
    rational = Fraction(ratio).limit_denominator(10_000)
    if not isclose(float(rational), ratio, rel_tol=1e-9):
        raise ValueError("Sample rate ratio cannot be represented accurately")
    up, down = rational.numerator, rational.denominator
    n_samples = info.n_samples * up // down
    if n_samples < 2:
        raise ValueError("Recording is too short after resampling")
    # Estimate major filter/resampler buffers, including their float64 intermediates.
    working_bytes = len(config.channels) * 8 * (5 * info.n_samples + 2 * n_samples)
    if working_bytes > config.max_record_bytes:
        raise ValueError("Estimated recording working set exceeds max_record_bytes")
    return _SignalPlan(info, up, down, n_samples)


def _process_record(
    path: Path, plan: _SignalPlan, config: PipelineConfig
) -> np.ndarray:
    signal = read_eeg(path, channels=config.channels, max_bytes=config.max_record_bytes)
    if signal.info != plan.info:
        raise ValueError("EDF metadata changed after dataset indexing")
    sos = butter(
        config.filter_order,
        [config.low_hz, config.high_hz],
        btype="bandpass",
        fs=plan.info.sfreq,
        output="sos",
    )
    zero_poles = min(np.count_nonzero(sos[:, 2] == 0), np.count_nonzero(sos[:, 5] == 0))
    padlen = 3 * (2 * len(sos) + 1 - zero_poles)
    if plan.info.n_samples <= padlen:
        raise ValueError("Recording is too short for the configured zero-phase filter")
    # MNE reports volts. Retain microvolts for numerical scale and feature units.
    signal_uv = np.multiply(signal.data, 1e6, dtype=np.float64)
    filtered = sosfiltfilt(sos, signal_uv, axis=-1, padlen=padlen)
    if plan.up != plan.down:
        filtered = resample_poly(filtered, plan.up, plan.down, axis=-1, padtype="line")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.ascontiguousarray(filtered[:, : plan.n_samples], dtype=np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite samples after signal preprocessing")
    return result


def _ordered_records(records: Iterable[TuszRecording]) -> tuple[TuszRecording, ...]:
    ordered = tuple(sorted(records, key=lambda record: (record.split, record.id)))
    owners: dict[str, str] = {}
    keys: set[str] = set()
    paths: set[Path] = set()
    for record in ordered:
        if record.split not in _SPLITS or not record.patient or not record.id:
            raise ValueError("Invalid recording identity or official partition")
        if owners.setdefault(record.patient, record.split) != record.split:
            raise ValueError("A patient occurs in multiple official partitions")
        if record.id in keys or record.path in paths:
            raise ValueError("Repeated TUSZ recording")
        keys.add(record.id)
        paths.add(record.path)
    return ordered


def _record_plans(
    records: Sequence[TuszRecording], config: PipelineConfig
) -> tuple[tuple[_SignalPlan, ...], References]:
    plans = tuple(
        _signal_plan(inspect_edf(record.path, channels=config.channels), config)
        for record in records
    )
    references = plans[0].info.references
    if any(
        reference is None and "-" not in channel
        for channel, reference in zip(plans[0].info.channels, references)
    ):
        raise ValueError("Requested referential channels must have known references")
    if any(plan.info.references != references for plan in plans):
        raise ValueError("Inconsistent EEG references in the requested channel montage")
    return plans, references


@dataclass(frozen=True, repr=False)
class TrainNormalization:
    """Channelwise population statistics fitted on preprocessed train samples."""

    mean_uv: tuple[float, ...]
    scale_uv: tuple[float, ...]
    references: References
    train_patients: tuple[str, ...]
    train_records: tuple[str, ...]
    sample_count: int
    signal_key: tuple[tuple[str, ...], int, float, float, int]


def fit_train_normalization(
    records: Iterable[TuszRecording], config: PipelineConfig
) -> TrainNormalization:
    """Use official train records only. For grouped CV, pass just the fit fold."""
    selected = _ordered_records(records)
    if not selected or any(record.split != "train" for record in selected):
        raise ValueError(
            "Normalization requires a nonempty collection of train records"
        )
    plans, references = _record_plans(selected, config)
    count = 0
    mean = np.zeros(len(config.channels), dtype=np.float64)
    m2 = np.zeros_like(mean)
    for record, plan in zip(selected, plans):
        data = _process_record(record.path, plan, config)
        # Count each sample once even when windows overlap and bound float64 scratch.
        for start in range(0, data.shape[1], 65_536):
            block = data[:, start : start + 65_536].astype(np.float64)
            size = block.shape[1]
            local_mean = block.mean(axis=1)
            delta = local_mean - mean
            local_m2 = ((block - local_mean[:, None]) ** 2).sum(axis=1)
            m2 += local_m2 + delta**2 * count * size / (count + size)
            mean += delta * size / (count + size)
            count += size
        del data
    scale = np.sqrt(m2 / count)
    scale[scale < 1e-6] = 1.0
    return TrainNormalization(
        tuple(map(float, mean)),
        tuple(map(float, scale)),
        references,
        tuple(sorted({record.patient for record in selected})),
        tuple(record.id for record in selected),
        count,
        config._signal_key(),
    )


@dataclass(frozen=True)
class _Segment:
    start: float
    stop: float
    kind: str


def _timeline(
    events: Iterable[Event],
    duration: float,
    *,
    exclude_nonspecific: bool = False,
    channel_background: tuple[Event, ...] = (),
    has_term: bool = True,
) -> tuple[_Segment, ...]:
    changes: dict[float, Counter[str]] = defaultdict(Counter)
    for event in events:
        if not 0 <= event.start < event.stop <= duration + _TIME_TOL:
            raise ValueError("Window annotations exceed EDF duration")
        changes[event.start][event.label] += 1
        changes[min(event.stop, duration)][event.label] -= 1
    for event in channel_background:
        changes[event.start]["channel_background"] += 1
        changes[min(event.stop, duration)]["channel_background"] -= 1
    changes[duration]
    segments = []
    active: Counter[str] = Counter()
    previous = 0.0
    for time in sorted(changes):
        if time > previous:
            labels = active.keys() - {"channel_background"}
            if not labels:
                if "channel_background" in active:
                    kind = (
                        "channel_background_only"
                        if has_term
                        else "channel_background_missing_term"
                    )
                else:
                    kind = (
                        "annotation_gap" if has_term else "annotation_gap_missing_term"
                    )
            elif len(labels) > 1:
                kind = "conflict"
            else:
                label = next(iter(labels))
                if label == "absz":
                    kind = "absence"
                elif label == "bckg":
                    kind = "background"
                elif label in _OTHER_SEIZURES and not (
                    exclude_nonspecific and label in {"gnsz", "fnsz"}
                ):
                    kind = "other_seizure"
                else:
                    kind = {
                        "seiz": "generic_seizure",
                        "nesz": "nonepileptic_uncertain",
                        "gnsz": "nonspecific_seizure",
                        "fnsz": "nonspecific_seizure",
                    }.get(label, "unsupported_label")
            segments.append(_Segment(previous, time, kind))
        active.update(changes[time])
        active = +active
        previous = time
    return tuple(segments)


_UNKNOWN_REASONS = {
    "channel_background_only",
    "channel_background_missing_term",
    "annotation_gap",
    "annotation_gap_missing_term",
    "generic_seizure",
    "nonepileptic_uncertain",
    "nonspecific_seizure",
    "unsupported_label",
}


def _window_kind(
    start: float,
    stop: float,
    segments: tuple[_Segment, ...],
    ends: tuple[float, ...],
    config: PipelineConfig,
) -> tuple[str, tuple[str, ...]]:
    overlap: dict[str, float] = defaultdict(float)
    for i in range(bisect_right(ends, start), len(segments)):
        segment = segments[i]
        if segment.start >= stop:
            break
        length = min(stop, segment.stop) - max(start, segment.start)
        if length > _TIME_TOL:
            overlap[segment.kind] += length
    width = stop - start
    if overlap["conflict"]:
        return "conflict", ()
    reasons = set(overlap) & _UNKNOWN_REASONS
    if sum(overlap.values()) + _TIME_TOL < width:
        reasons.add("annotation_gap")
    if reasons:
        return "unknown", tuple(sorted(reasons))
    if overlap["absence"] + _TIME_TOL >= width:
        return "absence", ()
    if overlap["background"] + _TIME_TOL >= width:
        return "background", ()
    if overlap["other_seizure"] + _TIME_TOL >= width:
        return (
            "other_seizure" if config.include_other_seizures else "excluded_other"
        ), ()
    if (
        config.mixed_policy == "threshold"
        and not overlap["other_seizure"]
        and overlap["absence"] + _TIME_TOL >= config.min_absence_fraction * width
    ):
        return "mixed_absence", ()
    return "mixed", ()


_LABELS = {"background": 0, "other_seizure": 0, "absence": 1, "mixed_absence": 1}


@dataclass(frozen=True, repr=False)
class WindowInfo:
    """Local provenance for grouping and analysis. Contains restricted IDs."""

    record_id: str
    patient: str
    split: str
    start: float
    stop: float
    kind: str
    label: int


class TuszWindowDataset:
    """Map-style dataset; default PyTorch collation produces [B, C, T] and [B].

    The index reads only metadata. Signal arrays are loaded on demand, cached
    per process by bytes, and never serialized with the dataset.

    For validation inside the official train partition, pass the held-out
    records and set held_out=True to verify normalization fit patients.
    """

    def __init__(
        self,
        records: Iterable[TuszRecording],
        config: PipelineConfig,
        *,
        split: str,
        normalization: TrainNormalization | None = None,
        held_out: bool = False,
    ) -> None:
        if split not in _SPLITS:
            raise ValueError("Unknown official partition")
        self.config = config
        self._records = tuple(
            record for record in _ordered_records(records) if record.split == split
        )
        if not self._records:
            raise ValueError("Requested official partition has no records")
        self._plans, self.references = _record_plans(self._records, config)
        self.channel_names = self._plans[0].info.channels
        self.sfreq = config.target_sfreq
        self._normalization = normalization
        if normalization is not None:
            if (
                normalization.signal_key != config._signal_key()
                or normalization.references != self.references
            ):
                raise ValueError(
                    "Train normalization is incompatible with signal preprocessing"
                )
            if (held_out or split != "train") and set(
                normalization.train_patients
            ).intersection(record.patient for record in self._records):
                raise ValueError(
                    "Normalization fit patients occur in the requested partition"
                )
        self.window_counts: Counter[str] = Counter()
        self.unknown_combinations: Counter[str] = Counter()
        self._windows: list[tuple[int, int, str]] = []
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        for rec_index, (record, plan) in enumerate(zip(self._records, self._plans)):
            segments = _timeline(
                record.events,
                plan.info.duration,
                exclude_nonspecific=config.exclude_nonspecific,
                channel_background=record.channel_background,
                has_term="csv_bi" in record.annotation_source,
            )
            ends = tuple(segment.stop for segment in segments)
            stop = plan.n_samples - config.window_samples + 1
            for start in range(0, stop, config.stride_samples):
                kind, reasons = _window_kind(
                    start / self.sfreq,
                    (start + config.window_samples) / self.sfreq,
                    segments,
                    ends,
                    config,
                )
                self.window_counts[kind] += 1
                if reasons:
                    self.unknown_combinations["+".join(reasons)] += 1
                if kind in _LABELS:
                    self._windows.append((rec_index, start, kind))

    def __getstate__(self) -> dict[str, object]:
        return dict(vars(self), _cache=OrderedDict(), _cache_bytes=0)

    def __len__(self) -> int:
        return len(self._windows)

    def _signal(self, rec_index: int) -> np.ndarray:
        if rec_index in self._cache:
            self._cache.move_to_end(rec_index)
            return self._cache[rec_index]
        data = _process_record(
            self._records[rec_index].path, self._plans[rec_index], self.config
        )
        if data.nbytes <= self.config.cache_bytes:
            while self._cache_bytes + data.nbytes > self.config.cache_bytes:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes
            self._cache[rec_index] = data
            self._cache_bytes += data.nbytes
        return data

    def window(self, item: int) -> WindowInfo:
        """Return half-open window metadata for local analysis."""
        rec_index, start, kind = self._windows[index(item)]
        record = self._records[rec_index]
        return WindowInfo(
            record.id,
            record.patient,
            record.split,
            start / self.sfreq,
            (start + self.config.window_samples) / self.sfreq,
            kind,
            _LABELS[kind],
        )

    def _window_data(self, item: int) -> tuple[np.ndarray, int]:
        rec_index, start, kind = self._windows[index(item)]
        signal = self._signal(rec_index)[:, start : start + self.config.window_samples]
        return signal, _LABELS[kind]

    def __getitem__(self, item: int) -> tuple[np.ndarray, int]:
        signal, label = self._window_data(item)
        if self._normalization is None:
            return signal.copy(order="C"), label
        mean = np.asarray(self._normalization.mean_uv)[:, None]
        scale = np.asarray(self._normalization.scale_uv)[:, None]
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            value = np.ascontiguousarray((signal - mean) / scale, dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError("Nonfinite samples after train normalization")
        return value, label

    def features(self, item: int) -> tuple[np.ndarray, int]:
        """Compute amplitude and Welch features on preprocessed microvolts."""
        signal, label = self._window_data(item)
        return self._features(signal), label

    def _features(self, signal: np.ndarray) -> np.ndarray:
        return eeg_window_features(signal[None, ...].astype(np.float64), self.sfreq)[0]

    def iter_features(self) -> Iterator[tuple[WindowInfo, np.ndarray]]:
        """Walk the index in record order, processing each referenced EDF once."""
        for window, signal in self._iter_windows():
            yield window, self._features(signal)

    def iter_signals(self) -> Iterator[tuple[WindowInfo, np.ndarray]]:
        """Yield eligible windows in microvolts without learned normalization."""
        for window, signal in self._iter_windows():
            yield window, signal.copy(order="C")

    def _iter_windows(self) -> Iterator[tuple[WindowInfo, np.ndarray]]:
        previous = -1
        signal: np.ndarray | None = None
        for item, (record, start, _) in enumerate(self._windows):
            if record != previous:
                signal = None
                signal = self._signal(record)
                previous = record
            assert signal is not None
            stop = start + self.config.window_samples
            yield self.window(item), signal[:, start:stop]

    def torch_generator(self) -> Generator:
        """Return a fresh CPU generator for reproducible PyTorch sampling."""
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError(
                'Install PyTorch support with pip install -e ".[torch]"'
            ) from exc
        return torch.Generator().manual_seed(self.config.seed)
