"""Local TUSZ v2.0.6 annotation and signal adapter."""

from __future__ import annotations

import csv
import re
import warnings
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

ABSENCE_LABEL = "absz"
BACKGROUND_LABEL = "bckg"
SEIZURE_LABELS = frozenset(
    {
        "seiz",
        "fnsz",
        "gnsz",
        "spsz",
        "cpsz",
        ABSENCE_LABEL,
        "tnsz",
        "cnsz",
        "tcsz",
        "atsz",
        "mysz",
    }
)
TUSZ_LABELS = SEIZURE_LABELS | {BACKGROUND_LABEL, "nesz"}

_COLUMNS = ("channel", "start_time", "stop_time", "label", "confidence")
_DURATION = re.compile(
    r"#\s*duration\s*=\s*(\S+)\s*(?:s|secs?|seconds?)?\s*$", re.IGNORECASE
)
_ROUNDING_SECONDS = 0.001


class TUSZError(ValueError):
    """A local TUSZ file, signal layout or adapter setting is invalid."""


class TUSZDependencyError(TUSZError):
    """The optional EDF reader is unavailable."""


@dataclass(frozen=True)
class Annotation:
    channel: str
    start: float
    stop: float
    label: str
    confidence: float


@dataclass(frozen=True)
class Event:
    start: float
    stop: float
    label: str


def read_annotations(
    path: Path, *, duration: float | None = None
) -> tuple[Annotation, ...]:
    """Read either sidecar, validating bounds against available durations in seconds."""
    return read_annotation_file(path, duration=duration)[0]


def read_annotation_file(
    path: Path, *, duration: float | None = None
) -> tuple[tuple[Annotation, ...], float | None]:
    """Read annotation rows and their optional declared recording duration."""
    suffix = path.suffix.lower()
    if suffix not in {".csv", ".csv_bi"}:
        raise TUSZError("Expected a CSV or CSV_BI annotation sidecar")
    if duration is not None and (not isfinite(duration) or duration <= 0):
        raise TUSZError("Invalid recording duration")
    rows: list[Annotation] = []
    columns: list[str] = []
    declared: float | None = None
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            for line in stream:
                line = line.strip()
                if not line:
                    continue
                if line.startswith("#"):
                    if re.match(r"#\s*duration\b", line, re.IGNORECASE):
                        match = _DURATION.fullmatch(line)
                        if match is None or declared is not None:
                            raise TUSZError("Invalid annotation duration metadata")
                        declared = float(match[1])
                        if not isfinite(declared) or declared <= 0:
                            raise TUSZError("Invalid annotation duration metadata")
                    continue
                values = [
                    value.strip() for value in next(csv.reader([line], strict=True))
                ]
                if not columns:
                    columns = [value.lower() for value in values]
                    if len(columns) != len(_COLUMNS) or set(columns) != set(_COLUMNS):
                        raise TUSZError("Unexpected annotation columns")
                    continue
                if len(values) != len(columns):
                    raise TUSZError("Unexpected annotation row width")
                fields = dict(zip(columns, values))
                row = _annotation(fields)
                if suffix == ".csv_bi" and row.channel != "TERM":
                    raise TUSZError("CSV_BI requires the TERM channel")
                rows.append(row)
    except TUSZError:
        raise
    except (OSError, ValueError, csv.Error):
        raise TUSZError("Cannot parse annotation sidecar") from None
    if not rows:
        raise TUSZError("Annotation sidecar has no intervals")
    if (
        duration is not None
        and declared is not None
        and not isclose(duration, declared, abs_tol=_ROUNDING_SECONDS, rel_tol=0)
    ):
        raise TUSZError("Annotation and EDF durations disagree")
    bound = duration if duration is not None else declared
    return tuple(_bound_annotation(row, bound) for row in rows), declared


def _annotation(fields: dict[str, str]) -> Annotation:
    start, stop = float(fields["start_time"]), float(fields["stop_time"])
    confidence = float(fields["confidence"])
    label = fields["label"].lower()
    channel = fields["channel"].upper()
    if not (isfinite(start) and isfinite(stop) and 0 <= start < stop):
        raise TUSZError("Invalid annotation interval")
    if not isfinite(confidence) or not 0 <= confidence <= 1:
        raise TUSZError("Invalid annotation confidence")
    if label not in TUSZ_LABELS:
        raise TUSZError("Unknown TUSZ annotation label")
    if not channel:
        raise TUSZError("Missing annotation channel")
    parsed = _channel_name(channel)
    if parsed is not None:
        name, reference = parsed
        channel = f"{name}-{reference}" if reference else name
    return Annotation(channel, start, stop, label, confidence)


def _bound_annotation(row: Annotation, bound: float | None) -> Annotation:
    if bound is None or row.stop <= bound:
        return row
    if row.start >= bound or not isclose(
        row.stop, bound, abs_tol=_ROUNDING_SECONDS, rel_tol=0
    ):
        raise TUSZError("Annotation interval exceeds recording duration")
    return Annotation(row.channel, row.start, bound, row.label, row.confidence)


def merge_events(annotations: Iterable[Annotation]) -> tuple[Event, ...]:
    """Collapse strictly overlapping intervals within each label in one recording.

    The right boundary is exclusive. Contiguous intervals remain separate, and
    conflicts between labels remain visible downstream.
    """
    by_label: dict[str, list[Annotation]] = defaultdict(list)
    for row in annotations:
        by_label[row.label].append(row)
    result: list[Event] = []
    for label, rows in by_label.items():
        merged: list[Event] = []
        for row in sorted(rows, key=lambda item: (item.start, item.stop)):
            if merged and row.start < merged[-1].stop:
                previous = merged[-1]
                merged[-1] = Event(previous.start, max(previous.stop, row.stop), label)
            else:
                merged.append(Event(row.start, row.stop, label))
        result.extend(merged)
    return tuple(
        sorted(result, key=lambda event: (event.start, event.stop, event.label))
    )


# T3/T4 and T5/T6 are the historical names for the same 10–20 positions.
_ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
_ELECTRODE = r"(?:FP|AF|FT|FC|TP|CP|PO|[FCTPOIAM])(?:10|[1-9]|Z)"
_CHANNEL = re.compile(rf"({_ELECTRODE})(?:-({_ELECTRODE}|REF|LE|AR|AVG))?")
# Native EDF units converted by MNE to volts. Unknown physical dimensions are rejected.
_VOLTAGE_UNITS = {b"V", b"mV", b"uV", b"\xb5V", b"\x83\xcaV"}
_DEFAULT_DECODE_BYTES = 512 * 1024**2


@dataclass(frozen=True)
class EDFInfo:
    n_samples: int
    duration: float
    sfreq: float
    channels: tuple[str, ...]
    references: tuple[str | None, ...]
    source_sfreqs: tuple[float, ...]


@dataclass(frozen=True)
class EEGSignal:
    info: EDFInfo
    data: NDArray[np.float32]  # channels x samples in volts


@dataclass(frozen=True)
class _Channel:
    raw_name: str
    name: str
    reference: str | None
    samples_per_record: int
    calibrated: bool


@dataclass(frozen=True)
class _Projection:
    name: str
    first: _Channel
    second: _Channel | None = None
    negate: bool = False

    @property
    def reference(self) -> str | None:
        return self.first.reference if self.second is None else None


def _channel_name(name: str) -> tuple[str, str | None] | None:
    name = re.sub(r"\s*-\s*", "-", name.strip().upper())
    if name.startswith("EEG "):
        name = name[4:].strip()
    match = _CHANNEL.fullmatch(name)
    if match is None:
        return None
    first = _ALIASES.get(match[1], match[1])
    other = match[2]
    if other is None or other in {"REF", "LE", "AR", "AVG"}:
        return first, other
    second = _ALIASES.get(other, other)
    return (f"{first}-{second}", None) if first != second else None


def _edf_header(path: Path) -> tuple[tuple[_Channel, ...], float, int]:
    """Validate contiguous EDF payload geometry before MNE can repair it."""
    try:
        with path.open("rb") as stream:
            header = stream.read(256)
            if len(header) != 256 or header[:8].strip() != b"0":
                raise TUSZError("Invalid EDF header")
            count = int(header[252:256])
            declared_records = int(header[236:244])
            seconds = float(header[244:252])
            header_bytes = 256 * (1 + count)
            if (
                count <= 0
                or int(header[184:192]) != header_bytes
                or declared_records < -1
                or not isfinite(seconds)
                or seconds <= 0
                or header[192:236].startswith(b"EDF+D")
            ):
                raise TUSZError("Invalid or unsupported EDF layout")
            fields = stream.read(256 * count)
            payload = stream.seek(0, 2) - header_bytes
        if len(fields) != 256 * count:
            raise TUSZError("Truncated EDF header")

        def field(offset: int, index: int, width: int = 8) -> bytes:
            start = offset * count + index * width
            return fields[start : start + width].strip()

        samples = tuple(int(field(216, index)) for index in range(count))
        if min(samples) <= 0:
            raise TUSZError("Invalid EDF samples per record")
        records, extra = divmod(payload, 2 * sum(samples))
        if (
            records <= 0
            or extra
            or declared_records not in {-1, records}
            or not isfinite(seconds * records)
        ):
            raise TUSZError("EDF payload length disagrees with header")
        channels: list[_Channel] = []
        for index, native_samples in enumerate(samples):
            raw_name = field(0, index, 16).decode("latin-1")
            parsed = _channel_name(raw_name)
            if parsed is None:
                continue
            name, reference = parsed
            physical_min, physical_max = (
                float(field(104, index)),
                float(field(112, index)),
            )
            digital_min, digital_max = int(field(120, index)), int(field(128, index))
            calibrated = (
                field(96, index) in _VOLTAGE_UNITS
                and isfinite(physical_max - physical_min)
                and physical_max != physical_min
                and -32768 <= digital_min < digital_max <= 32767
            )
            channels.append(
                _Channel(raw_name, name, reference, native_samples, calibrated)
            )
    except TUSZError:
        raise
    except (OSError, ValueError, OverflowError):
        raise TUSZError("Cannot parse EDF header") from None
    if not channels:
        raise TUSZError("EDF contains no recognizable scalp EEG channels")
    return tuple(channels), seconds, records


def _projections(
    available: Sequence[_Channel], channels: Sequence[str] | None
) -> tuple[_Projection, ...]:
    by_name: dict[str, _Channel] = {}
    for channel in available:
        if channel.name in by_name:
            raise TUSZError("Ambiguous normalized EEG channel")
        by_name[channel.name] = channel
    if channels is None:
        return tuple(_Projection(channel.name, channel) for channel in available)
    result: list[_Projection] = []
    for requested in channels:
        parsed = _channel_name(requested)
        if parsed is None:
            raise TUSZError("Invalid requested EEG channel")
        name, reference = parsed
        if name in by_name:
            native = by_name[name]
            if reference is not None and native.reference != reference:
                raise TUSZError("Requested EEG channel has a different reference")
            result.append(_Projection(name, native))
            continue
        if "-" not in name:
            raise TUSZError("Requested EEG channel is missing")
        first, second = name.split("-")
        reverse = by_name.get(f"{second}-{first}")
        if reverse is not None:
            result.append(_Projection(name, reverse, negate=True))
            continue
        a, b = by_name.get(first), by_name.get(second)
        if a is None or b is None or a.reference is None or a.reference != b.reference:
            raise TUSZError(
                "Cannot derive bipolar EEG channel from a known common reference"
            )
        result.append(_Projection(name, a, b))
    if not result or len({item.name for item in result}) != len(result):
        raise TUSZError("Expected unique requested EEG channels")
    return tuple(result)


def _edf_layout(
    path: Path, channels: Sequence[str] | None
) -> tuple[EDFInfo, tuple[_Projection, ...], tuple[_Channel, ...]]:
    available, seconds, records = _edf_header(path)
    projections = _projections(available, channels)
    inputs = {
        item
        for projection in projections
        for item in (projection.first, projection.second)
        if item is not None
    }
    if any(not item.calibrated for item in inputs):
        raise TUSZError("Invalid EDF EEG calibration or voltage units")
    rates = tuple(sorted({item.samples_per_record / seconds for item in inputs}))
    if not all(isfinite(rate) and rate > 0 for rate in rates):
        raise TUSZError("Invalid EDF sampling frequency")
    info = EDFInfo(
        n_samples=max(item.samples_per_record for item in inputs) * records,
        duration=seconds * records,
        sfreq=rates[-1],
        channels=tuple(item.name for item in projections),
        references=tuple(item.reference for item in projections),
        source_sfreqs=rates,
    )
    return (
        info,
        projections,
        tuple(channel for channel in available if channel in inputs),
    )


def inspect_edf(path: Path, *, channels: Sequence[str] | None = None) -> EDFInfo:
    """Report selected signal layout without decoding EEG samples."""
    info, _, _ = _edf_layout(path, channels)
    return info


def read_eeg(
    path: Path,
    *,
    channels: Sequence[str] | None = None,
    max_bytes: int = _DEFAULT_DECODE_BYTES,
) -> EEGSignal:
    """Decode selected scalp channels to float32 volts with MNE.

    Mixed-rate inputs use one full-record read so MNE aligns them to the
    highest selected native rate without chunk-dependent interpolation edges.
    Equal-rate signals are decoded in chunks into the output array.
    """
    info, projections, inputs = _edf_layout(path, channels)
    mixed_rates = len(info.source_sfreqs) > 1
    step = (
        info.n_samples
        if mixed_rates
        else max(1, round(min(info.n_samples, 60 * info.sfreq)))
    )
    output_bytes = 4 * len(projections) * info.n_samples
    # Budget the output, float64 decoded samples and a conservative workspace allowance.
    if max_bytes <= 0 or output_bytes + 32 * len(inputs) * step > max_bytes:
        raise TUSZError("EDF decode exceeds configured memory budget")
    try:
        import mne
    except ImportError:
        raise TUSZDependencyError(
            "Install EDF support with neurotrace-research[edf]"
        ) from None

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            raw = mne.io.read_raw_edf(
                str(path),
                include=[item.raw_name for item in inputs],
                infer_types=False,
                stim_channel=None,
                preload=False,
                verbose="ERROR",
            )
            try:
                indexes = {name: index for index, name in enumerate(raw.ch_names)}
                if (
                    raw.n_times != info.n_samples
                    or not isclose(float(raw.info["sfreq"]), info.sfreq)
                    or set(indexes) != {item.raw_name for item in inputs}
                ):
                    raise TUSZError("MNE and EDF header disagree")
                data = np.empty((len(projections), info.n_samples), dtype=np.float32)
                for start in range(0, info.n_samples, step):
                    stop = min(start + step, info.n_samples)
                    chunk = raw.get_data(start=start, stop=stop)
                    _project(data[:, start:stop], chunk, indexes, projections)
            finally:
                raw.close()
    except TUSZError:
        raise
    except (
        OSError,
        RuntimeError,
        ValueError,
        IndexError,
        ZeroDivisionError,
    ):
        raise TUSZError("MNE could not decode the EDF signal") from None
    return EEGSignal(info, data)


def _project(
    output: NDArray[np.float32],
    chunk: NDArray[np.float64],
    indexes: dict[str, int],
    projections: Sequence[_Projection],
) -> None:
    with np.errstate(over="ignore", invalid="ignore"):
        for index, item in enumerate(projections):
            values = chunk[indexes[item.first.raw_name]]
            if item.second is not None:
                values = values - chunk[indexes[item.second.raw_name]]
            elif item.negate:
                values = -values
            output[index] = values
        if not np.isfinite(output).all():
            raise TUSZError("Nonfinite decoded EEG signal")
