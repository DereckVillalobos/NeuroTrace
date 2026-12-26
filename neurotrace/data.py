"""Recording contract, CHB-MIT ingestion and artificial engineering fixtures."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import re

import numpy as np

Events = tuple[tuple[float, float], ...]
CHB_SOURCE = "CHB-MIT/general seizure"
MAX_SUMMARY_BYTES = 2 * 1024**2
_CASE = r"chb(?:0[1-9]|1[0-9]|2[0-4])"
_FILE = re.compile(rf"(?:{_CASE}_[0-9]{{2}}|chb02_16\+|chb17[abc]_[0-9]{{2}})\.edf")
_BOUNDARY = re.compile(
    r"Seizure(?:\s+[0-9]+)?\s+(Start|End) Time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds?",
    re.I,
)


def _validate_events(events: Events, duration: float) -> None:
    previous = 0.0
    for start, end in events:
        if not (previous <= start < end <= duration and isfinite(end)):
            raise ValueError("Invalid, overlapping or out-of-bounds event")
        previous = end


@dataclass(frozen=True)
class Recording:
    source: str
    subject: str
    record_id: str
    sfreq: float
    eeg_uv: np.ndarray  # channels x samples; microvolts
    events: Events
    channel_names: tuple[str, ...] = ()
    reader: str = "memory"

    def __post_init__(self):
        if not all(s.strip() for s in (self.source, self.subject, self.record_id)):
            raise ValueError("Recording identifiers cannot be empty")
        if not isfinite(self.sfreq) or self.sfreq <= 0:
            raise ValueError("Invalid sampling rate")
        eeg = self.eeg_uv
        if (
            not isinstance(eeg, np.ndarray)
            or eeg.ndim != 2
            or not eeg.size
            or eeg.dtype.kind not in "fiu"
        ):
            raise ValueError("Expected a nonempty finite channels x samples EEG matrix")
        # The manifest, spectral features and raw models must see identical values.
        with np.errstate(over="ignore"):
            signal = np.asarray(eeg, dtype=np.float32, order="C")
        if not np.isfinite(signal).all():
            raise ValueError("Expected finite float32 EEG samples")
        object.__setattr__(self, "eeg_uv", signal)
        names = self.channel_names
        if names and (
            len(names) != eeg.shape[0]
            or len(set(names)) != len(names)
            or not all(name.strip() for name in names)
        ):
            raise ValueError("Expected one unique name per channel")
        _validate_events(self.events, self.duration)

    @property
    def duration(self) -> float:
        return self.eeg_uv.shape[1] / self.sfreq


def canonical_subject(case: str) -> str:
    # CHB-MIT chb01 and chb21 are repeat recordings of the same participant.
    case = case.strip().casefold()
    return "chb01" if case == "chb21" else case


def check_chb_identity(name: str, subject: str) -> None:
    if not _FILE.fullmatch(name) or canonical_subject(name[:5]) != canonical_subject(
        subject
    ):
        raise ValueError("CHB-MIT filename and subject disagree")


def parse_chb_summary(text: str, case: str | None = None) -> dict[str, Events]:
    """Parse event offsets in seconds. A missing entry never means no seizure."""
    result: dict[str, Events] = {}
    blocks = re.split(r"(?im)^[ \t]*File Name:[ \t]*", text)[1:]
    for block in blocks:
        name, _, body = block.partition("\n")
        name = name.strip()
        if case is None:
            case = name[:5]
        if not _FILE.fullmatch(name) or name[:5] != case:
            raise ValueError("Unexpected filename or case in CHB-MIT summary")
        if name in result:
            raise ValueError(f"Duplicate recording: {name}")

        # The ordinal on the last end in chb09_08 repeats 1. Pair by line
        # order and validate both chronological order and the declared count.
        count = None
        times: list[float] = []
        for raw_line in body.splitlines():
            line = raw_line.strip()
            if line.lower().startswith("number of seizures"):
                match = re.fullmatch(
                    r"Number of Seizures in File:\s*([0-9]+)", line, re.I
                )
                if count is not None or not match:
                    raise ValueError(f"Invalid seizure count: {name}")
                count = int(match[1])
            elif line.lower().startswith("seizure"):
                boundary = _BOUNDARY.fullmatch(line)
                expected = "end" if len(times) % 2 else "start"
                if count is None or not boundary or boundary[1].lower() != expected:
                    raise ValueError(f"Malformed event intervals: {name}")
                times.append(float(boundary[2]))
        if count is None or len(times) != 2 * count:
            raise ValueError(f"Missing or inconsistent seizure count: {name}")
        events = tuple(zip(times[::2], times[1::2]))
        _validate_events(events, float("inf"))
        result[name] = events
    if not result:
        raise ValueError("No annotated files in summary")
    return result


def discover_chbmit(root: Path, *, verify_file: Callable[[Path], None] | None = None):
    """Only use EDFs listed in the matching case's own summary."""
    root = root.resolve()
    found = False
    for case_dir in sorted(root.glob("chb[0-9][0-9]")):
        summary = case_dir / f"{case_dir.name}-summary.txt"
        files = sorted(case_dir.glob("*.edf"))
        if not files:
            continue
        if (
            case_dir.is_symlink()
            or case_dir.resolve() != case_dir
            or summary.is_symlink()
        ):
            raise ValueError("Linked CHB-MIT case or summary")
        if not summary.is_file():
            raise FileNotFoundError(summary)
        if summary.stat().st_size > MAX_SUMMARY_BYTES:
            raise ValueError("Unexpected CHB-MIT summary size")
        if verify_file is not None:
            verify_file(summary)
        annotations = parse_chb_summary(
            summary.read_text(encoding="utf-8"), case_dir.name
        )
        for path in files:
            if path.is_symlink() or not path.is_file() or path.name not in annotations:
                raise ValueError("Unexpected EDF or missing annotations")
            if verify_file is not None:
                verify_file(path)
            found = True
            yield path, canonical_subject(case_dir.name), annotations[path.name]
    if not found:
        raise FileNotFoundError(f"No CHB-MIT EDF recordings under {root}")


# Include referential channels in chb12 and chb15. Whitelisting electrode
# positions excludes dummy, ECG, VNS and auxiliary pairs such as LOC-ROC.
_POSITION = r"(?:FP|FT|FC|CP|[FCTPO])(?:[1-9]|10|Z)"
_EEG = re.compile(rf"({_POSITION})(?:-({_POSITION}|CS2|REF))?")


@dataclass(frozen=True)
class _Layout:
    picks: list[int]
    names: tuple[str, ...]
    count: int
    samples: int
    n_times: int
    gains: list[float]
    offsets: list[float]


def _inspect_edf(path: Path) -> _Layout:
    """Check CHB-MIT EDF layout before MNE can resample or recover a truncated file.

    The EDF header stores fields in groups across all signals, in the order
    defined by https://www.edfplus.info/specs/edf.html .
    """
    with path.open("rb") as stream:
        header = stream.read(256)
        if len(header) != 256 or header[:8].strip() != b"0":
            raise ValueError("Invalid EDF header")
        count = int(header[252:256])
        records = int(header[236:244])
        seconds = float(header[244:252])
        if (
            not 4 <= count <= 64
            or int(header[184:192]) != 256 * (1 + count)
            or records <= 0
            or not 0 < seconds * records <= 5 * 3600
            or header[192:236].startswith(b"EDF+D")
        ):
            raise ValueError("Invalid or unsupported CHB-MIT EDF layout")
        fields = stream.read(256 * count)
    if len(fields) != 256 * count:
        raise ValueError("Truncated EDF header")

    def field(offset: int, index: int, width: int = 8) -> bytes:
        start = offset * count + index * width
        return fields[start : start + width].strip()

    gains = []
    offsets = []
    picks = []
    names = []
    seen = set()
    samples = int(field(216, 0))
    if (
        samples <= 0
        or samples != seconds * 256
        or any(int(field(216, i)) != samples for i in range(count))
    ):
        raise ValueError("CHB-MIT requires 256 Hz on all signals")
    n_times = samples * records
    if path.stat().st_size != 256 * (1 + count) + 2 * n_times * count:
        raise ValueError("EDF payload length disagrees with header")
    for i in range(count):
        name = field(0, i, 16).decode("ascii").upper()
        match = _EEG.fullmatch(name)
        if not match:
            continue
        pair = frozenset(match.groups())
        if pair in seen or match[1] == match[2]:
            continue
        scale = {b"uV": 1.0, b"\xb5V": 1.0, b"mV": 1000.0, b"V": 1e6}.get(field(96, i))
        if scale is None:
            raise ValueError("Unknown EDF EEG voltage unit")
        low, high = float(field(104, i)), float(field(112, i))
        if (
            not isfinite(low)
            or not isfinite(high)
            or low == high
            or not -32768 <= int(field(120, i)) < int(field(128, i)) <= 32767
        ):
            raise ValueError("Invalid EDF calibration")
        dmin, dmax = int(field(120, i)), int(field(128, i))
        gain = scale * (high - low) / (dmax - dmin)
        gains.append(gain)
        offsets.append(scale * low - gain * dmin)
        seen.add(pair)
        picks.append(i)
        names.append(name)
    if len(picks) < 4:
        raise ValueError("Too few recognizable EEG channels")
    return _Layout(picks, tuple(names), count, samples, n_times, gains, offsets)


def _read_numpy(path: Path, layout: _Layout) -> np.ndarray:
    """Decode equal-rate signed 16-bit CHB-MIT EDF in bounded blocks."""
    data = np.empty((len(layout.picks), layout.n_times), dtype=np.float32)
    gains = np.asarray(layout.gains)[:, None]
    offsets = np.asarray(layout.offsets)[:, None]
    step = max(1, 60 * 256 // layout.samples) * layout.samples
    with path.open("rb") as stream:
        stream.seek(256 * (1 + layout.count))
        for start in range(0, layout.n_times, step):
            width = min(step, layout.n_times - start)
            raw = np.fromfile(stream, dtype="<i2", count=width * layout.count)
            if raw.size != width * layout.count:
                raise ValueError("Truncated EDF data record")
            frames = raw.reshape(-1, layout.count, layout.samples)
            selected = (
                frames[:, layout.picks, :]
                .transpose(1, 0, 2)
                .reshape(len(layout.picks), width)
            )
            data[:, start : start + width] = selected * gains + offsets
    return data


def load_chbmit(
    path: Path, subject: str, events: Events, *, reader: str = "mne"
) -> Recording:
    check_chb_identity(path.name, subject)
    layout = _inspect_edf(path)
    _validate_events(events, layout.n_times / 256)
    if reader == "numpy":
        eeg = _read_numpy(path, layout)
    elif reader == "mne":
        eeg = _read_mne(path, layout)
    else:
        raise ValueError("Unknown EDF reader")
    return Recording(
        CHB_SOURCE,
        canonical_subject(subject),
        path.name,
        256,
        eeg,
        events,
        layout.names,
        reader,
    )


def _read_mne(path: Path, layout: _Layout) -> np.ndarray:
    picks, n_times = layout.picks, layout.n_times
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError('Install EDF support: pip install -e ".[edf]"') from exc

    raw = mne.io.read_raw_edf(str(path), preload=False, verbose="ERROR")
    try:
        if (
            raw.info["sfreq"] != 256
            or raw.n_times != n_times
            or len(raw.ch_names) != layout.count
        ):
            raise ValueError("MNE and CHB-MIT EDF header disagree")
        eeg = np.empty((len(picks), n_times), dtype=np.float32)
        block = 256 * 60
        for start in range(0, n_times, block):
            stop = min(start + block, n_times)
            eeg[:, start:stop] = raw.get_data(
                picks=picks, start=start, stop=stop, units="uV"
            )
    finally:
        raw.close()
    return eeg


def synthetic_recordings(seed: int = 42, subjects: int = 10):
    """Artificial waveforms for pipeline verification only, NOT physiological models."""
    rng = np.random.default_rng(seed)
    fs = 128
    t = np.arange(fs * 120) / fs
    for i in range(subjects):
        channels = 6
        eeg = rng.normal(0, 14, (channels, len(t)))
        for ch in range(channels):
            eeg[ch] += rng.uniform(3, 14) * np.sin(
                2 * np.pi * rng.uniform(7, 12) * t + rng.uniform(0, 6)
            )
        events = ((float(22 + i % 4), float(32 + i % 4)), (75.0, 84.0))
        for a, b in events:
            mask = (t >= a) & (t < b)
            f = rng.uniform(2.5, 4.5)
            wave = np.sin(2 * np.pi * f * t[mask]) + 0.25 * np.sin(
                4 * np.pi * f * t[mask]
            )
            eeg[:, mask] += rng.uniform(22, 65, (channels, 1)) * wave
        # A short movement-like artifact is deliberately not an event.
        mask = (t >= 54) & (t < 57)
        eeg[0, mask] += 110 * np.sin(2 * np.pi * 1.1 * t[mask])
        yield Recording(
            "SYNTHETIC_ENGINEERING_ONLY",
            f"synthetic-{i:02}",
            f"sim-{i:02}",
            fs,
            eeg.astype(np.float32),
            events,
            tuple(f"sim-{n}" for n in range(channels)),
        )
