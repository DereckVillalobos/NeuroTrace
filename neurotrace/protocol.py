"""Patient-level partitions and a reproducible inventory without raw signals."""

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from .data import CHB_SOURCE, Events, Recording, canonical_subject, check_chb_identity
from .windowing import WindowDataset, window_layout

ROLES = ("train", "validation", "test")


@dataclass(frozen=True)
class RecordInfo:
    reader: str
    source: str
    subject: str
    record_id: str
    sfreq: float
    samples: int
    channels: tuple[str, ...]
    events: Events
    signal_sha256: str
    windows: int
    positive_windows: int
    discarded_samples: int


def describe(rec: Recording, window_sec: float) -> RecordInfo:
    if rec.source == CHB_SOURCE:
        check_chb_identity(rec.record_id, rec.subject)
        if rec.sfreq != 256:
            raise ValueError("CHB-MIT requires 256 Hz")
    width, labels, _ = window_layout(rec, window_sec)
    # Canonical float32, channel-major, little endian. Hash a channel at a time.
    digest = hashlib.sha256()
    for channel in rec.eeg_uv:
        digest.update(np.ascontiguousarray(channel, dtype="<f4").tobytes())
    return RecordInfo(
        rec.reader,
        rec.source,
        canonical_subject(rec.subject),
        rec.record_id,
        float(rec.sfreq),
        rec.eeg_uv.shape[1],
        rec.channel_names,
        tuple((float(a), float(b)) for a, b in rec.events),
        digest.hexdigest(),
        len(labels),
        int(labels.sum()),
        rec.eeg_uv.shape[1] % width,
    )


def _check_cohort(rows: Sequence[RecordInfo]) -> list[str]:
    if not rows or len({r.source for r in rows}) != 1:
        raise ValueError("Require recordings from exactly one source")
    if len({r.reader for r in rows}) != 1:
        raise ValueError("Require a single reader per cohort")
    if len({r.record_id.strip().casefold() for r in rows}) != len(rows):
        raise ValueError("Duplicate recording ID")
    if len({r.signal_sha256 for r in rows}) != len(rows):
        raise ValueError("Duplicate EEG signal, including possible cross-patient copy")
    return sorted({r.subject for r in rows})


def _assign(subjects: list[str], seed: int) -> dict[str, str]:
    if len(subjects) < 4:
        raise ValueError("At least four distinct subjects are required")
    # Each held-out role gets about 20% of people, independent of record counts.
    size = max(1, round(len(subjects) / 5))
    order = np.random.Generator(np.random.PCG64(seed)).permutation(len(subjects))
    return {
        subjects[i]: "test" if j < size else "validation" if j < 2 * size else "train"
        for j, i in enumerate(order)
    }


def partition(
    records: Sequence[Recording], seed: int = 42, window_sec: float = 4.0
) -> dict[str, list[int]]:
    """Return indices for three roles. Each canonical patient gets one role."""
    rows = [describe(r, window_sec) for r in records]
    roles = _assign(_check_cohort(rows), seed)
    return {
        role: [i for i, r in enumerate(rows) if roles[r.subject] == role]
        for role in ROLES
    }


def raw_datasets(
    records: Sequence[Recording],
    seed: int = 42,
    window_sec: float = 4.0,
    *,
    expected_manifest: Path | None = None,
) -> dict[str, WindowDataset]:
    """Build compatible, separated in-memory datasets for future raw EEG models."""
    records = sorted(records, key=lambda r: r.record_id)
    rows = [describe(r, window_sec) for r in records]
    inventory = manifest(rows, seed, window_sec, require_split=True)
    if expected_manifest is not None:
        verify_manifest(inventory, expected_manifest)
    if len({(r.sfreq, r.channel_names) for r in records}) != 1:
        raise ValueError("All partitions require the same rate and ordered montage")
    return {
        role: WindowDataset(
            (
                rec
                for rec, entry in zip(records, inventory["records"], strict=True)
                if entry["role"] == role
            ),
            window_sec,
        )
        for role in ROLES
    }


def manifest(
    rows: Sequence[RecordInfo], seed: int, window_sec: float, *, require_split: bool
) -> dict:
    subjects = _check_cohort(rows)
    roles = _assign(subjects, seed) if require_split or len(subjects) >= 4 else {}
    entries = []
    for r in sorted(rows, key=lambda r: r.record_id):
        item = asdict(r)
        item.update(
            role=roles.get(r.subject),
            event_count=len(r.events),
            events=[list(pair) for pair in r.events],
            channels=list(r.channels),
        )
        entries.append(item)
    return {
        "schema_version": "0.2",
        "source": rows[0].source,
        "subjects": len(subjects),
        "seed": seed,
        "window_seconds": window_sec,
        "split_rule": "sorted canonical subjects, PCG64, test then validation, max(1, round(N/5)) each"
        if roles
        else None,
        "signal_unit": "uV",
        "records": entries,
    }


def audit(
    records: Iterable[Recording], seed: int = 42, window_sec: float = 4.0
) -> dict:
    return manifest(
        [describe(r, window_sec) for r in records],
        seed,
        window_sec,
        require_split=False,
    )


def verify_manifest(current: dict, path: Path) -> None:
    if json.loads(path.read_text(encoding="utf-8")) != current:
        raise ValueError(
            "Manifest mismatch in inputs, annotations, windowing or subject assignment"
        )


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
