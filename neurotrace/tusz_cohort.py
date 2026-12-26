"""Local inventory, recording timelines, and private manifests for TUSZ v2.0.6."""

from __future__ import annotations

import json
import os
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from . import __version__
from .tusz import (
    Annotation,
    EDFInfo,
    Event,
    SEIZURE_LABELS,
    TUSZDependencyError,
    inspect_edf,
    merge_events,
    read_annotations,
    read_eeg,
)

SPLITS = ("train", "dev", "eval")
SUFFIXES = (".edf", ".csv", ".csv_bi")
# TUSZ has used patient/session/token names as well as numbered recordings.
RECORD_NAME = re.compile(
    r"(?P<patient>[a-z0-9]+)_(?:s(?P<session>\d+)_t\d+|\d+)", re.ASCII
)
SESSION_DIR = re.compile(r"s(\d+)(?:_\d{4}(?:_\d{2}_\d{2})?)?", re.ASCII)


class CohortError(ValueError):
    """The local inventory is unsafe or incomplete for using the cohort."""


@dataclass(frozen=True, repr=False)
class TuszRecording:
    path: Path
    split: str
    patient: str
    id: str
    info: EDFInfo
    events: tuple[Event, ...]
    annotation_source: str
    rows: tuple[tuple[str, str, int], ...]
    bytes: int
    annotation_coverage_disagrees: bool = False
    source_seconds: tuple[tuple[str, str, float], ...] = ()
    channel_background: tuple[Event, ...] = ()
    source_disagreements: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True, repr=False)
class CatalogEntry:
    id: str
    patient: str
    split: str
    files: tuple[Path, ...]

    def sidecar(self, suffix: str) -> Path | None:
        return next((p for p in self.files if p.suffix.lower() == suffix), None)

    @property
    def has_annotations(self) -> bool:
        return self.sidecar(".csv") is not None or self.sidecar(".csv_bi") is not None


@dataclass(repr=False)
class CohortAudit:
    entries: tuple[CatalogEntry, ...]
    recordings: tuple[TuszRecording, ...]
    issues: Counter[str]
    leakage_patients: int | None
    decoded: bool

    @property
    def ok(self) -> bool:
        return not self.issues and not self.leakage_patients


def _identify(relative: Path) -> tuple[str, str]:
    match = RECORD_NAME.fullmatch(relative.stem.lower())
    parents = tuple(part.lower() for part in relative.parts[1:-1])
    if match is None or parents.count(match["patient"]) != 1:
        raise CohortError("Invalid patient layout")
    if match["session"] is not None:
        sessions = [m[1] for part in parents if (m := SESSION_DIR.fullmatch(part))]
        if sessions != [match["session"]]:
            raise CohortError("Invalid session layout")
    return match["patient"], relative.parts[0]


def _walk_error(error: OSError) -> None:
    raise error


def _catalog(root: Path, issues: Counter[str]) -> tuple[CatalogEntry, ...]:
    base = root / "edf" if (root / "edf").exists() else root
    if base.is_symlink() or not base.is_dir():
        raise CohortError("Invalid dataset directory")
    entries = []
    stems = set()
    for split in SPLITS:
        directory = base / split
        if directory.is_symlink():
            issues["symlinks"] += 1
            continue
        grouped: dict[Path, dict[str, Path]] = defaultdict(dict)
        if not directory.is_dir():
            continue
        for folder, dirs, names in os.walk(directory, onerror=_walk_error):
            current = Path(folder)
            original = len(dirs)
            dirs[:] = sorted(d for d in dirs if not (current / d).is_symlink())
            if original != len(dirs):
                issues["symlinks"] += original - len(dirs)
            for name in sorted(names):
                path = current / name
                suffix = path.suffix.lower()
                if suffix not in SUFFIXES:
                    continue
                if path.is_symlink() or not path.is_file():
                    issues["unsafe_files"] += 1
                    continue
                key = path.relative_to(base).with_suffix("")
                if suffix in grouped[key]:
                    issues["duplicate_sidecars"] += 1
                    continue
                grouped[key][suffix] = path
        for key, files in sorted(grouped.items()):
            try:
                patient, role = _identify(key.with_suffix(".edf"))
            except CohortError:
                issues["invalid_layout"] += 1
                continue
            # Detect a repeated logical recording even if the path/montage differs.
            stem = key.name.lower()
            if stem in stems:
                issues["duplicate_recordings"] += 1
            stems.add(stem)
            entries.append(
                CatalogEntry(key.as_posix(), patient, role, tuple(files.values()))
            )
    if not any(entry.has_annotations for entry in entries):
        issues["empty_catalog"] += 1
    return tuple(entries)


def _patient_overlap(entries: Iterable[CatalogEntry]) -> int:
    splits: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        splits[entry.patient].add(entry.split)
    return sum(len(roles) > 1 for roles in splits.values())


def discover_tusz(root: Path) -> tuple[CatalogEntry, ...]:
    """Validate local catalog identities without opening EDFs or annotation files."""
    issues: Counter[str] = Counter()
    entries = _catalog(root, issues)
    if issues or _patient_overlap(entries):
        raise CohortError("Invalid catalog layout or patient overlap")
    return entries


def _subtract(events: Iterable[Event], masks: Iterable[Event]) -> list[Event]:
    """Take the difference of half-open intervals while preserving event labels."""
    ordered = sorted(masks, key=lambda event: event.start)
    output = []
    for event in events:
        start = event.start
        for mask in ordered:
            if mask.stop <= start:
                continue
            if mask.start >= event.stop:
                break
            if mask.start > start:
                output.append(Event(start, mask.start, event.label))
            start = max(start, mask.stop)
            if start >= event.stop:
                break
        if start < event.stop:
            output.append(Event(start, event.stop, event.label))
    return output


def _timeline(
    csv: tuple[Annotation, ...], binary: tuple[Annotation, ...]
) -> tuple[Event, ...]:
    # Channel-local background can coexist with a seizure elsewhere.
    rows = [row for row in (*csv, *binary) if row.label != "bckg"]
    typed = merge_events(row for row in rows if row.label != "seiz")
    generic = merge_events(row for row in rows if row.label == "seiz")
    typed_seizures = [event for event in typed if event.label in SEIZURE_LABELS]
    ictal = [*typed, *_subtract(generic, typed_seizures)]
    background = merge_events(row for row in binary if row.label == "bckg")
    return tuple(
        sorted(
            (*ictal, *_subtract(background, ictal)),
            key=lambda event: (event.start, event.stop, event.label),
        )
    )


def _coverage_disagrees(
    csv: tuple[Annotation, ...], binary: tuple[Annotation, ...]
) -> bool:
    if not csv or not binary:
        return False
    by_channel = merge_events(row for row in csv if row.label != "bckg")
    term = merge_events(row for row in binary if row.label != "bckg")
    differences = (*_subtract(by_channel, term), *_subtract(term, by_channel))
    return any(item.stop - item.start > 0.001 for item in differences)


def _read_record(entry: CatalogEntry, *, decode: bool) -> TuszRecording:
    path = entry.sidecar(".edf")
    csv_path = entry.sidecar(".csv")
    bi_path = entry.sidecar(".csv_bi")
    assert path is not None and (csv_path is not None or bi_path is not None)
    info = read_eeg(path).info if decode else inspect_edf(path)
    csv = read_annotations(csv_path, duration=info.duration) if csv_path else ()
    binary = read_annotations(bi_path, duration=info.duration) if bi_path else ()
    rows = tuple(
        (fmt, label, count)
        for fmt, annotations in (("csv", csv), ("csv_bi", binary))
        for label, count in sorted(Counter(row.label for row in annotations).items())
    )
    durations: dict[tuple[str, str], float] = defaultdict(float)
    for fmt, source_rows in (("csv", csv), ("csv_bi", binary)):
        for event in merge_events(source_rows):
            durations[fmt, event.label] += event.stop - event.start
    source_disagreements: tuple[tuple[str, float], ...] = ()
    if csv and binary:

        def seizure_union(rows: tuple[Annotation, ...]) -> tuple[Event, ...]:
            return merge_events(
                replace(row, label="seiz")
                for row in rows
                if row.label in SEIZURE_LABELS
            )

        csv_ictal, term_ictal = seizure_union(csv), seizure_union(binary)
        term_background = merge_events(row for row in binary if row.label == "bckg")
        csv_only = _subtract(csv_ictal, term_ictal)
        term_only = _subtract(term_ictal, csv_ictal)
        source_disagreements = (
            ("csv_ictal_outside_term_ictal", sum(e.stop - e.start for e in csv_only)),
            ("term_ictal_outside_csv_ictal", sum(e.stop - e.start for e in term_only)),
            (
                "csv_ictal_during_term_background",
                sum(
                    e.stop - e.start
                    for e in _subtract(csv_ictal, _subtract(csv_ictal, term_background))
                ),
            ),
        )
    return TuszRecording(
        path,
        entry.split,
        entry.patient,
        entry.id,
        info,
        _timeline(csv, binary),
        "csv+csv_bi" if csv_path and bi_path else ("csv" if csv_path else "csv_bi"),
        rows,
        path.stat().st_size,
        _coverage_disagrees(csv, binary),
        tuple(
            (fmt, label, seconds) for (fmt, label), seconds in sorted(durations.items())
        ),
        merge_events(row for row in csv if row.label == "bckg"),
        source_disagreements,
    )


def audit_tusz(
    root: Path, *, decode: bool = False, splits: tuple[str, ...] = SPLITS
) -> CohortAudit:
    """Check identities across all splits and open recordings only in the requested splits."""
    if not splits or not set(splits) <= set(SPLITS):
        raise CohortError("Invalid audit splits")
    issues: Counter[str] = Counter()
    entries = _catalog(root, issues)
    recordings = []
    for entry in entries:
        if not entry.sidecar(".edf"):
            continue  # A partial mirror may intentionally contain annotation-only entries.
        if not entry.has_annotations:
            issues["missing_annotations"] += 1
            continue
        if entry.split not in splits:
            continue
        try:
            recordings.append(_read_record(entry, decode=decode))
        except TUSZDependencyError:
            raise
        except (OSError, ValueError, RuntimeError):
            issues["invalid_recordings"] += 1
    if not recordings:
        issues["no_valid_edf"] += 1
    leakage: int | None = _patient_overlap(entries)
    catalog_splits = {entry.split for entry in entries if entry.has_annotations}
    if leakage == 0 and (issues or catalog_splits != set(SPLITS)):
        leakage = None
    return CohortAudit(entries, tuple(recordings), issues, leakage, decode)


def _class_summary(records: list[TuszRecording], min_patients: int) -> dict[str, Any]:
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    patients: dict[str, set[str]] = defaultdict(set)
    seconds: dict[str, float] = defaultdict(float)
    source_seconds: dict[str, dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    for record in records:
        labels: set[str] = set()
        for fmt, label, number in record.rows:
            counts[label][f"{fmt}_rows"] += number
            labels.add(label)
        for fmt, label, duration in record.source_seconds:
            source_seconds[label][fmt] += duration
        for event in record.events:
            counts[event.label]["timeline_intervals"] += 1
            seconds[event.label] += event.stop - event.start
            labels.add(event.label)
        for label in labels:
            counts[label]["recordings"] += 1
            patients[label].add(record.patient)
    return {
        label: {
            "patients": len(patients[label]),
            **count,
            **{
                f"{fmt}_seconds": round(value, 6)
                for fmt, value in source_seconds[label].items()
            },
            "timeline_seconds": round(seconds[label], 6),
            "timeline_minutes": round(seconds[label] / 60, 2),
        }
        for label, count in sorted(counts.items())
        if len(patients[label]) >= min_patients
    }


def aggregate_summary(result: CohortAudit, *, min_patients: int = 5) -> dict[str, Any]:
    """Use a fixed schema with no file paths, identifiers, timings or digests."""
    if min_patients < 1:
        raise ValueError("Minimum patient count must be positive")
    catalog = [entry for entry in result.entries if entry.has_annotations]
    available = [entry for entry in result.entries if entry.sidecar(".edf")]
    splits: dict[str, Any] = {}
    for split in SPLITS:
        entries = [entry for entry in catalog if entry.split == split]
        edfs = [entry for entry in available if entry.split == split]
        records = [record for record in result.recordings if record.split == split]
        catalog_patients = len({entry.patient for entry in entries})
        edf_patients = len({entry.patient for entry in edfs})
        record_patients = len({record.patient for record in records})
        divergent = [
            record for record in records if record.annotation_coverage_disagrees
        ]
        divergent_patients = len({record.patient for record in divergent})
        splits[split] = {
            "catalog": (
                {
                    "patients": catalog_patients,
                    "entries": len(entries),
                }
                if catalog_patients >= min_patients
                else None
            ),
            "edf_available": (
                {"patients": edf_patients, "recordings": len(edfs)}
                if min_patients == 1 or edf_patients >= min_patients
                else None
            ),
            "validated": (
                {
                    "patients": record_patients,
                    "recordings": len(records),
                    "signal_bytes": sum(record.bytes for record in records),
                    "hours": round(
                        sum(record.info.duration for record in records) / 3600, 2
                    ),
                }
                if record_patients >= min_patients
                else None
            ),
            "classes": _class_summary(records, min_patients),
            "annotation_coverage_disagreement": (
                {"patients": divergent_patients, "recordings": len(divergent)}
                if divergent_patients >= min_patients
                else None
            ),
        }
    summary = {
        "corpus_version": "2.0.6",
        "validation": "decoded" if result.decoded else "headers_and_annotations",
        "status": "ok" if result.ok else "failed",
        "issues": dict(sorted(result.issues.items())),
        "patient_split_overlap": (
            bool(result.leakage_patients)
            if result.leakage_patients is not None
            else None
        ),
        "minimum_patients_per_cell": min_patients,
        "splits": splits,
    }
    if min_patients == 1:
        # Totals can reveal suppressed split counts by subtraction.
        summary["inventory"] = {
            "annotation_entries": len(catalog),
            "annotation_only_entries": sum(
                not entry.sidecar(".edf") for entry in catalog
            ),
            "edf_available": len(available),
            "edf_validated": len(result.recordings),
        }
    return summary


def private_manifest(result: CohortAudit) -> dict[str, Any]:
    """Freeze identities, layout, timeline policy, and exact local bytes."""
    if not result.ok:
        raise CohortError("Cannot freeze an invalid cohort")
    seen_edfs = set()
    records = {record.id: record for record in result.recordings}
    items = []
    for entry in result.entries:
        files = {}
        for path in entry.files:
            with path.open("rb") as stream:
                hasher = sha256()
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    hasher.update(block)
                digest = hasher.hexdigest()
            suffix = path.suffix.lower()
            if suffix == ".edf":
                if digest in seen_edfs:
                    raise CohortError("Duplicate EDF contents")
                seen_edfs.add(digest)
            files[suffix] = digest
        record = records.get(entry.id)
        items.append(
            {
                "id": entry.id,
                "patient": entry.patient,
                "split": entry.split,
                "files": files,
                "edf": asdict(record.info) if record else None,
                "annotation_source": record.annotation_source if record else None,
                "annotation_coverage_disagrees": (
                    record.annotation_coverage_disagrees if record else None
                ),
                "events": [asdict(event) for event in record.events]
                if record
                else None,
            }
        )
    try:
        mne_version = version("mne")
    except PackageNotFoundError:
        mne_version = None
    return {
        "schema": 1,
        "corpus_version": "2.0.6",
        "neurotrace_version": __version__,
        "mne_version": mne_version,
        "timeline_policy": "typed-union-with-binary-background-v2",
        "entries": items,
    }


def _manifest_bytes(manifest: dict[str, Any]) -> bytes:
    return (
        json.dumps(manifest, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def write_private_manifest(result: CohortAudit, destination: Path) -> None:
    """Write exclusively as owner-readable/writable. Keep this artifact local."""
    write_private_bytes(destination, _manifest_bytes(private_manifest(result)))


def write_private_bytes(destination: Path, payload: bytes) -> None:
    """Create a local owner-only artifact without replacing an existing file."""
    with NamedTemporaryFile(dir=destination.parent) as stream:
        stream.write(payload)
        stream.flush()
        os.link(stream.name, destination)


def verify_private_manifest(result: CohortAudit, expected: Path) -> None:
    reference = json.loads(expected.read_text(encoding="utf-8"))
    current = json.loads(_manifest_bytes(private_manifest(result)))
    if current != reference:
        raise CohortError("Private manifest mismatch")
