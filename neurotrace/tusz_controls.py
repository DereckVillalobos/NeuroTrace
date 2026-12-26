"""Offline selection and transfer estimates for private TUSZ control records."""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import ceil, floor, isclose, isfinite
from pathlib import Path, PurePosixPath
from random import Random
from typing import Any, Literal

from .tusz import Annotation, SEIZURE_LABELS, TUSZError, read_annotation_file
from .tusz_cohort import CatalogEntry, _timeline, discover_tusz, write_private_bytes

_CONTROL_SPLITS = ("train", "dev")
_OTHER = SEIZURE_LABELS - {"absz", "seiz", "gnsz", "fnsz"}
_SAFE_PART = re.compile(r"[A-Za-z0-9_-]+")
_MONTAGE = re.compile(r"\d+_tcp_[a-z0-9_]+")
ControlKind = Literal["background", "other_seizure"]


@dataclass(frozen=True)
class ControlConfig:
    train_background: int = 8
    train_other: int = 8
    dev_background: int = 4
    dev_other: int = 4
    seed: int = 42
    window_seconds: float = 4.0
    estimated_bytes_per_second: int = 65536

    def __post_init__(self) -> None:
        quotas = tuple(self.quotas.values())
        if any(type(n) is not int or n < 0 for n in quotas) or not sum(quotas):
            raise ValueError(
                "Control quotas must be nonnegative, with at least one requested"
            )
        if (
            not isfinite(self.window_seconds)
            or self.window_seconds <= 0
            or type(self.estimated_bytes_per_second) is not int
            or self.estimated_bytes_per_second <= 0
        ):
            raise ValueError("Invalid control window or estimated byte rate")

    @property
    def quotas(self) -> dict[tuple[str, str], int]:
        return {
            ("train", "background"): self.train_background,
            ("train", "other_seizure"): self.train_other,
            ("dev", "background"): self.dev_background,
            ("dev", "other_seizure"): self.dev_other,
        }


@dataclass(frozen=True, repr=False)
class Control:
    entry: CatalogEntry
    kind: ControlKind
    relative_edf: str
    montage: str
    seconds: float
    size_bytes: int
    size_source: str
    annotation_sha256: tuple[tuple[str, str], ...]


@dataclass(frozen=True, repr=False)
class ControlPlan:
    config: ControlConfig
    controls: tuple[Control, ...]
    screened: int
    invalid_annotations: int
    incompatible_paths: int
    prior_plan_digests: tuple[str, ...] = ()

    def summary(self) -> dict[str, Any]:
        split_kind: Counter[tuple[str, str]] = Counter(
            (item.entry.split, item.kind) for item in self.controls
        )
        total = sum(item.size_bytes for item in self.controls)
        estimated = sum(item.size_source == "heuristic" for item in self.controls)
        return {
            "screened_annotations": self.screened,
            "invalid_annotations": self.invalid_annotations,
            "incompatible_paths": self.incompatible_paths,
            "selected": len(self.controls),
            "known_size_files": len(self.controls) - estimated,
            "estimated_size_files": estimated,
            "distinct_montages": len({item.montage for item in self.controls}),
            "prior_rounds": len(self.prior_plan_digests),
            "transfer_size_bytes": total,
            "transfer_size_mib": round(total / 1024**2, 2),
            "splits": {
                split: {
                    kind: {
                        "requested": wanted,
                        "selected": split_kind[split, kind],
                        "shortfall": wanted - split_kind[split, kind],
                    }
                    for (role, kind), wanted in self.config.quotas.items()
                    if role == split
                }
                for split in _CONTROL_SPLITS
            },
        }


def _annotation_pair(
    entry: CatalogEntry,
) -> tuple[tuple[Annotation, ...], tuple[Annotation, ...], float | None]:
    csv_path, bi_path = entry.sidecar(".csv"), entry.sidecar(".csv_bi")
    csv, csv_duration = read_annotation_file(csv_path) if csv_path else ((), None)
    binary, bi_duration = read_annotation_file(bi_path) if bi_path else ((), None)
    duration = bi_duration if bi_duration is not None else csv_duration
    if (
        csv_duration is not None
        and bi_duration is not None
        and not isclose(csv_duration, bi_duration, rel_tol=0, abs_tol=0.001)
    ):
        raise TUSZError("Annotation source durations disagree")
    if duration is not None and any(
        row.stop > duration + 0.001 for row in (*csv, *binary)
    ):
        raise TUSZError("Annotation exceeds declared duration")
    return csv, binary, duration


def _eligible(
    csv: tuple[Annotation, ...],
    binary: tuple[Annotation, ...],
    duration: float | None,
    window_seconds: float,
) -> ControlKind | None:
    labels = {row.label for row in (*csv, *binary)}
    if labels == {"bckg"}:
        background = sorted(binary, key=lambda row: row.start)
        stop = 0.0
        for row in background:
            if row.start > stop + 1e-8:
                return None
            stop = max(stop, row.stop)
        if (
            duration is not None
            and stop + 0.001 >= duration
            and min(stop, duration) + 1e-8 >= window_seconds
        ):
            return "background"
        return None
    if not labels & _OTHER or labels - (_OTHER | {"seiz", "bckg"}):
        return None
    timeline = _timeline(csv, binary)
    ictal = [item for item in timeline if item.label != "bckg"]
    if any(
        item.label == "seiz" or (index and ictal[index - 1].stop > item.start)
        for index, item in enumerate(ictal)
    ):
        return None
    if any(
        floor((item.stop + 1e-8) / window_seconds)
        > ceil((item.start - 1e-8) / window_seconds)
        for item in ictal
    ):
        return "other_seizure"
    return None


def _load_sizes(path: Path | None) -> dict[str, int]:
    if path is None:
        return {}
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, dict) or any(
        type(size) is not int or size <= 0 for size in entries.values()
    ):
        raise ValueError(
            "Expected a JSON mapping from relative EDF paths to positive byte sizes"
        )
    return entries


def select_controls(
    root: Path,
    config: ControlConfig = ControlConfig(),
    *,
    size_inventory: Path | None = None,
    prior_plans: tuple[Path, ...] = (),
) -> ControlPlan:
    """Screen train and dev sidecars locally, then diversify patients and montages."""
    sizes = _load_sizes(size_inventory)
    rng = Random(config.seed)
    excluded_patients: set[str] = set()
    entries = discover_tusz(root)
    by_path = {
        entry.id + ".edf": entry for entry in entries if entry.split in _CONTROL_SPLITS
    }
    montage_count: Counter[tuple[str, str]] = Counter()
    duration_count: Counter[tuple[str, int]] = Counter()
    prior_digests = set()
    for prior_path in prior_plans:
        payload = prior_path.read_bytes()
        prior_digests.add(sha256(payload).hexdigest())
        previous = json.loads(payload)
        if previous["corpus_version"] != "2.0.6":
            raise ValueError("Unexpected prior control release")
        for item in previous["records"]:
            entry = by_path.get(item["edf"])
            if (
                entry is None
                or entry.patient != item["patient"]
                or entry.split != item["split"]
            ):
                raise ValueError("Prior control plan does not match local catalog")
            if entry.patient not in excluded_patients:
                seconds = float(item["duration_seconds"])
                if not isfinite(seconds) or seconds <= 0:
                    raise ValueError("Invalid prior control duration")
                montage_count[entry.split, item["montage"]] += 1
                duration_count[entry.split, _duration_band(seconds)] += 1
                excluded_patients.add(entry.patient)
    candidates: list[Control] = []
    screened = invalid = unsafe = 0
    for entry in entries:
        if entry.split not in _CONTROL_SPLITS:
            continue
        if entry.sidecar(".edf"):
            excluded_patients.add(entry.patient)
        if not entry.has_annotations:
            continue
        screened += 1
        try:
            csv, binary, duration = _annotation_pair(entry)
        except TUSZError:
            excluded_patients.add(entry.patient)
            invalid += 1
            continue
        if any(row.label == "absz" for row in (*csv, *binary)):
            excluded_patients.add(entry.patient)
        if entry.patient in excluded_patients:
            continue
        kind = _eligible(csv, binary, duration, config.window_seconds)
        if kind is None:
            continue
        path = PurePosixPath(entry.id)
        if not all(_SAFE_PART.fullmatch(part) for part in path.parts):
            unsafe += 1
            continue
        relative = path.as_posix() + ".edf"
        montage = next(
            (part for part in reversed(path.parts[:-1]) if _MONTAGE.fullmatch(part)),
            "unknown",
        )
        seconds = duration or max(row.stop for row in (*csv, *binary))
        known = relative in sizes
        estimated = ceil(seconds * config.estimated_bytes_per_second) + 1024**2
        candidates.append(
            Control(
                entry,
                kind,
                relative,
                montage,
                seconds,
                sizes[relative] if known else estimated,
                "local_inventory" if known else "heuristic",
                tuple(
                    (file.suffix.lower(), sha256(file.read_bytes()).hexdigest())
                    for file in entry.files
                ),
            )
        )
    rng.shuffle(candidates)
    selected: list[Control] = []
    used = set(excluded_patients)
    remaining = config.quotas
    while any(remaining.values()):
        choices = [
            item
            for item in candidates
            if item.entry.patient not in used and remaining[item.entry.split, item.kind]
        ]
        if not choices:
            break
        item = min(
            choices,
            key=lambda choice: (
                montage_count[choice.entry.split, choice.montage],
                -remaining[choice.entry.split, choice.kind],
                duration_count[choice.entry.split, _duration_band(choice.seconds)],
            ),
        )
        selected.append(item)
        used.add(item.entry.patient)
        remaining[item.entry.split, item.kind] -= 1
        montage_count[item.entry.split, item.montage] += 1
        duration_count[item.entry.split, _duration_band(item.seconds)] += 1
    return ControlPlan(
        config, tuple(selected), screened, invalid, unsafe, tuple(sorted(prior_digests))
    )


def _duration_band(seconds: float) -> int:
    return 0 if seconds < 300 else 1 if seconds < 900 else 2


def write_control_plan(plan: ControlPlan, manifest: Path, files_from: Path) -> None:
    """Write a private plan and NUL-delimited rsync file list, without transfers."""
    if not plan.controls or manifest.resolve() == files_from.resolve():
        raise ValueError("Expected a nonempty control plan and distinct output paths")
    content = {
        "schema": 1,
        "corpus_version": "2.0.6",
        "config": asdict(plan.config),
        "prior_plan_sha256": list(plan.prior_plan_digests),
        "summary": plan.summary(),
        "records": [
            {
                "edf": item.relative_edf,
                "split": item.entry.split,
                "patient": item.entry.patient,
                "montage": item.montage,
                "kind": item.kind,
                "duration_seconds": item.seconds,
                "size_bytes": item.size_bytes,
                "size_source": item.size_source,
                "annotation_sha256": dict(item.annotation_sha256),
            }
            for item in plan.controls
        ],
    }
    write_private_bytes(
        manifest, (json.dumps(content, sort_keys=True, indent=2) + "\n").encode()
    )
    try:
        write_private_bytes(
            files_from,
            b"".join(item.relative_edf.encode() + b"\0" for item in plan.controls),
        )
    except BaseException:
        manifest.unlink()
        raise
