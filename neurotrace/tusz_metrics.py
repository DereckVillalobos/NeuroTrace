"""Window and event scoring on the eligible TUSZ time grid."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score

from .evaluation import ratio

Interval = tuple[float, float]


@dataclass(frozen=True, repr=False)
class ScoredWindow:
    record_id: str
    patient: str
    start: float
    stop: float
    label: int
    score: float
    kind: str = ""


@dataclass(frozen=True)
class _Alarm:
    start: float
    stop: float
    kinds: frozenset[str]


def _overlap(a: Interval, b: Interval) -> float:
    return max(0.0, min(a[1], b[1]) - max(a[0], b[0]))


def _alarms(windows: Sequence[ScoredWindow], threshold: float) -> list[_Alarm]:
    alarms: list[_Alarm] = []
    for window in windows:
        if window.score < threshold:
            continue
        kinds = frozenset({window.kind})
        if alarms and alarms[-1].stop == window.start:
            previous = alarms.pop()
            alarms.append(_Alarm(previous.start, window.stop, previous.kinds | kinds))
        else:
            alarms.append(_Alarm(window.start, window.stop, kinds))
    return alarms


def _matched_alarms(
    references: Sequence[Interval], alarms: Sequence[_Alarm]
) -> set[int]:
    """Maximum-cardinality chronological matching of two disjoint interval lists."""
    ref = alarm = 0
    matched = set()
    while ref < len(references) and alarm < len(alarms):
        start, stop = references[ref]
        prediction = alarms[alarm]
        if stop <= prediction.start:
            ref += 1
        elif prediction.stop <= start:
            alarm += 1
        else:
            matched.add(alarm)
            ref += 1
            alarm += 1
    return matched


def _event_counts(
    records: Mapping[str, Sequence[ScoredWindow]],
    references: Mapping[str, Sequence[Interval]],
    threshold: float,
) -> tuple[int, int, Counter[str]]:
    tp = alarm_count = 0
    strata: Counter[str] = Counter()
    for key, windows in records.items():
        alarms = _alarms(windows, threshold)
        matched = _matched_alarms(references.get(key, ()), alarms)
        tp += len(matched)
        alarm_count += len(alarms)
        for i, alarm in enumerate(alarms):
            if i not in matched:
                kind = (
                    next(iter(alarm.kinds))
                    if alarm.kinds in ({"background"}, {"other_seizure"})
                    else "mixed_or_other"
                )
                strata[kind] += 1
    return tp, alarm_count, strata


def _event_auprc(
    records: Mapping[str, Sequence[ScoredWindow]],
    references: Mapping[str, Sequence[Interval]],
    count: int,
    threshold: float,
) -> float | None:
    if not count:
        return None
    # Recall can fall when adjacent detections merge as the threshold decreases.
    # Integrate the upper precision envelope on the attainable recall grid.
    precision_by_tp: dict[int, float] = {count: 0.0}
    for point in sorted({*np.linspace(0, 1, 101).tolist(), threshold}):
        tp, predicted, _ = _event_counts(records, references, point)
        if tp and predicted:
            precision_by_tp[tp] = max(precision_by_tp.get(tp, 0.0), tp / predicted)
    area = best = 0.0
    right = count
    for tp in sorted(precision_by_tp, reverse=True):
        area += (right - tp) * best / count
        best = max(best, precision_by_tp[tp])
        right = tp
    return float(area + right * best / count)


def _remove_intervals(
    windows: Sequence[ScoredWindow], masks: Sequence[Interval]
) -> list[ScoredWindow]:
    """Clip eligible time around censored references, retaining alarm fragments."""
    chunks = []
    i = 0
    for window in windows:
        start = window.start
        while i < len(masks) and masks[i][1] <= start:
            i += 1
        j = i
        while j < len(masks) and masks[j][0] < window.stop:
            left, right = masks[j]
            if left > start:
                chunks.append(replace(window, start=start, stop=left))
            start = max(start, right)
            j += 1
        if start < window.stop:
            chunks.append(replace(window, start=start))
    return chunks


def score_tusz(
    windows: Iterable[ScoredWindow],
    references: Mapping[str, Sequence[Interval]],
    *,
    threshold: float,
    curve: bool = True,
) -> dict[str, Any]:
    """Score nonoverlapping windows and ABSZ events on the eligible exposure."""
    if not 0 <= threshold <= 1:
        raise ValueError("Invalid scoring threshold")
    records: dict[str, list[ScoredWindow]] = defaultdict(list)
    for window in sorted(windows, key=lambda row: (row.record_id, row.start)):
        if not (
            0 <= window.start < window.stop
            and isfinite(window.stop)
            and window.label in {0, 1}
            and 0 <= window.score <= 1
        ):
            raise ValueError("Invalid scored window")
        previous = records[window.record_id]
        if previous and (
            previous[-1].stop > window.start or previous[-1].patient != window.patient
        ):
            raise ValueError("Overlapping scoring windows or inconsistent patient")
        previous.append(window)

    exposed: dict[str, list[Interval]] = {}
    full: dict[str, list[Interval]] = {}
    partial: dict[str, list[Interval]] = {}
    reference_total = partially_exposed = 0
    reference_scored_seconds = 0.0
    for key, intervals in references.items():
        ordered = sorted(intervals)
        if any(
            not (0 <= start < stop and isfinite(stop))
            or (index and ordered[index - 1][1] > start)
            for index, (start, stop) in enumerate(ordered)
        ):
            raise ValueError("Invalid or overlapping ABSZ references")
        grid = [(window.start, window.stop) for window in records.get(key, ())]
        exposed[key] = []
        full[key], partial[key] = [], []
        reference_total += len(ordered)
        i = 0
        for interval in ordered:
            while i < len(grid) and grid[i][1] <= interval[0]:
                i += 1
            coverage = 0.0
            j = i
            while j < len(grid) and grid[j][0] < interval[1]:
                coverage += _overlap(interval, grid[j])
                j += 1
            if coverage:
                exposed[key].append(interval)
                reference_scored_seconds += coverage
                is_partial = coverage + 1e-8 < interval[1] - interval[0]
                partially_exposed += is_partial
                (partial if is_partial else full)[key].append(interval)

    flat = [row for rows in records.values() for row in rows]
    y = np.asarray([row.label for row in flat], dtype=int)
    scores = np.asarray([row.score for row in flat], dtype=float)
    prediction = scores >= threshold
    wt = int(np.count_nonzero((y == 1) & prediction))
    wf = int(np.count_nonzero((y == 0) & prediction))
    wn = int(np.count_nonzero((y == 1) & ~prediction))
    wtn = len(flat) - wt - wf - wn
    hours = sum(row.stop - row.start for row in flat) / 3600

    def event_summary(
        target: Mapping[str, Sequence[Interval]], *, full_only: bool
    ) -> dict[str, Any]:
        reference_count = sum(map(len, target.values()))
        grid = (
            {
                key: _remove_intervals(rows, partial.get(key, ()))
                for key, rows in records.items()
            }
            if full_only
            else records
        )
        scored_hours = (
            sum(row.stop - row.start for rows in grid.values() for row in rows) / 3600
        )
        et, predictions, strata = _event_counts(grid, target, threshold)
        ef, en = predictions - et, reference_count - et
        positive = {
            records[key][0].patient for key, intervals in target.items() if intervals
        }
        exposed_positive = {
            records[key][0].patient for key, intervals in exposed.items() if intervals
        }
        result = {
            "tp": et,
            "fp": ef,
            "fn": en,
            "sensitivity": ratio(et, et + en),
            "precision": ratio(et, et + ef),
            "f1": ratio(2 * et, 2 * et + ef + en),
            "eligible_window_hours": hours,
            "scored_hours": scored_hours,
            "censored_partial_seconds": max(0.0, (hours - scored_hours) * 3600),
            "scored_hours_outside_absz": max(
                0.0, hours - reference_scored_seconds / 3600
            ),
            "false_alarms_per_hour": ratio(ef, scored_hours),
            "false_alarms_by_window_kind": dict(sorted(strata.items())),
            "reference_excluded": reference_total - reference_count,
            "reference_unexposed": reference_total - sum(map(len, exposed.values())),
            "reference_partially_exposed": partially_exposed,
            "positive_patients": len(positive),
            "negative_patients": len(
                {row.patient for row in flat if row.label == 0} - exposed_positive
            ),
        }
        if curve:
            always_tp, always_count, _ = _event_counts(grid, target, 0.0)
            always_precision = ratio(always_tp, always_count)
            always_recall = ratio(always_tp, reference_count)
            result.update(
                {
                    "auprc_grid": _event_auprc(
                        grid, target, reference_count, threshold
                    ),
                    "auprc_interpretable_as_ranking": (
                        len({row.score for rows in grid.values() for row in rows}) > 1
                        and reference_count > 0
                    ),
                    "always_alarm_precision": always_precision,
                    "always_alarm_sensitivity": always_recall,
                    "always_alarm_area": (
                        always_precision * always_recall
                        if always_precision is not None and always_recall is not None
                        else None
                    ),
                    "always_alarm_false_alarms_per_hour": ratio(
                        always_count - always_tp, scored_hours
                    ),
                }
            )
        return result

    return {
        "threshold": threshold,
        "window": {
            "tp": wt,
            "fp": wf,
            "fn": wn,
            "tn": wtn,
            "patients": len({row.patient for row in flat}),
            "positive_patients": len({row.patient for row in flat if row.label == 1}),
            "negative_patients": len({row.patient for row in flat if row.label == 0}),
            "sensitivity": ratio(wt, wt + wn),
            "specificity": ratio(wtn, wtn + wf),
            "precision": ratio(wt, wt + wf),
            "f1": ratio(2 * wt, 2 * wt + wf + wn),
            "false_positive_windows_per_hour": ratio(wf, hours),
            "auprc": float(average_precision_score(y, scores))
            if len(set(y)) == 2
            else None,
            "positive_prevalence": ratio(wt + wn, len(flat)),
        },
        "score_distinct_values": len(set(scores)),
        "event": event_summary(full, full_only=True),
        "event_any_overlap": event_summary(exposed, full_only=False),
    }


def patient_bootstrap(
    windows: Sequence[ScoredWindow],
    references: Mapping[str, Sequence[Interval]],
    *,
    threshold: float,
    seed: int,
    repetitions: int = 1000,
) -> dict[str, Any]:
    """Percentile intervals for fixed held-out predictions, clustered by patient."""
    patients: dict[str, list[ScoredWindow]] = defaultdict(list)
    for window in windows:
        patients[window.patient].append(window)
    if len(patients) < 10:
        return {"status": "insufficient_patients", "intervals": {}}
    if not 1 <= repetitions <= 10000:
        raise ValueError("Invalid number of bootstrap replicates")
    pieces = []
    for _, rows in sorted(patients.items()):
        keys = {row.record_id for row in rows}
        piece = score_tusz(
            rows,
            {key: references.get(key, ()) for key in keys},
            threshold=threshold,
            curve=False,
        )
        pieces.append(piece)
    counts = np.asarray(
        [
            (
                p["window"]["tp"],
                p["window"]["fp"],
                p["window"]["fn"],
                p["window"]["tn"],
                p["event"]["tp"],
                p["event"]["fp"],
                p["event"]["fn"],
                p["event"]["scored_hours"],
            )
            for p in pieces
        ],
        dtype=float,
    )
    rng = np.random.default_rng(seed)
    sampled = np.vstack(
        [
            counts[rng.integers(0, len(patients), len(patients))].sum(axis=0)
            for _ in range(repetitions)
        ]
    )
    wt, wf, wn, wtn, et, ef, en, _ = counts.T
    swt, swf, swn, _, setp, sef, sen, shours = sampled.T
    intervals: dict[str, list[float]] = {}

    def include(name: str, numerator: np.ndarray, denominator: np.ndarray) -> None:
        valid = denominator > 0
        if np.count_nonzero(valid) >= 0.95 * repetitions:
            interval = np.percentile(numerator[valid] / denominator[valid], [2.5, 97.5])
            intervals[name] = interval.tolist()

    if np.count_nonzero(wt + wn) >= 5 and np.count_nonzero(wf + wtn) >= 5:
        include("window_f1", 2 * swt, 2 * swt + swf + swn)
    if (
        np.count_nonzero(et + en) >= 5
        and sum(piece["event"]["negative_patients"] for piece in pieces) >= 5
    ):
        include("event_f1", 2 * setp, 2 * setp + sef + sen)
    # Resampling zero alarms cannot estimate uncertainty about a rare alarm rate.
    if np.count_nonzero(ef) >= 5:
        include("false_alarms_per_hour", sef, shours)
    return {
        "status": "estimated" if intervals else "insufficient_metric_support",
        "repetitions": repetitions,
        "intervals": intervals,
    }
