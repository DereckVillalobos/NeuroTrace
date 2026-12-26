"""Strict public projection of one private development benchmark report."""

from __future__ import annotations

import math
from typing import Any

_MIN_PATIENTS = 10
_MIN_CLASS_PATIENTS = 5


def _adequate(group: dict[str, Any]) -> bool:
    return all(
        type(group.get(key)) is int and group[key] >= _MIN_CLASS_PATIENTS
        for key in ("positive_patients", "negative_patients")
    )


def _metric(group: dict[str, Any], key: str, *, rate: bool = False) -> float | None:
    value = group.get(key)
    if value is None:
        return None
    if (
        type(value) not in {int, float}
        or not math.isfinite(value)
        or value < 0
        or (not rate and value > 1)
    ):
        raise ValueError("Invalid public metric")
    return round(float(value), 1 if rate else 2)


def public_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Release rounded dev metrics only, suppressing small patient-supported blocks."""
    if report.get("report_schema") not in {
        "neurotrace-tusz-v0.4.1",
        "neurotrace-tusz-v0.5-development",
    }:
        raise ValueError("Expected a supported development report")
    dev = report["dev"]
    window, event = dev["window"], dev["event"]
    enough = type(window.get("patients")) is int and window["patients"] >= _MIN_PATIENTS
    windows = (
        {
            key: _metric(window, key)
            for key in ("f1", "auprc", "sensitivity", "specificity", "precision")
        }
        if enough and _adequate(window)
        else None
    )
    # Releasing rare observed alarm or match counts through rates can disclose a
    # single patient's contribution even when the reference cohort is larger.
    events = None
    if enough and _adequate(event):
        events = {key: _metric(event, key) for key in ("sensitivity",)}
        events["auprc_grid"] = (
            _metric(event, "auprc_grid")
            if event.get("auprc_interpretable_as_ranking") is True
            else None
        )
    # A rate with small support stays private, including no observed alarms.
    bootstrap = dev.get("patient_bootstrap", {}).get("intervals", {})
    if events is not None and isinstance(bootstrap.get("false_alarms_per_hour"), list):
        events["false_alarms_per_hour"] = _metric(
            event, "false_alarms_per_hour", rate=True
        )
    if events is not None and isinstance(bootstrap.get("event_f1"), list):
        events["f1"] = _metric(event, "f1")
    return {
        "schema": "neurotrace-public-dev-v1",
        "window": windows,
        "event_fully_exposed": events,
    }
