"""Fixed baseline with independent training, validation and test patients."""

import platform
from importlib.metadata import version
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from . import __version__
from .features import windows, FEATURE_NAMES
from .evaluation import evaluate
from .protocol import ROLES, describe, manifest, partition, save_report, verify_manifest


def split_subjects(recordings, seed=42):
    """Legacy two-way API returning development (train + validation) and test."""
    parts = partition(list(recordings), seed)
    return np.asarray(sorted(parts["train"] + parts["validation"])), np.asarray(
        parts["test"]
    )


def run(
    records,
    out: Path,
    seed: int = 42,
    window_sec: float = 4,
    threshold: float = 0.5,
    *,
    expected_manifest: Path | None = None,
):
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a probability")
    rows = []
    features = {}
    synthetic = {}
    for rec in records:
        row = describe(rec, window_sec)
        rows.append(row)
        features[row.record_id] = windows(rec, window_sec)
        if row.source == "SYNTHETIC_ENGINEERING_ONLY":
            synthetic[row.record_id] = rec
        del rec

    inventory = manifest(rows, seed, window_sec, require_split=True)
    if expected_manifest is not None:
        verify_manifest(inventory, expected_manifest)

    # The manifest sorts records so training does not depend on filesystem order.
    by_id = {r.record_id: r for r in rows}
    parts = {
        role: [
            by_id[item["record_id"]]
            for item in inventory["records"]
            if item["role"] == role
        ]
        for role in ROLES
    }
    train = [features[r.record_id] for r in parts["train"]]
    X = np.concatenate([x for x, _, _ in train])
    y = np.concatenate([labels for _, labels, _ in train])
    if len(np.unique(y)) != 2:
        raise ValueError("Training split must contain positive and negative windows")
    if not any(r.positive_windows for r in parts["test"]):
        raise ValueError("No positive test windows. Sensitivity cannot be evaluated.")
    if not any(r.windows > r.positive_windows for r in parts["test"]):
        raise ValueError("No negative test windows. Test set has only one class.")
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=seed),
    )
    model.fit(X, y)
    held = []
    for row in parts["test"]:
        x, labels, times = features[row.record_id]
        held.append((row, labels, times, model.predict_proba(x)[:, 1]))

    packages = ["numpy", "scipy", "scikit-learn", "matplotlib"]
    if any(row.reader == "mne" for row in rows):
        packages.append("mne")
    report = {
        "schema_version": "0.2",
        "neurotrace": __version__,
        "python": platform.python_version(),
        "dataset": [inventory["source"]],
        "research_only": True,
        "dependencies": {n: version(n) for n in packages},
        "seed": seed,
        "window_seconds": window_sec,
        "threshold": threshold,
        **{
            role + "_subjects": sorted({r.subject for r in rs})
            for role, rs in parts.items()
        },
        "validation_usage": "reserved, no tuning",
        "features": list(FEATURE_NAMES),
        "model": "StandardScaler, balanced LogisticRegression, max_iter=1000",
        "label_rule": "at least 1 second overlap with one annotated event",
        "event_rule": "adjacent positive windows merged, one-to-one any-overlap match, not SzCORE",
        "metrics": evaluate(held, threshold),
    }
    save_report(out / "manifest.json", inventory)
    save_report(out / "metrics.json", report)
    if synthetic:
        first, labels, intervals, scores = held[0]
        plot_demo(
            (synthetic[first.record_id], labels, intervals, scores),
            threshold,
            out / "synthetic_demo.png",
        )
    return report


def plot_demo(part, threshold, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rec, y, t, p = part
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(11, 5.6), layout="constrained")
    secs = np.arange(rec.eeg_uv.shape[1]) / rec.sfreq
    for ch in range(min(4, len(rec.eeg_uv))):
        axes[0].plot(secs, rec.eeg_uv[ch] + ch * 180, linewidth=0.55, color="#235b85")
    for a, b in rec.events:
        axes[0].axvspan(a, b, alpha=0.18, color="#da9741")
        axes[1].axvspan(a, b, alpha=0.18, color="#da9741")
    axes[0].set(
        title="Synthetic test fixture — NOT a clinical EEG",
        ylabel="Offset amplitude (µV)",
    )
    axes[1].stairs(p, np.r_[t[:, 0], t[-1, 1]], color="#235b85", label="Model output")
    axes[1].axhline(threshold, color="#c85b2b", ls="--", label="Fixed threshold")
    axes[1].set(xlabel="Time (s)", ylabel="Score", ylim=(-0.05, 1.05))
    axes[1].legend(loc="upper right")
    fig.suptitle("NeuroTrace v0.2 | Held-out synthetic subject", fontweight="bold")
    fig.savefig(path, dpi=150)
    plt.close(fig)
