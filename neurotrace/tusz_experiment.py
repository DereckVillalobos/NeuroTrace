"""Patient-grouped CPU benchmarks for local TUSZ data."""

from __future__ import annotations

import json
import platform
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from importlib.metadata import version
from typing import Any

import numpy as np
from scipy.special import expit
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

from . import __version__
from .features import FEATURE_NAMES
from .tusz_cohort import TuszRecording
from .tusz_metrics import Interval, ScoredWindow, patient_bootstrap, score_tusz
from .tusz_pipeline import PipelineConfig, TuszWindowDataset, WindowInfo

_GRID: dict[str, tuple[dict[str, Any], ...]] = {
    "dummy": ({"strategy": "prior"},),
    "logistic_regression": ({"C": 0.1}, {"C": 1.0}),
    "random_forest": ({"max_depth": 6}, {"max_depth": None}),
    "svm": ({"C": 0.5}, {"C": 2.0}),
    "gradient_boosting": ({"max_depth": 1}, {"max_depth": 2}),
}


class BenchmarkError(ValueError):
    """A known benchmark precondition with a public diagnostic code."""


@dataclass(frozen=True)
class ExperimentConfig:
    pipeline: PipelineConfig
    folds: int = 4
    threshold: float = 0.5
    svm_calibration: str = "margin"

    def __post_init__(self) -> None:
        if type(self.folds) is not int or not 2 <= self.folds <= 10:
            raise ValueError("Expected between 2 and 10 grouped folds")
        if not 0 < self.threshold < 1:
            raise ValueError("Invalid fixed threshold")
        if self.pipeline.stride_samples != self.pipeline.window_samples:
            raise ValueError("The benchmark requires a disjoint scoring grid")
        if self.svm_calibration not in {"margin", "grouped-sigmoid"}:
            raise ValueError("Unknown SVM calibration protocol")


@dataclass(frozen=True, repr=False)
class _Features:
    values: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    windows: tuple[WindowInfo, ...]
    references: dict[str, list[Interval]]
    montage: tuple[tuple[str, ...], tuple[str | None, ...]]
    dispositions: dict[str, int]
    unknown_combinations: dict[str, int]


def environment_versions() -> dict[str, str]:
    return {
        "neurotrace": __version__,
        "python": platform.python_version(),
        **{name: version(name) for name in ("numpy", "scipy", "scikit-learn", "mne")},
    }


def _features(
    records: Iterable[TuszRecording], config: PipelineConfig, split: str
) -> _Features:
    selected = tuple(record for record in records if record.split == split)
    dataset = TuszWindowDataset(selected, config, split=split)
    rows, vectors = [], []
    for window, row in dataset.iter_features():
        rows.append(window)
        vectors.append(row)
    if not rows:
        raise BenchmarkError(f"no_eligible_{split}_windows")
    matrix = np.stack(vectors)
    if not np.isfinite(matrix).all() or matrix.shape[1] != len(FEATURE_NAMES):
        raise ValueError("Invalid EEG features")
    return _window_table(dataset, selected, tuple(rows), matrix)


def _window_table(
    dataset: TuszWindowDataset,
    selected: Iterable[TuszRecording],
    rows: tuple[WindowInfo, ...],
    matrix: np.ndarray,
) -> _Features:
    return _Features(
        matrix,
        np.asarray([row.label for row in rows], dtype=int),
        np.asarray([row.patient for row in rows], dtype=str),
        rows,
        {
            record.id: [
                (event.start, event.stop)
                for event in record.events
                if event.label == "absz"
            ]
            for record in selected
        },
        (dataset.channel_names, dataset.references),
        dict(sorted(dataset.window_counts.items())),
        dict(sorted(dataset.unknown_combinations.items())),
    )


def _partition(
    records: Iterable[TuszRecording], held_out: str
) -> tuple[TuszRecording, ...]:
    allowed = {"train", held_out}
    rows = tuple(records)
    if {record.split for record in rows} != allowed:
        raise ValueError("Unexpected or missing official partition")
    train = {record.patient for record in rows if record.split == "train"}
    held = {record.patient for record in rows if record.split == held_out}
    ids = {record.id for record in rows}
    paths = {record.path for record in rows}
    if train & held or len(ids) != len(rows) or len(paths) != len(rows):
        raise ValueError("Patient or recording overlap")
    return rows


def _grouped_folds(
    labels: np.ndarray, groups: np.ndarray, requested: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    per_class = [len(set(groups[labels == label])) for label in (0, 1)]
    cap = min(requested, *per_class)
    for count in range(cap, 1, -1):
        cv = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=seed)
        folds = list(cv.split(labels, labels, groups))
        if all(
            len(set(labels[fit])) == 2
            and len(set(labels[validation])) == 2
            and not set(groups[fit]).intersection(groups[validation])
            for fit, validation in folds
        ):
            return folds
    raise BenchmarkError("insufficient_grouped_class_support")


def _model(family: str, option: int, seed: int):
    params = _GRID[family][option]
    if family == "dummy":
        estimator = DummyClassifier(**params)
    elif family == "logistic_regression":
        estimator = LogisticRegression(max_iter=1000, random_state=seed, **params)
    elif family == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=100, n_jobs=1, random_state=seed, **params
        )
    elif family == "svm":
        estimator = SVC(
            kernel="rbf",
            class_weight="balanced",
            cache_size=128,
            **params,
        )
    else:
        estimator = GradientBoostingClassifier(
            n_estimators=80, random_state=seed, **params
        )
    return make_pipeline(StandardScaler(), estimator)


def _fit_scores(
    family: str,
    option: int,
    seed: int,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_score: np.ndarray,
    groups_fit: np.ndarray | None = None,
    svm_calibration: str = "margin",
) -> np.ndarray:
    model = _model(family, option, seed)
    if family == "svm" and svm_calibration == "grouped-sigmoid":
        if groups_fit is None:
            raise ValueError("Grouped calibration requires training patients")
        try:
            inner = _grouped_folds(y_fit, groups_fit, 3, seed)
        except BenchmarkError:
            raise BenchmarkError("insufficient_inner_calibration_support") from None
        calibrated = CalibratedClassifierCV(
            model, method="sigmoid", cv=inner, ensemble=True
        )
        calibrated.fit(x_fit, y_fit)
        return np.asarray(calibrated.predict_proba(x_score)[:, 1])
    kwargs = {}
    if family not in {"dummy", "svm"}:
        name = model.steps[-1][0]
        kwargs[f"{name}__sample_weight"] = compute_sample_weight("balanced", y_fit)
    model.fit(x_fit, y_fit, **kwargs)
    if family == "svm":
        return np.asarray(expit(model.decision_function(x_score)))
    return np.asarray(model.predict_proba(x_score)[:, 1])


def _score(
    data: _Features,
    probabilities: np.ndarray,
    threshold: float,
    *,
    bootstrap_seed: int | None = None,
) -> dict[str, Any]:
    windows = tuple(
        ScoredWindow(
            row.record_id,
            row.patient,
            row.start,
            row.stop,
            row.label,
            float(score),
            row.kind,
        )
        for row, score in zip(data.windows, probabilities)
    )
    report = score_tusz(windows, data.references, threshold=threshold)
    if bootstrap_seed is not None:
        report["patient_bootstrap"] = patient_bootstrap(
            windows, data.references, threshold=threshold, seed=bootstrap_seed
        )
    report["window_dispositions"] = data.dispositions
    report["unknown_combinations"] = data.unknown_combinations
    return report


def _held_scores(
    train: _Features,
    held: _Features,
    family: str,
    option: int,
    config: ExperimentConfig,
) -> dict[str, Any]:
    if train.montage != held.montage:
        raise BenchmarkError("incompatible_references_across_partitions")
    scores = _fit_scores(
        family,
        option,
        config.pipeline.seed,
        train.values,
        train.labels,
        held.values,
        train.groups,
        config.svm_calibration,
    )
    report = _score(held, scores, config.threshold, bootstrap_seed=config.pipeline.seed)
    if family == "svm" and config.svm_calibration == "grouped-sigmoid":
        report["svm_brier"] = float(brier_score_loss(held.labels, scores))
    return report


def _select_classical(
    train: _Features,
    folds: list[tuple[np.ndarray, np.ndarray]],
    config: ExperimentConfig,
) -> tuple[dict[str, Any], str, int]:
    by_family: dict[str, Any] = {}
    selected_family = ""
    selected_option = 0
    best_mean = -1.0
    for family, options in _GRID.items():
        trials = []
        best_scores: np.ndarray | None = None
        family_mean = -1.0
        winning_option = 0
        for option, parameters in enumerate(options):
            oof = np.empty(len(train.labels), dtype=float)
            fold_ap = []
            for fit, validation in folds:
                scores = _fit_scores(
                    family,
                    option,
                    config.pipeline.seed,
                    train.values[fit],
                    train.labels[fit],
                    train.values[validation],
                    train.groups[fit],
                    config.svm_calibration,
                )
                oof[validation] = scores
                fold_ap.append(
                    float(average_precision_score(train.labels[validation], scores))
                )
            mean_ap = float(np.mean(fold_ap))
            trials.append(
                {"parameters": parameters, "fold_ap": fold_ap, "mean_ap": mean_ap}
            )
            if mean_ap > family_mean:
                family_mean, winning_option, best_scores = mean_ap, option, oof
        assert best_scores is not None
        oof_report = _score(train, best_scores, config.threshold)
        if family == "dummy":
            # Fold-specific priors may differ even though no feature ranks windows.
            for key in ("event", "event_any_overlap"):
                oof_report[key]["auprc_interpretable_as_ranking"] = False
        by_family[family] = {
            "best_option": winning_option,
            "trials": trials,
            "out_of_fold": oof_report,
        }
        if family_mean > best_mean:
            best_mean, selected_family, selected_option = (
                family_mean,
                family,
                winning_option,
            )
    return by_family, selected_family, selected_option


def _fold_summary(
    train: _Features, folds: list[tuple[np.ndarray, np.ndarray]]
) -> list[dict[str, int]]:
    return [
        {
            "fit_windows": len(fit),
            "validation_windows": len(validation),
            "fit_patients": len(set(train.groups[fit])),
            "validation_patients": len(set(train.groups[validation])),
            "validation_positive_windows": int(train.labels[validation].sum()),
        }
        for fit, validation in folds
    ]


def run_experiment(
    records: Iterable[TuszRecording], config: ExperimentConfig
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Use grouped train folds for candidate selection, then score the winner on dev."""
    rows = _partition(records, "dev")
    train = _features(rows, config.pipeline, "train")
    folds = _grouped_folds(
        train.labels, train.groups, config.folds, config.pipeline.seed
    )
    by_family, selected_family, selected_option = _select_classical(
        train, folds, config
    )
    recipe = {
        "schema": 1,
        "config": asdict(config),
        "family": selected_family,
        "option": selected_option,
        "environment": environment_versions(),
    }
    dev = _features(rows, config.pipeline, "dev")
    report = {
        "report_schema": "neurotrace-tusz-v0.4.1",
        "selection": "mean train-fold window average precision, fixed threshold",
        "selection_scope": "train only; selected out-of-fold estimates are exploratory",
        "feature_names": list(FEATURE_NAMES),
        "config": asdict(config),
        "selected_family": selected_family,
        "selected_option": selected_option,
        "train_folds": _fold_summary(train, folds),
        "train_models": by_family,
        "dev": _held_scores(train, dev, selected_family, selected_option, config),
        "environment": recipe["environment"],
    }
    return report, recipe


def frozen_config(recipe: dict[str, Any]) -> ExperimentConfig:
    """Validate a local recipe before any final-evaluation recording is opened."""
    if recipe.get("schema") != 1 or recipe.get("environment") != environment_versions():
        raise ValueError("Frozen environment or recipe version differs")
    family = recipe.get("family")
    option = recipe.get("option")
    if not isinstance(family, str) or family not in _GRID or type(option) is not int:
        raise ValueError("Unknown frozen model configuration")
    if not 0 <= option < len(_GRID[family]):
        raise ValueError("Unknown frozen model option")
    values = dict(recipe["config"])
    pipeline = dict(values.pop("pipeline"))
    pipeline["channels"] = tuple(pipeline["channels"])
    config = ExperimentConfig(PipelineConfig(**pipeline), **values)
    if json.loads(json.dumps(asdict(config))) != json.loads(
        json.dumps(recipe["config"])
    ):
        raise ValueError("Frozen configuration is inconsistent")
    return config


def evaluate_frozen(
    records: Iterable[TuszRecording], recipe: dict[str, Any]
) -> dict[str, Any]:
    """Fit the frozen parameters on train and score eval without tuning."""
    config = frozen_config(recipe)
    rows = _partition(records, "eval")
    train = _features(rows, config.pipeline, "train")
    if len(set(train.labels)) != 2:
        raise ValueError("Frozen training cohort must contain both classes")
    held = _features(rows, config.pipeline, "eval")
    return {
        "selected_family": recipe["family"],
        "selected_option": recipe["option"],
        "feature_names": list(FEATURE_NAMES),
        "config": asdict(config),
        "environment": recipe["environment"],
        "eval": _held_scores(train, held, recipe["family"], recipe["option"], config),
    }
