"""CNN selection and paired classical comparison on the official train/dev grid."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
from math import ceil
from time import perf_counter
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score

from .features import FEATURE_NAMES, eeg_window_features
from .tusz_cnn import (
    ARCHITECTURE,
    INPUT_SHAPE,
    CNNConfig,
    checkpoint_bytes,
    cpu_reproducible,
    fit_cnn,
    model_statistics,
    predict,
)
from .tusz_cohort import TuszRecording
from .tusz_experiment import (
    BenchmarkError,
    ExperimentConfig,
    _Features,
    _fold_summary,
    _grouped_folds,
    _held_scores,
    _partition,
    _score,
    _select_classical,
    _window_table,
    environment_versions,
)
from .tusz_pipeline import (
    PipelineConfig,
    TuszWindowDataset,
    WindowInfo,
    cnn_reference_pipeline,
)

_RATES = (0.001, 0.0003)
_FAMILY = "cnn_1d"


def window_index_digest(rows: Iterable[WindowInfo]) -> str:
    return sha256(
        json.dumps(
            [asdict(row) for row in rows], sort_keys=True, allow_nan=False
        ).encode()
    ).hexdigest()


@dataclass(frozen=True, repr=False)
class _Prepared:
    table: _Features
    eeg: torch.Tensor
    index_digest: str


def _prepare(
    records: tuple[TuszRecording, ...],
    pipeline: PipelineConfig,
    split: str,
    available_bytes: int,
    *,
    classical: bool,
) -> _Prepared:
    selected = tuple(record for record in records if record.split == split)
    dataset = TuszWindowDataset(selected, pipeline, split=split)
    shape = (len(dataset), *INPUT_SHAPE)
    required = int(np.prod(shape)) * np.dtype(np.float32).itemsize
    if required > available_bytes:
        raise BenchmarkError("cnn_window_memory_budget_exceeded")
    if not len(dataset):
        raise BenchmarkError(f"no_eligible_{split}_windows")
    values = np.empty(shape, dtype=np.float32)
    rows = []
    for index, (row, signal) in enumerate(dataset.iter_signals()):
        values[index] = signal
        rows.append(row)
    if classical:
        features = np.concatenate(
            [
                eeg_window_features(
                    values[start : start + 128].astype(np.float64), dataset.sfreq
                )
                for start in range(0, len(values), 128)
            ]
        )
        if not np.isfinite(features).all():
            raise BenchmarkError("nonfinite_cnn_comparison_features")
    else:
        features = np.empty((len(rows), 0))
    table = _window_table(dataset, selected, tuple(rows), features)
    return _Prepared(table, torch.from_numpy(values), window_index_digest(rows))


def _select_cnn(
    train: _Prepared,
    labels: torch.Tensor,
    folds: list[tuple[np.ndarray, np.ndarray]],
    config: CNNConfig,
    seed: int,
    threshold: float,
) -> tuple[dict[str, Any], float, int]:
    began = perf_counter()
    table = train.table
    try:
        inner = [
            _grouped_folds(table.labels[fit], table.groups[fit], 3, seed)[0]
            for fit, _ in folds
        ]
    except BenchmarkError:
        raise BenchmarkError("insufficient_cnn_early_stop_groups") from None
    trials = []
    best: dict[str, Any] = {}
    best_scores: np.ndarray | None = None
    for rate in _RATES:
        oof = np.empty(len(table.windows), dtype=float)
        details = []
        for fold, ((fit, validation), (inner_fit, inner_val)) in enumerate(
            zip(folds, inner)
        ):
            stop_fit, stopping = fit[inner_fit], fit[inner_val]
            fold_seed = seed + fold
            trial = fit_cnn(
                train.eeg,
                labels,
                table.groups,
                stop_fit,
                config=config,
                learning_rate=rate,
                seed=fold_seed,
                epochs=config.epochs,
                validation=stopping,
            )
            refit = fit_cnn(
                train.eeg,
                labels,
                table.groups,
                fit,
                config=config,
                learning_rate=rate,
                seed=fold_seed,
                epochs=trial.selected_epoch,
            )
            scores = predict(refit.model, train.eeg, config.batch_size, validation)
            oof[validation] = scores
            details.append(
                {
                    "fold": fold + 1,
                    "inner_fit_patients": len(set(table.groups[stop_fit])),
                    "inner_stopping_patients": len(set(table.groups[stopping])),
                    "selected_epoch": trial.selected_epoch,
                    "inner_positive_weight": trial.positive_weight,
                    "outer_positive_weight": refit.positive_weight,
                    "inner_curve": trial.learning_curve,
                    "outer_refit_curve": refit.learning_curve,
                    "fold_ap": float(
                        average_precision_score(table.labels[validation], scores)
                    ),
                    "fit_seconds": trial.seconds + refit.seconds,
                }
            )
        result = {
            "learning_rate": rate,
            "folds": details,
            "mean_ap": float(np.mean([detail["fold_ap"] for detail in details])),
        }
        trials.append(result)
        if best_scores is None or result["mean_ap"] > best["mean_ap"]:
            best, best_scores = result, oof
    assert best_scores is not None
    selected_epochs = ceil(
        float(np.median([fold["selected_epoch"] for fold in best["folds"]]))
    )
    return (
        {
            "selected_learning_rate": best["learning_rate"],
            "selected_epochs": selected_epochs,
            "mean_ap": best["mean_ap"],
            "trials": trials,
            "out_of_fold": _score(table, best_scores, threshold),
            "search_seconds": perf_counter() - began,
        },
        best["learning_rate"],
        selected_epochs,
    )


def learning_plot(selection: dict[str, Any], refit: list[dict[str, Any]]) -> bytes:
    """Render the selected candidate's inner curves and all-train loss."""
    figure = Figure(figsize=(8, 6), layout="constrained")
    stop_axis, fit_axis = figure.subplots(2, 1)
    chosen = next(
        trial
        for trial in selection["trials"]
        if trial["learning_rate"] == selection["selected_learning_rate"]
    )
    for fold in chosen["folds"]:
        points = fold["inner_curve"]
        (line,) = stop_axis.plot(
            [row["epoch"] for row in points],
            [row["stopping_bce"] for row in points],
            label=f"Fold {fold['fold']}",
        )
        epoch = fold["selected_epoch"]
        stop_axis.scatter(
            epoch, points[epoch - 1]["stopping_bce"], color=line.get_color()
        )
    stop_axis.set(ylabel="Unweighted stopping BCE", xlabel="Epoch")
    stop_axis.legend()
    fit_axis.plot(
        [row["epoch"] for row in refit], [row["fit_weighted_bce"] for row in refit]
    )
    fit_axis.set(ylabel="Weighted all-train BCE", xlabel="Epoch")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=140)
    return buffer.getvalue()


def run_deep_experiment(
    records: Iterable[TuszRecording],
    experiment: ExperimentConfig,
    config: CNNConfig,
    *,
    benchmark: bool,
) -> tuple[dict[str, Any], dict[str, Any], bytes, bytes]:
    """Select and refit in train, optionally scoring every fixed family on dev."""
    if experiment.pipeline != cnn_reference_pipeline(experiment.pipeline.seed):
        raise BenchmarkError("cnn_requires_reference_pipeline")
    rows = tuple(records)
    if benchmark:
        rows = _partition(rows, "dev")
    elif {record.split for record in rows} != {"train"}:
        raise BenchmarkError("cnn_training_requires_train_only")
    seed = experiment.pipeline.seed
    budget = config.max_window_mib * 1024**2
    with cpu_reproducible(config.threads):
        train = _prepare(
            rows, experiment.pipeline, "train", budget, classical=benchmark
        )
        table = train.table
        folds = _grouped_folds(table.labels, table.groups, experiment.folds, seed)
        labels = torch.from_numpy(table.labels.astype(np.float32))
        selection, rate, epochs = _select_cnn(
            train, labels, folds, config, seed, experiment.threshold
        )
        final = fit_cnn(
            train.eeg,
            labels,
            table.groups,
            np.arange(len(labels)),
            config=config,
            learning_rate=rate,
            seed=seed,
            epochs=epochs,
        )
        weights = checkpoint_bytes(final.model)
        statistics = model_statistics(final.model)
        report: dict[str, Any] = {
            "report_schema": "neurotrace-tusz-v0.5-development"
            if benchmark
            else "neurotrace-tusz-v0.5-train",
            "selection_scope": "train grouped folds; selected OOF estimates are exploratory",
            "train_folds": _fold_summary(table, folds),
            "train_models": {_FAMILY: selection},
            "cnn": {
                **statistics,
                "refit_seconds": final.seconds,
                "refit_positive_weight": final.positive_weight,
                "refit_curve": final.learning_curve,
                "input_shape": list(INPUT_SHAPE),
            },
            "selected_family": _FAMILY,
            "selected_option": _RATES.index(rate),
        }
        manifest: dict[str, Any] = {
            "schema": "neurotrace-cnn-v1",
            "architecture": ARCHITECTURE,
            "experiment": asdict(experiment),
            "cnn_config": asdict(config),
            "environment": {**environment_versions(), "torch": str(torch.__version__)},
            "input_shape": list(INPUT_SHAPE),
            "learning_rate": rate,
            "epochs": epochs,
            "window_indices": {"train": train.index_digest},
        }
        if benchmark:
            comparators, classical_family, classical_option = _select_classical(
                table, folds, experiment
            )
            report["train_models"].update(comparators)
            classical_ap = comparators[classical_family]["trials"][classical_option][
                "mean_ap"
            ]
            if classical_ap >= selection["mean_ap"]:
                report["selected_family"] = classical_family
                report["selected_option"] = classical_option
            # No dev samples or scores enter selection, including early stopping.
            remaining = budget - train.eeg.numel() * train.eeg.element_size()
            dev = _prepare(rows, experiment.pipeline, "dev", remaining, classical=True)
            if table.montage != dev.table.montage:
                raise BenchmarkError("incompatible_references_across_partitions")
            comparisons = {
                family: _held_scores(
                    table, dev.table, family, result["best_option"], experiment
                )
                for family, result in comparators.items()
            }
            comparisons[_FAMILY] = _score(
                dev.table,
                predict(final.model, dev.eeg, config.batch_size),
                experiment.threshold,
                bootstrap_seed=seed,
            )
            report["dev_comparison"] = comparisons
            report["dev"] = comparisons[report["selected_family"]]
            report["feature_names"] = list(FEATURE_NAMES)
            manifest["window_indices"]["dev"] = dev.index_digest
            manifest["classical_options"] = {
                f: r["best_option"] for f, r in comparators.items()
            }
    manifest["selected_family"] = report["selected_family"]
    manifest["selected_option"] = report["selected_option"]
    report["environment"] = manifest["environment"]
    report["config"] = manifest["experiment"]
    return report, manifest, weights, learning_plot(selection, final.learning_curve)
