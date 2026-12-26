"""Grouped train rate selection and descriptive dev EEG compression comparison."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from io import BytesIO
import resource
from typing import Any

import numpy as np
import torch
from matplotlib.figure import Figure
from sklearn.metrics import average_precision_score

from .eeg_autoencoder import AutoencoderCodec, train_autoencoder
from .eeg_codec import RATIOS, CodecError, decode, encode, reference_parameter
from .eeg_compression_metrics import Measurements, pareto, roundtrip
from .tusz_cnn import CNNConfig, CompactEEGCNN, cpu_reproducible, fit_cnn, predict
from .tusz_cohort import TuszRecording
from .tusz_deep_experiment import _Prepared, _prepare
from .tusz_experiment import (
    BenchmarkError,
    _fold_summary,
    _grouped_folds,
    _partition,
    _score,
)
from .tusz_pipeline import cnn_reference_pipeline


@dataclass(frozen=True)
class CompressionConfig:
    ratios: tuple[int, ...] = RATIOS
    ae_epochs: int = 8
    teacher_epochs: int = 6
    batch_size: int = 32
    stream_windows: int = 64
    threads: int = 2
    max_window_mib: int = 512

    def __post_init__(self) -> None:
        if (
            not self.ratios
            or set(self.ratios) - set(RATIOS)
            or len(set(self.ratios)) != len(self.ratios)
        ):
            raise CodecError("Invalid ratio ladder")
        bounds = (
            (self.ae_epochs, 1, 100),
            (self.teacher_epochs, 1, 100),
            (self.batch_size, 1, 256),
            (self.stream_windows, 1, 256),
            (self.threads, 1, 16),
            (self.max_window_mib, 1, 4096),
        )
        if any(
            type(value) is not int or not low <= value <= high
            for value, low, high in bounds
        ):
            raise CodecError("Invalid compression benchmark configuration")


@dataclass(frozen=True)
class Point:
    family: str
    codec: str
    target: int | None
    parameter: int

    @property
    def key(self) -> str:
        return f"{self.family}-{self.target}" if self.target else self.family


def _points(ratios: tuple[int, ...]) -> list[Point]:
    return [Point("zlib", "zlib", None, 0)] + [
        Point(family, codec, ratio, reference_parameter(codec, ratio))
        for family, codec in (
            ("uniform", "uniform"),
            ("haar", "haar"),
            ("ae_reconstruction", "autoencoder"),
            ("ae_task_aware", "autoencoder"),
        )
        for ratio in ratios
    ]


def _learn(
    data: _Prepared,
    fit: np.ndarray,
    point: Point,
    config: CompressionConfig,
    seed: int,
    teacher: CompactEEGCNN,
) -> tuple[AutoencoderCodec | None, dict[str, object]]:
    if point.codec != "autoencoder":
        return None, {}
    return train_autoencoder(
        data.eeg,
        fit,
        channels=point.parameter,
        epochs=config.ae_epochs,
        batch_size=config.batch_size,
        seed=seed,
        teacher=teacher if point.family == "ae_task_aware" else None,
    )


def _run_point(
    data: _Prepared,
    indices: np.ndarray,
    teacher: CompactEEGCNN,
    point: Point,
    config: CompressionConfig,
    model: AutoencoderCodec | None,
    stats: Measurements,
) -> np.ndarray:
    if model is not None:
        stats.decoder_bytes += len(model.to_bytes(decoder_only=True))
        stats.full_model_bytes += len(model.to_bytes())
    scores = []
    for a in range(0, len(indices), config.stream_windows):
        batch = data.eeg[indices[a : a + config.stream_windows]].numpy()
        restored = roundtrip(
            batch,
            point.codec,
            point.parameter,
            model,
            stats,
            profile_allocation=(a == 0),
        )
        scores.append(predict(teacher, torch.from_numpy(restored), config.batch_size))
    return np.concatenate(scores)


def _panel(rows: dict[str, dict[str, Any]]) -> dict[str, str | None]:
    """Pick a point per achieved train-only budget with deterministic ranking."""
    winners = {}
    for target in RATIOS:
        eligible = [
            key for key, row in rows.items() if row["effective_ratio"] >= target
        ]
        winners[str(target)] = (
            min(
                eligible,
                key=lambda key: (
                    -rows[key]["mean_fold_ap"],
                    rows[key]["rmse_uv"],
                    rows[key]["encoded_bytes"],
                    key,
                ),
            )
            if eligible
            else None
        )
    return winners


def _task_deltas(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    groups = {
        "window": ("auprc", "f1", "sensitivity", "specificity", "precision"),
        "event": ("f1", "sensitivity", "false_alarms_per_hour"),
        "event_any_overlap": ("f1", "sensitivity", "false_alarms_per_hour"),
    }
    return {
        group: {
            key: candidate[group][key] - baseline[group][key]
            if candidate[group][key] is not None and baseline[group][key] is not None
            else None
            for key in keys
        }
        for group, keys in groups.items()
    }


def _curves(report: dict[str, Any]) -> bytes:
    figure = Figure(figsize=(10, 8), layout="constrained")
    axes = figure.subplots(2, 2)
    for row_index, scope in enumerate(("train_cv", "dev")):
        rows = report[scope]["points"]
        families = sorted({entry["family"] for entry in rows.values()})
        for family in families:
            line = sorted(
                (entry for entry in rows.values() if entry["family"] == family),
                key=lambda entry: entry["bits_per_sample"],
            )
            bps = [entry["bits_per_sample"] for entry in line]
            axes[row_index, 0].plot(
                bps, [entry["rmse_uv"] for entry in line], "o-", label=family
            )
            ap = [
                entry["mean_fold_ap"]
                if scope == "train_cv"
                else entry["task"]["window"]["auprc"]
                for entry in line
            ]
            axes[row_index, 1].plot(
                bps, [value if value is not None else np.nan for value in ap], "o-"
            )
        axes[row_index, 0].set(
            ylabel="RMSE (uV)",
            title=f"{scope}: rate–distortion",
            xlabel="Bits per sample",
        )
        axes[row_index, 1].set(
            ylabel="Window AP", title=f"{scope}: rate–task", xlabel="Bits per sample"
        )
    axes[0, 0].legend()
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=145)
    return buffer.getvalue()


def _synthetic_comparison(
    points: list[Point],
    models: dict[str, AutoencoderCodec | None],
) -> bytes:
    time = np.arange(512) / 128
    base = 22 * np.sin(2 * np.pi * 3 * time) + 4 * np.sin(2 * np.pi * 17 * time)
    second = -0.8 * base + 3 * np.sin(2 * np.pi * 9 * time)
    original = np.stack([base, second])[None, ...].astype(np.float32)
    figure = Figure(figsize=(10, 8), layout="constrained")
    axes = figure.subplots(5, 2, sharex=True)
    families = ("zlib", "uniform", "haar", "ae_reconstruction", "ae_task_aware")
    for row, family in zip(axes, families):
        point = min(
            (item for item in points if item.family == family),
            key=lambda item: abs((item.target or 8) - 8),
        )
        model = models[point.key]
        reconstructed = decode(
            encode(original, point.codec, point.parameter, model), model
        )
        for channel, axis in enumerate(row):
            axis.plot(
                time, original[0, channel], alpha=0.65, label="Synthetic original"
            )
            axis.plot(
                time, reconstructed[0, channel], alpha=0.8, label="Reconstruction"
            )
            axis.set(title=f"{point.key} · Ch {channel + 1}", ylabel="uV")
    axes[0, 0].legend()
    for axis in axes[-1]:
        axis.set_xlabel("Seconds")
    buffer = BytesIO()
    figure.savefig(buffer, format="png", dpi=145)
    return buffer.getvalue()


def run_compression(
    records: tuple[TuszRecording, ...],
    frozen: CompactEEGCNN,
    frozen_manifest: dict[str, Any],
    config: CompressionConfig,
) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Use fold-local teachers in train and the previously frozen CNN in dev."""
    rows = _partition(records, "dev")
    experiment = frozen_manifest["experiment"]
    seed = experiment["pipeline"]["seed"]
    pipeline = cnn_reference_pipeline(seed)
    threshold = float(experiment["threshold"])
    budget = config.max_window_mib * 1024**2
    points = _points(config.ratios)
    output: dict[str, bytes] = {}

    with cpu_reproducible(config.threads):
        train = _prepare(rows, pipeline, "train", budget, classical=False)
        if train.index_digest != frozen_manifest["window_indices"]["train"]:
            raise BenchmarkError("compression_frozen_train_index_changed")
        table = train.table
        folds = _grouped_folds(table.labels, table.groups, experiment["folds"], seed)
        y_tensor = torch.from_numpy(table.labels.astype(np.float32))
        n_train = len(table.labels)
        baseline = np.empty(n_train, dtype=float)
        baseline_ap = []
        candidates = {point.key: Measurements() for point in points}
        oofs = {point.key: np.empty(n_train, dtype=float) for point in points}
        aps: dict[str, list[float]] = {point.key: [] for point in points}
        curves: dict[str, list[dict[str, object]]] = {point.key: [] for point in points}

        for fold, (fit, held) in enumerate(folds):
            # Fixed teacher protocol: neither dev-selected weights nor a CNN
            # fitted on the full train cohort is used for a train scoring fold.
            teacher = fit_cnn(
                train.eeg,
                y_tensor,
                table.groups,
                fit,
                config=CNNConfig(
                    epochs=config.teacher_epochs, batch_size=config.batch_size
                ),
                learning_rate=0.001,
                seed=seed + fold,
                epochs=config.teacher_epochs,
            ).model
            original_scores = predict(teacher, train.eeg, config.batch_size, held)
            baseline[held] = original_scores
            baseline_ap.append(
                float(average_precision_score(table.labels[held], original_scores))
            )
            for point in points:
                model, curve = _learn(train, fit, point, config, seed + fold, teacher)
                if curve:
                    curves[point.key].append(curve)
                scores = _run_point(
                    train, held, teacher, point, config, model, candidates[point.key]
                )
                oofs[point.key][held] = scores
                aps[point.key].append(
                    float(average_precision_score(table.labels[held], scores))
                )

        baseline_mean = float(np.mean(baseline_ap))
        train_rows = {
            point.key: {
                **asdict(point),
                **candidates[point.key].summary(),
                "mean_fold_ap": float(np.mean(aps[point.key])),
                "mean_fold_ap_delta": float(np.mean(aps[point.key])) - baseline_mean,
                "fold_ap": aps[point.key],
                "fold_learning_curves": curves[point.key],
                "task": _score(table, oofs[point.key], threshold),
            }
            for point in points
        }
        selection = _panel(train_rows)
        front = pareto(train_rows)
        amortized_front = pareto(train_rows, rate="bits_per_sample_with_decoder")

        # Every preregistered point is described on dev; train selection is
        # finished and every learned dev codec is fitted before reading dev samples.
        models = {}
        all_train = np.arange(n_train)
        frozen.eval().requires_grad_(False)
        for point in points:
            model, curve = _learn(train, all_train, point, config, seed, frozen)
            models[point.key] = model
            if model is not None:
                output[f"{point.key}.tusz-ntae"] = model.to_bytes()
                output[f"{point.key}.tusz-ntad"] = model.to_bytes(decoder_only=True)
                train_rows[point.key]["all_train_refit"] = curve

        remaining = budget - train.eeg.numel() * train.eeg.element_size()
        dev = _prepare(rows, pipeline, "dev", remaining, classical=False)
        if (
            dev.index_digest != frozen_manifest["window_indices"]["dev"]
            or dev.table.montage != table.montage
        ):
            raise BenchmarkError("compression_frozen_dev_index_changed")
        dev_baseline = _score(
            dev.table,
            predict(frozen, dev.eeg, config.batch_size),
            threshold,
            bootstrap_seed=seed,
        )
        dev_rows = {}
        for point in points:
            stats = Measurements()
            scores = _run_point(
                dev,
                np.arange(len(dev.table.labels)),
                frozen,
                point,
                config,
                models[point.key],
                stats,
            )
            metrics = _score(dev.table, scores, threshold, bootstrap_seed=seed)
            dev_rows[point.key] = {
                **asdict(point),
                **stats.summary(),
                "task": metrics,
                "task_delta": _task_deltas(metrics, dev_baseline),
            }
        output["synthetic-reconstruction.tusz-compression.png"] = _synthetic_comparison(
            points, models
        )

    report = {
        "report_schema": "neurotrace-tusz-compression-v0.6",
        "config": asdict(config),
        "pipeline": asdict(pipeline),
        "threshold": threshold,
        "folds": _fold_summary(table, folds),
        "reference": {
            "dtype": "float32_le_microvolts",
            "window_shape": [2, 512],
            "window_float32_bytes": 4096,
            "source_edf_file_bytes": {
                split: sum(record.bytes for record in rows if record.split == split)
                for split in ("train", "dev")
            },
            "source_edf_file_bytes_are_not_a_matched_window_denominator": True,
        },
        "train_cv": {
            "baseline": _score(table, baseline, threshold),
            "baseline_mean_fold_ap": baseline_mean,
            "points": train_rows,
            "selected_by_achieved_stream_ratio": selection,
            "pareto": front,
            "pareto_with_decoder": amortized_front,
        },
        "dev": {"baseline": dev_baseline, "points": dev_rows},
        "peak_process_rss_bytes_linux": int(
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        )
        * 1024,
    }
    output["rate-curves.tusz-compression.png"] = _curves(report)
    return report, output
