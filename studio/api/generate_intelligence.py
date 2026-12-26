"""Build the fixed, aggregate-only synthetic research report. No corpus inputs."""

from dataclasses import dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import platform

import numpy as np
from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import (
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
import torch

from neurotrace import __version__ as engine_version
from neurotrace.data import Recording, synthetic_recordings
from neurotrace.eeg_autoencoder import load_model
from neurotrace.eeg_codec import decode, encode, reference_parameter
from neurotrace.eeg_compression_metrics import Measurements, pareto, roundtrip
from neurotrace.evaluation import evaluate
from neurotrace.features import eeg_window_features
from neurotrace.tusz_cnn import (
    CNNConfig,
    cpu_reproducible,
    fit_cnn,
    model_statistics,
    predict,
)
from neurotrace.tusz_experiment import _fit_scores
from neurotrace.windowing import window_layout

from .phase_b import FILTER_ORDER, FIXTURES, HIGH_HZ, LOW_HZ, verified_autoencoder

PLAN = {"fit": (8041, 12), "design": (8043, 6), "development": (8042, 8)}
FAMILIES = ("dummy", "logistic_regression", "random_forest", "svm", "gradient_boosting")
TARGETS = (2, 4, 8, 16, 32)
THRESHOLD = 0.5
EPOCHS = 8
BATCH_SIZE = 32
MODEL_SEED = 8040
LEARNING_RATE = 0.001


@dataclass
class Cohort:
    records: list[tuple[Recording, np.ndarray, np.ndarray]]
    samples: np.ndarray
    labels: np.ndarray
    groups: np.ndarray


def cohort(role: str) -> Cohort:
    seed, count = PLAN[role]
    records, blocks, groups = [], [], []
    for record in synthetic_recordings(seed=seed, subjects=count):
        width, labels, times = window_layout(record, 4.0)
        blocks.append(record.eeg_uv[:2].reshape(2, -1, width).transpose(1, 0, 2))
        groups.extend([f"{role}/{record.subject}"] * len(labels))
        records.append((record, labels, times))
    return Cohort(
        records,
        np.ascontiguousarray(np.concatenate(blocks)),
        np.concatenate([labels for _, labels, _ in records]),
        np.asarray(groups),
    )


def metrics(split: Cohort, scores: np.ndarray) -> dict:
    parts = []
    cursor = 0
    for record, labels, times in split.records:
        last = cursor + len(labels)
        parts.append((record, labels, times, scores[cursor:last]))
        cursor = last
    result = evaluate(parts, THRESHOLD)
    result.pop("per_record")
    return result


def classification(split: Cohort, scores: np.ndarray) -> dict:
    precision, recall, _ = precision_recall_curve(split.labels, scores)
    fpr, tpr, _ = roc_curve(split.labels, scores, drop_intermediate=False)
    return {
        "metrics": metrics(split, scores),
        "roc_auc": float(roc_auc_score(split.labels, scores)),
        "confusion": confusion_matrix(
            split.labels, scores >= THRESHOLD, labels=[0, 1]
        ).tolist(),
        "pr": {"x": recall[::-1].tolist(), "y": precision[::-1].tolist()},
        "roc": {"x": fpr.tolist(), "y": tpr.tolist()},
    }


def codec_suite(split: Cohort, classifier, model_artifact) -> dict:
    rows = {}
    settings = [
        ("zlib", None),
        *[(codec, target) for codec in ("uniform", "haar") for target in TARGETS],
        ("autoencoder", 8),
    ]
    for codec, target in settings:
        parameter = reference_parameter(codec, target or 8)
        compression = Measurements()
        model = None
        if codec == "autoencoder":
            model, _, compression.decoder_bytes, compression.full_model_bytes = (
                model_artifact
            )
        # Match Studio's complete, one-window bitstreams, including their headers.
        restored = np.concatenate(
            [
                roundtrip(
                    window[None],
                    codec,
                    parameter,
                    model,
                    compression,
                    profile_allocation=False,
                )
                for window in split.samples
            ]
        )
        key = codec if target is None else f"{codec}-{target}"
        rows[key] = {
            "codec": codec,
            "target": target,
            "parameter": parameter,
            "compression": compression.summary(),
            "detection": metrics(
                split, predict(classifier, torch.from_numpy(restored), BATCH_SIZE)
            ),
        }
    return rows


def diagnose(split: Cohort, artifact) -> dict:
    model, digest, _, _ = artifact
    train = np.concatenate(
        [record.eeg_uv[:2] for record in synthetic_recordings(seed=43, subjects=3)],
        axis=1,
    )
    fit_rms = np.sqrt(np.mean(np.square(train.astype(np.float64)), axis=1))
    decoder = load_model(model.to_bytes(decoder_only=True))
    witness = encode(split.samples[:1], "autoencoder", 8, model)
    decoder_matches = np.array_equal(decode(witness, model), decode(witness, decoder))
    # Filter full design records before splitting, exactly as Studio's Explorer does.
    sos = butter(
        FILTER_ORDER, [LOW_HZ, HIGH_HZ], btype="bandpass", fs=128, output="sos"
    )
    filtered = np.concatenate(
        [
            sosfiltfilt(sos, record.eeg_uv[:2], axis=-1)
            .astype(np.float32)
            .reshape(2, -1, 512)
            .transpose(1, 0, 2)
            for record, _, _ in split.records
        ]
    )
    conditions = {}
    for label, samples in (("raw", split.samples), ("bandpass", filtered)):
        summary = Measurements()
        restored = roundtrip(
            samples, "autoencoder", 8, model, summary, profile_allocation=False
        )
        latent = np.frombuffer(model.encode_latents(samples), dtype=np.int8)
        values = summary.summary()
        conditions[label] = {
            "rmse_uv": values["rmse_uv"],
            "prd_percent": values["prd_percent"],
            "zero_reference_rmse_uv": float(
                np.sqrt(np.mean(np.square(samples.astype(np.float64))))
            ),
            "reconstruction_rms_uv": float(
                np.sqrt(np.mean(np.square(restored.astype(np.float64))))
            ),
            "input_channel_rms_uv": np.sqrt(
                np.mean(np.square(samples.astype(np.float64)), axis=(0, 2))
            ).tolist(),
            "saturated_latent_percent": float(
                100 * np.mean((latent == -127) | (latent == 127))
            ),
            "band_fraction_mae": values["band_fraction_mae"],
        }
    return {
        "artifact_sha256": digest,
        "decoder_exact_match": bool(decoder_matches),
        "training_seed": 43,
        "training_windows": 90,
        "training_epochs": 2,
        "artifact_rms_uv": list(model.scales_uv),
        "recomputed_training_rms_uv": fit_rms.tolist(),
        "normalization_matches": bool(np.allclose(model.scales_uv, fit_rms, rtol=1e-6)),
        "conditions": conditions,
    }


def build_report() -> dict:
    fit, design, dev = (cohort(role) for role in ("fit", "design", "development"))
    assert not (
        set(fit.groups) & set(dev.groups)
        or set(fit.groups) & set(design.groups)
        or set(design.groups) & set(dev.groups)
    )
    x_fit = eeg_window_features(fit.samples, 128)
    x_dev = eeg_window_features(dev.samples, 128)
    models = {
        family: classification(
            dev, _fit_scores(family, 0, MODEL_SEED, x_fit, fit.labels, x_dev)
        )
        for family in FAMILIES
    }
    artifact = verified_autoencoder()
    if artifact is None:
        raise RuntimeError(
            "A verified synthetic autoencoder is required to reproduce the complete report"
        )
    with cpu_reproducible(1):
        features = torch.from_numpy(fit.samples)
        trained = fit_cnn(
            features,
            torch.from_numpy(fit.labels.astype(np.float32)),
            fit.groups,
            np.arange(len(fit.labels)),
            config=CNNConfig(epochs=EPOCHS, batch_size=BATCH_SIZE, threads=1),
            learning_rate=LEARNING_RATE,
            seed=MODEL_SEED,
            epochs=EPOCHS,
        )
        models["cnn"] = {
            **classification(
                dev, predict(trained.model, torch.from_numpy(dev.samples), BATCH_SIZE)
            ),
            "learning_curve": trained.learning_curve,
            "architecture": model_statistics(trained.model),
        }
        sets = {}
        for role, split in (("design", design), ("development", dev)):
            sets[role] = {
                "baseline": metrics(
                    split,
                    predict(trained.model, torch.from_numpy(split.samples), BATCH_SIZE),
                ),
                "points": codec_suite(split, trained.model, artifact),
            }
        diagnostic = diagnose(design, artifact)
    design_points = sets["design"]["points"]
    fronts = {}
    for rate in ("bits_per_sample", "bits_per_sample_with_decoder"):
        # Reuse engine dominance using two varying objectives only; other coordinates
        # are fixed because detector performance and timings are reported separately.
        fronts[rate] = pareto(
            {
                key: {
                    rate: point["compression"][rate],
                    "rmse_uv": point["compression"]["rmse_uv"],
                    "mean_fold_ap": 0,
                    "encode_ms_per_window_p50": 0,
                    "decode_ms_per_window_p50": 0,
                }
                for key, point in design_points.items()
            },
            rate=rate,
        )
    return {
        "schema": 1,
        "experiment": "synthetic-grouped-v08",
        "mode": "synthetic",
        "source": "precomputed",
        "engine_version": engine_version,
        "environment": {
            "python": platform.python_version(),
            **{p: version(p) for p in ("numpy", "scipy", "scikit-learn", "torch")},
        },
        "protocol": {
            "groups": {
                role: {
                    "seed": PLAN[role][0],
                    "groups": len(set(split.groups)),
                    "windows": len(split.labels),
                    "positives": int(split.labels.sum()),
                }
                for role, split in (
                    ("fit", fit),
                    ("design", design),
                    ("development", dev),
                )
            },
            "model_seed": MODEL_SEED,
            "classifier_option": 0,
            "threshold": THRESHOLD,
            "cnn_epochs": EPOCHS,
            "cnn_learning_rate": LEARNING_RATE,
            "cnn_batch_size": BATCH_SIZE,
            "rate_hz": 128,
            "channel_names": ["sim-0", "sim-1"],
            "window_s": 4,
            "codec_targets": TARGETS,
            "detector": "cnn",
            "calibration": "none",
        },
        "models": models,
        "compression": sets,
        "design_pareto": fronts,
        "autoencoder_audit": diagnostic,
    }


def main() -> None:
    report = build_report()
    payload = (
        json.dumps(report, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()
    (FIXTURES / "research-v08.json").write_bytes(payload)
    (FIXTURES / "research-v08.sha256").write_text(sha256(payload).hexdigest() + "\n")


if __name__ == "__main__":
    main()
