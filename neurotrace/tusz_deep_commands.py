"""Private local CLI for the optional PyTorch TUSZ workflow."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np

from .tusz_cohort import write_private_bytes
from .tusz_experiment import (
    BenchmarkError,
    ExperimentConfig,
    _grouped_folds,
    environment_versions,
)
from .tusz_pipeline import TuszWindowDataset, cnn_reference_pipeline

DEEP_COMMANDS = ("train-tusz-cnn", "benchmark-tusz-cnn", "audit-tusz-cnn")
_MANIFEST = "cnn.tusz-manifest.json"
_REPORT = "cnn.tusz-report.json"
_WEIGHTS = "cnn.tusz-weights"
_PLOT = "cnn.tusz-learning.png"


def add_deep_commands(sub: Any) -> None:
    for name, description in (
        (DEEP_COMMANDS[0], "Select epochs and train the CNN using train only"),
        (DEEP_COMMANDS[1], "Compare CNN and five classical families on train/dev"),
    ):
        parser = sub.add_parser(name, help=description)
        parser.add_argument("--data", required=True, type=Path)
        parser.add_argument(
            "--out", required=True, type=Path, help="New private run directory"
        )
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--folds", type=int, default=4)
        parser.add_argument("--epochs", type=int, default=25)
        parser.add_argument("--patience", type=int, default=4)
        parser.add_argument("--batch-size", type=int, default=32)
        parser.add_argument("--threads", type=int, default=2)
        parser.add_argument("--max-window-mib", type=int, default=512)
        if name == DEEP_COMMANDS[1]:
            parser.add_argument(
                "--svm-calibration",
                choices=("margin", "grouped-sigmoid"),
                default="margin",
            )
    audit = sub.add_parser(
        DEEP_COMMANDS[2], help="Audit CNN cohort headers or verify a private run"
    )
    audit.add_argument("--data", required=True, type=Path)
    audit.add_argument(
        "--run", type=Path, help="Verify a completed private run and source hashes"
    )
    audit.add_argument("--train-only", action="store_true")
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--folds", type=int, default=4)


def _torch_required() -> None:
    try:
        import torch  # noqa: F401
    except ImportError:
        raise BenchmarkError("cnn_requires_pytorch") from None


def _train(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_commands import _checked_audit, _encoded, _fingerprints

    if args.out.exists() or args.out.is_symlink():
        raise BenchmarkError("cnn_requires_new_output_directory")
    _torch_required()
    from .tusz_cnn import CNNConfig
    from .tusz_deep_experiment import run_deep_experiment

    benchmark = args.command == DEEP_COMMANDS[1]
    scope = ("train", "dev") if benchmark else ("train",)
    experiment = ExperimentConfig(
        cnn_reference_pipeline(args.seed),
        folds=args.folds,
        svm_calibration=getattr(args, "svm_calibration", "margin"),
    )
    config = CNNConfig(
        args.epochs, args.patience, args.batch_size, args.threads, args.max_window_mib
    )
    audit = _checked_audit(args.data, scope)
    snapshots = _fingerprints(audit, scope)
    report, manifest, weights, plot = run_deep_experiment(
        audit.recordings, experiment, config, benchmark=benchmark
    )
    if _fingerprints(_checked_audit(args.data, scope), scope) != snapshots:
        raise BenchmarkError("cnn_cohort_changed_during_run")

    files = {_WEIGHTS: weights, _REPORT: _encoded(report), _PLOT: plot}
    manifest["cohort_snapshots"] = snapshots
    manifest["scope"] = list(scope)
    manifest["files_sha256"] = {
        name: sha256(payload).hexdigest() for name, payload in files.items()
    }
    manifest["manifest_sha256"] = sha256(_encoded(manifest)).hexdigest()

    # Publish the manifest last. A failed publication leaves no completed run.
    args.out.mkdir(mode=0o700)
    created = []
    try:
        for name, payload in (*files.items(), (_MANIFEST, _encoded(manifest))):
            path = args.out / name
            write_private_bytes(path, payload)
            created.append(path)
    except BaseException:
        for path in created:
            path.unlink()
        args.out.rmdir()
        raise
    return {
        "status": "ok",
        "evaluation": "dev" if benchmark else "train_grouped_only",
        "selected_family": report["selected_family"],
        "artifacts": list(files) + [_MANIFEST],
    }


def _verify_artifacts(run: Path) -> dict[str, Any]:
    from .tusz_commands import _encoded

    manifest_path = run / _MANIFEST
    if manifest_path.is_symlink():
        raise BenchmarkError("cnn_manifest_invalid")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    digest = manifest.pop("manifest_sha256", None)
    if (
        sha256(_encoded(manifest)).hexdigest() != digest
        or manifest.get("schema") != "neurotrace-cnn-v1"
        or manifest.get("scope") not in (["train"], ["train", "dev"])
    ):
        raise BenchmarkError("cnn_manifest_invalid")
    _torch_required()
    from .tusz_cnn import ARCHITECTURE, INPUT_SHAPE, load_checkpoint

    if manifest.get("architecture") != ARCHITECTURE or manifest.get(
        "input_shape"
    ) != list(INPUT_SHAPE):
        raise BenchmarkError("cnn_manifest_invalid")
    file_hashes = manifest["files_sha256"]
    if set(file_hashes) != {_WEIGHTS, _PLOT, _REPORT}:
        raise BenchmarkError("cnn_manifest_invalid")
    for name, expected in file_hashes.items():
        path = run / name
        if path.is_symlink() or not path.is_file():
            raise BenchmarkError("cnn_artifact_changed")
        with path.open("rb") as stream:
            hasher = sha256()
            for chunk in iter(lambda: stream.read(1024**2), b""):
                hasher.update(chunk)
        if hasher.hexdigest() != expected:
            raise BenchmarkError("cnn_artifact_changed")
    with (run / _WEIGHTS).open("rb") as stream:
        load_checkpoint(stream.read(1024**2))
    return manifest


def _audit(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_commands import _checked_audit, _fingerprints

    manifest = _verify_artifacts(args.run) if args.run else None
    scope = (
        tuple(manifest["scope"])
        if manifest
        else (("train",) if args.train_only else ("train", "dev"))
    )
    values = manifest["experiment"] if manifest else None
    pipeline = cnn_reference_pipeline(
        values["pipeline"]["seed"] if values else args.seed
    )
    requested = values["folds"] if values else args.folds
    config = ExperimentConfig(pipeline, folds=requested)
    environment_matches = None
    if manifest:
        import torch

        if (
            json.loads(json.dumps(asdict(pipeline)))
            != manifest["experiment"]["pipeline"]
        ):
            raise BenchmarkError("cnn_manifest_config_changed")
        environment_matches = manifest["environment"] == {
            **environment_versions(),
            "torch": str(torch.__version__),
        }
    audit = _checked_audit(args.data, scope)
    if manifest and _fingerprints(audit, scope) != manifest["cohort_snapshots"]:
        raise BenchmarkError("cnn_cohort_snapshot_changed")

    splits: dict[str, Any] = {}
    for role in scope:
        dataset = TuszWindowDataset(audit.recordings, config.pipeline, split=role)
        rows = tuple(dataset.window(index) for index in range(len(dataset)))
        if manifest:
            from .tusz_deep_experiment import window_index_digest

            if window_index_digest(rows) != manifest["window_indices"][role]:
                raise BenchmarkError("cnn_window_index_changed")
        labels = np.asarray([row.label for row in rows])
        groups = np.asarray([row.patient for row in rows])
        counts = {
            "eligible_windows": len(rows),
            "positive_patients": len(set(groups[labels == 1])),
            "negative_patients": len(set(groups[labels == 0])),
            "dispositions": dict(dataset.window_counts),
            "unknown_combinations": dict(dataset.unknown_combinations),
        }
        if role == "train":
            counts["cnn_grouped_support"] = True
            try:
                folds = _grouped_folds(labels, groups, config.folds, pipeline.seed)
                counts["outer_folds"] = len(folds)
                for fit, _ in folds:
                    _grouped_folds(labels[fit], groups[fit], 3, pipeline.seed)
            except BenchmarkError:
                counts["cnn_grouped_support"] = False
        splits[role] = counts
    return {
        "status": "ok",
        "artifacts_verified": bool(manifest),
        "environment_matches": environment_matches,
        "input_shape": [2, 512],
        "splits": splits,
    }


def run_deep_command(args: argparse.Namespace) -> dict[str, Any]:
    return _audit(args) if args.command == DEEP_COMMANDS[2] else _train(args)
