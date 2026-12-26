"""Local CLI orchestration for control selection and frozen EEG benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import warnings
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .eeg_codec import CodecError
from .eeg_compression_commands import (
    COMPRESSION_COMMANDS,
    add_compression_commands,
    run_compression_command,
)
from .tusz_cohort import CohortAudit, audit_tusz, private_manifest, write_private_bytes
from .tusz_deep_commands import DEEP_COMMANDS, add_deep_commands, run_deep_command

if TYPE_CHECKING:
    from .tusz_pipeline import PipelineConfig

COMMANDS = (
    "select-tusz-controls",
    "benchmark-tusz",
    "evaluate-tusz-final",
    "audit-tusz-windows",
    "export-tusz-metrics",
    *DEEP_COMMANDS,
    *COMPRESSION_COMMANDS,
)


def _window_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--channels", required=True, nargs="+")
    parser.add_argument("--window-seconds", type=float, default=4.0)
    parser.add_argument(
        "--mixed-policy", choices=("drop", "threshold"), default="threshold"
    )
    parser.add_argument("--min-absence-fraction", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)


def add_commands(sub) -> None:
    select = sub.add_parser(
        COMMANDS[0], help="Simulate a selective control download locally"
    )
    select.add_argument("--data", required=True, type=Path)
    for split, background, other in (("train", 8, 8), ("dev", 4, 4)):
        select.add_argument(f"--{split}-background", type=int, default=background)
        select.add_argument(f"--{split}-other", type=int, default=other)
    select.add_argument("--window-seconds", type=float, default=4.0)
    select.add_argument("--seed", type=int, default=42)
    select.add_argument(
        "--size-inventory", type=Path, help="Optional private JSON of exact EDF sizes"
    )
    select.add_argument("--estimated-bytes-per-second", type=int, default=65536)
    select.add_argument(
        "--max-mib",
        type=float,
        help="Reject a plan whose simulated size exceeds this cap",
    )
    select.add_argument("--manifest", type=Path)
    select.add_argument("--files-from", type=Path)
    select.add_argument("--prior-plan", type=Path, action="append", default=[])

    develop = sub.add_parser(
        COMMANDS[1], help="Grouped train comparison and independent dev scoring"
    )
    _window_arguments(develop)
    develop.add_argument("--folds", type=int, default=4)
    develop.add_argument("--threshold", type=float, default=0.5)
    develop.add_argument(
        "--svm-calibration", choices=("margin", "grouped-sigmoid"), default="margin"
    )
    develop.add_argument("--report", required=True, type=Path)
    develop.add_argument("--recipe", required=True, type=Path)

    final = sub.add_parser(
        COMMANDS[2], help="Explicit final scoring of a previously frozen recipe"
    )
    final.add_argument("--data", required=True, type=Path)
    final.add_argument("--recipe", required=True, type=Path)
    final.add_argument("--report", required=True, type=Path)
    preflight = sub.add_parser(
        COMMANDS[3],
        help="Count eligible train and dev windows without decoding signals",
    )
    _window_arguments(preflight)
    export = sub.add_parser(
        COMMANDS[4], help="Export a privacy-filtered development summary"
    )
    export.add_argument("--report", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    add_deep_commands(sub)
    add_compression_commands(sub)


def _encoded(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def _control(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_controls import ControlConfig, select_controls, write_control_plan

    if bool(args.manifest) != bool(args.files_from):
        raise ValueError("Both private output paths are required")
    if args.max_mib is not None and (not isfinite(args.max_mib) or args.max_mib <= 0):
        raise ValueError("Invalid transfer limit")
    config = ControlConfig(
        train_background=args.train_background,
        train_other=args.train_other,
        dev_background=args.dev_background,
        dev_other=args.dev_other,
        seed=args.seed,
        window_seconds=args.window_seconds,
        estimated_bytes_per_second=args.estimated_bytes_per_second,
    )
    plan = select_controls(
        args.data,
        config,
        size_inventory=args.size_inventory,
        prior_plans=tuple(args.prior_plan),
    )
    summary = plan.summary()
    if not plan.controls:
        return {"status": "failed", "issue": "no_eligible_controls", **summary}
    if (
        args.max_mib is not None
        and summary["transfer_size_bytes"] > args.max_mib * 1024**2
    ):
        return {
            "status": "failed",
            "issue": "simulated_transfer_exceeds_budget",
            **summary,
        }
    if args.manifest:
        write_control_plan(plan, args.manifest, args.files_from)
    return {"status": "ok", "private_plan_written": bool(args.manifest), **summary}


def _checked_audit(root: Path, splits: tuple[str, ...]) -> CohortAudit:
    audit = audit_tusz(root, splits=splits)
    if not audit.ok or audit.leakage_patients != 0:
        raise ValueError("Cohort audit or official partition isolation failed")
    return audit


def _pipeline_config(args: argparse.Namespace) -> PipelineConfig:
    from .tusz_pipeline import PipelineConfig

    return PipelineConfig(
        tuple(args.channels),
        window_seconds=args.window_seconds,
        stride_seconds=args.window_seconds,
        mixed_policy=args.mixed_policy,
        min_absence_fraction=args.min_absence_fraction,
        seed=args.seed,
        exclude_nonspecific=True,
    )


def _windows(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_pipeline import TuszWindowDataset

    splits = ("train", "dev")
    audit = _checked_audit(args.data, splits)
    config = _pipeline_config(args)
    report = {}
    for split in splits:
        records = [item for item in audit.recordings if item.split == split]
        dataset = TuszWindowDataset(records, config, split=split)
        patients: dict[int, set[str]] = {0: set(), 1: set()}
        for i in range(len(dataset)):
            window = dataset.window(i)
            patients[window.label].add(window.patient)
        scored = len(dataset) * config.window_samples / config.target_sfreq
        grid_count = sum(dataset.window_counts.values())
        edf_seconds = sum(item.info.duration for item in records)
        disagreements: Counter[str] = Counter()
        for item in records:
            disagreements.update(dict(item.source_disagreements))
        report[split] = {
            "dispositions": dict(sorted(dataset.window_counts.items())),
            "eligible_windows": len(dataset),
            "positive_patients": len(patients[1]),
            "negative_patients": len(patients[0]),
            "grid_windows": grid_count,
            "unknown_fraction": dataset.window_counts["unknown"] / grid_count
            if grid_count
            else None,
            "unknown_combinations": dict(sorted(dataset.unknown_combinations.items())),
            "annotation_sources": dict(
                sorted(Counter(item.annotation_source for item in records).items())
            ),
            "sidecar_disagreement_seconds": {
                key: round(value, 6) for key, value in sorted(disagreements.items())
            },
            "outside_complete_windows_seconds": round(
                max(
                    0.0,
                    edf_seconds
                    - grid_count * config.window_samples / config.target_sfreq,
                ),
                6,
            ),
            "scored_seconds": scored,
            "excluded_seconds": round(max(0.0, edf_seconds - scored), 6),
        }
    return {"status": "ok", "splits": report}


def _fingerprints(audit: CohortAudit, splits: tuple[str, ...]) -> dict[str, Any]:
    scoped = replace(
        audit,
        entries=tuple(
            entry
            for entry in audit.entries
            if entry.split in splits and entry.sidecar(".edf")
        ),
    )
    manifest = private_manifest(scoped)
    fingerprints = {}
    for split in splits:
        items = [entry for entry in manifest["entries"] if entry["split"] == split]
        fingerprints[split] = {
            "snapshot": sha256(_encoded(items)).hexdigest(),
            "edf_sha256": sorted(entry["files"][".edf"] for entry in items),
        }
    return fingerprints


def _develop(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_experiment import ExperimentConfig, run_experiment

    if (
        args.report.resolve() == args.recipe.resolve()
        or args.report.exists()
        or args.recipe.exists()
    ):
        raise ValueError("Expected distinct new private artifact paths")
    config = ExperimentConfig(
        _pipeline_config(args), args.folds, args.threshold, args.svm_calibration
    )
    audit = _checked_audit(args.data, ("train", "dev"))
    fingerprints = _fingerprints(audit, ("train", "dev"))
    report, recipe = run_experiment(audit.recordings, config)
    current = _checked_audit(args.data, ("train", "dev"))
    if _fingerprints(current, ("train", "dev")) != fingerprints:
        raise ValueError("Train or dev changed during the benchmark")
    recipe["training_snapshot"] = fingerprints["train"]["snapshot"]
    recipe["development_edf_sha256"] = fingerprints["dev"]["edf_sha256"]
    recipe["recipe_sha256"] = sha256(_encoded(recipe)).hexdigest()
    report["cohort_snapshots"] = fingerprints
    report["recipe_sha256"] = recipe["recipe_sha256"]
    write_private_bytes(args.recipe, _encoded(recipe))
    try:
        write_private_bytes(args.report, _encoded(report))
    except BaseException:
        args.recipe.unlink()
        raise
    return {
        "status": "ok",
        "selected_family": report["selected_family"],
        "evaluation": "dev",
    }


def _final(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_experiment import evaluate_frozen, frozen_config

    if args.report.exists() or args.report.resolve() == args.recipe.resolve():
        raise ValueError("Expected a new report path")
    recipe = json.loads(args.recipe.read_text(encoding="utf-8"))
    expected = recipe.pop("recipe_sha256", None)
    if sha256(_encoded(recipe)).hexdigest() != expected:
        return {"status": "failed", "issue": "frozen_recipe_changed"}
    frozen_config(recipe)
    train = _checked_audit(args.data, ("train",))
    frozen_train = recipe["training_snapshot"]
    if _fingerprints(train, ("train",))["train"]["snapshot"] != frozen_train:
        return {"status": "failed", "issue": "frozen_training_snapshot_changed"}
    held = _checked_audit(args.data, ("eval",))
    combined = replace(held, recordings=train.recordings + held.recordings)
    snapshots = _fingerprints(combined, ("train", "eval"))
    if snapshots["train"]["snapshot"] != frozen_train:
        return {"status": "failed", "issue": "frozen_training_snapshot_changed"}
    if set(snapshots["eval"]["edf_sha256"]).intersection(
        recipe["development_edf_sha256"]
    ):
        return {"status": "failed", "issue": "eval_edf_matches_dev"}
    report = evaluate_frozen(combined.recordings, recipe)
    current = _checked_audit(args.data, ("train", "eval"))
    if _fingerprints(current, ("train", "eval")) != snapshots:
        raise ValueError("Train or eval changed during scoring")
    report["cohort_snapshots"] = snapshots
    report["recipe_sha256"] = expected
    write_private_bytes(args.report, _encoded(report))
    return {"status": "ok", "evaluation": "eval"}


def _export(args: argparse.Namespace) -> dict[str, Any]:
    from .tusz_export import public_metrics

    summary = public_metrics(json.loads(args.report.read_text(encoding="utf-8")))
    write_private_bytes(args.out, _encoded(summary))
    return {
        "status": "ok",
        "any_metrics_released": bool(
            summary["window"] or summary["event_fully_exposed"]
        ),
    }


def run_command(args: argparse.Namespace) -> int:
    from .tusz import TUSZError
    from .tusz_experiment import BenchmarkError

    actions = dict(zip(COMMANDS, (_control, _develop, _final, _windows, _export)))
    actions.update(dict.fromkeys(DEEP_COMMANDS, run_deep_command))
    actions.update(dict.fromkeys(COMPRESSION_COMMANDS, run_compression_command))
    # Private paths in third-party errors are excluded from the process output.
    with (
        open(os.devnull, "w", encoding="utf-8") as sink,
        redirect_stdout(sink),
        redirect_stderr(sink),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        try:
            summary = actions[args.command](args)
        except BenchmarkError as error:
            summary = {"status": "failed", "issue": str(error)}
        except CodecError:
            summary = {
                "status": "failed",
                "issue": "invalid_compression_input_or_configuration",
            }
        except TUSZError:
            summary = {
                "status": "failed",
                "issue": "signal_or_annotation_validation_failed",
            }
        except KeyboardInterrupt:
            summary = {"status": "failed", "issue": "interrupted"}
        except Exception:
            summary = {
                "status": "failed",
                "issue": args.command.replace("-", "_") + "_failed",
            }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "ok" else 1
