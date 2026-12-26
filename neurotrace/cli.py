"""Command-line entry points for local research workflows."""

import argparse
import json
import os
import warnings
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from pathlib import Path

from .data import discover_chbmit, load_chbmit, synthetic_recordings
from .download import download_sample, read_checksums, verify_local
from .protocol import audit, save_report, verify_manifest
from .tusz_commands import COMMANDS, add_commands, run_command


def main(argv=None):
    parser = argparse.ArgumentParser(description="Research-only EEG baseline")
    sub = parser.add_subparsers(dest="command", required=True)
    add_commands(sub)
    demo = sub.add_parser("demo", help="Synthetic engineering smoke test")
    chb = sub.add_parser("chbmit", help="General seizure baseline on local CHB-MIT")
    inspect = sub.add_parser(
        "audit-chbmit", help="Validate local EDF and annotations without training"
    )
    tusz = sub.add_parser(
        "audit-tusz", help="Validate local TUSZ v2.0.6 and print aggregate JSON"
    )
    tusz.add_argument("--data", type=Path, required=True)
    tusz.add_argument(
        "--decode", action="store_true", help="Decode every available EDF"
    )
    tusz.add_argument(
        "--local-detail",
        action="store_true",
        help="Include small aggregate cells for private review",
    )
    tusz.add_argument(
        "--expect-private-manifest",
        type=Path,
        help="Replay against a private local manifest and verify file hashes",
    )
    dl = sub.add_parser(
        "download-chbmit", help="Download a limited public PhysioNet sample"
    )
    dl.add_argument("--data", type=Path, default=Path("data/chbmit"))
    dl.add_argument("--cases", nargs="+", default=[f"chb{i:02}" for i in range(1, 7)])
    dl.add_argument("--max-mb", type=int, default=1500)
    for p, d in [(demo, "synthetic"), (chb, "chbmit"), (inspect, "audit")]:
        if p is not demo:
            p.add_argument("--data", type=Path, required=True)
            p.add_argument("--reader", choices=["mne", "numpy"], default="mne")
            p.add_argument(
                "--checksums",
                type=Path,
                help="Verify every local summary and EDF against a trusted PhysioNet SHA256SUMS.txt",
            )
        p.add_argument("--out", type=Path, default=Path("artifacts") / d)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument(
            "--expect-manifest", type=Path, help="Require matching data and partitions"
        )
    args = parser.parse_args(argv)
    if args.command in COMMANDS:
        return run_command(args)
    if args.command == "audit-tusz":
        return _audit_tusz(args)
    if args.command == "download-chbmit":
        download_sample(args.data, args.cases, args.max_mb)
        return
    verify_file = None
    if args.command != "demo" and args.checksums:
        verify_file = partial(verify_local, checksums=read_checksums(args.checksums))
    records = (
        synthetic_recordings(args.seed)
        if args.command == "demo"
        else (
            load_chbmit(*entry, reader=args.reader)
            for entry in discover_chbmit(args.data, verify_file=verify_file)
        )
    )
    if args.command == "audit-chbmit":
        inventory = audit(records, args.seed)
        if args.expect_manifest:
            verify_manifest(inventory, args.expect_manifest)
        save_report(args.out / "manifest.json", inventory)
        print(
            json.dumps(
                {
                    "recordings": len(inventory["records"]),
                    "subjects": inventory["subjects"],
                    "events": sum(item["event_count"] for item in inventory["records"]),
                }
            )
        )
        return

    from .experiment import run

    report = run(records, args.out, args.seed, expected_manifest=args.expect_manifest)
    print(
        json.dumps(
            {k: v for k, v in report["metrics"].items() if k != "per_record"}, indent=2
        )
    )
    print(f"Report: {args.out / 'metrics.json'}")


def _audit_tusz(args: argparse.Namespace) -> int:
    from .tusz import TUSZDependencyError
    from .tusz_cohort import aggregate_summary, audit_tusz, verify_private_manifest

    # Only the fixed summary schema crosses the CLI boundary.
    with (
        open(os.devnull, "w", encoding="utf-8") as sink,
        redirect_stdout(sink),
        redirect_stderr(sink),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        try:
            result = audit_tusz(args.data, decode=args.decode)
            summary = aggregate_summary(
                result, min_patients=1 if args.local_detail else 5
            )
        except TUSZDependencyError:
            summary = {"status": "failed", "issues": {"mne_unavailable": 1}}
        except (OSError, ValueError):
            summary = {"status": "failed", "issues": {"inventory_unavailable": 1}}
        except KeyboardInterrupt:
            summary = {"status": "failed", "issues": {"interrupted": 1}}
        except Exception:
            # Unexpected library exceptions can contain original paths and identifiers.
            summary = {"status": "failed", "issues": {"validation_error": 1}}
        else:
            if result.ok and args.expect_private_manifest:
                try:
                    verify_private_manifest(result, args.expect_private_manifest)
                except KeyboardInterrupt:
                    summary["status"] = "failed"
                    summary["issues"]["interrupted"] = 1
                except Exception:
                    summary["status"] = "failed"
                    summary["issues"]["private_manifest_verification_failed"] = 1
    if summary["status"] != "ok" and summary.get("patient_split_overlap") is not True:
        summary["patient_split_overlap"] = None
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["status"] == "ok" else 1
