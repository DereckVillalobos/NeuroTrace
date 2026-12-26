"""Synthetic checks for v0.4.1 audit, calibration and public projection."""

import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from test_tusz_experiment import generate

from neurotrace.cli import main
from neurotrace.tusz_experiment import BenchmarkError, _fit_scores
from neurotrace.tusz_export import public_metrics


class TestV041(unittest.TestCase):
    def test_unknown_reasons_partition_the_excluded_windows(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = generate(root, "train", "generatedtrain", 10)
            generate(root, "dev", "generateddev", 12)
            generate(root, "eval", "generatedeval", 14).write_bytes(
                b"unreadable in development"
            )
            header = (
                "# duration = 16 secs\nchannel,start_time,stop_time,label,confidence\n"
            )
            csv = train.with_suffix(".csv")
            binary = train.with_suffix(".csv_bi")
            csv.write_text(header + "FP1-F7,0,0.5,bckg,1\nFP1-F7,8,10,fnsz,1\n")
            binary.write_text(
                header + "TERM,4,8,seiz,1\nTERM,10,12,nesz,1\nTERM,12,16,bckg,1\n"
            )
            args = ["audit-tusz-windows", "--data", tmp, "--channels", "FP1-F7"]
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(args), 0)
            train_report = json.loads(output.getvalue())["splits"]["train"]
            self.assertEqual(train_report["unknown_fraction"], 0.75)
            self.assertEqual(
                train_report["unknown_combinations"],
                {
                    "annotation_gap+channel_background_only": 1,
                    "generic_seizure": 1,
                    "nonepileptic_uncertain+nonspecific_seizure": 1,
                },
            )
            self.assertEqual(
                train_report["sidecar_disagreement_seconds"],
                {
                    "csv_ictal_during_term_background": 0,
                    "csv_ictal_outside_term_ictal": 2,
                    "term_ictal_outside_csv_ictal": 4,
                },
            )
            binary.unlink()
            output = StringIO()
            with redirect_stdout(output):
                self.assertEqual(main(args), 0)
            sources = json.loads(output.getvalue())["splits"]["train"][
                "unknown_combinations"
            ]
            self.assertIn(
                "annotation_gap_missing_term+channel_background_missing_term", sources
            )

    def test_grouped_svm_calibration_refuses_insufficient_support(self):
        labels = np.tile([0, 1], 4)
        groups = np.repeat(np.arange(4), 2)
        signals = np.column_stack((labels, groups))
        args = ("svm", 0, 42, signals, labels, signals[:2])
        scores = _fit_scores(*args, groups, "grouped-sigmoid")
        self.assertTrue(np.all((scores > 0) & (scores < 1)))
        np.testing.assert_array_equal(
            scores, _fit_scores(*args, groups, "grouped-sigmoid")
        )
        with self.assertRaisesRegex(BenchmarkError, "insufficient_inner"):
            _fit_scores(*args, np.zeros(8), "grouped-sigmoid")

    def test_export_has_allowlist_and_masks_small_groups(self):
        report = {
            "report_schema": "neurotrace-tusz-v0.4.1",
            "eval": "never release this",
            "cohort_snapshots": "privatehash",
            "dev": {
                "window": {
                    "patients": 10,
                    "positive_patients": 5,
                    "negative_patients": 5,
                    "f1": 0.754,
                    "patient": "restrictedid",
                },
                "event": {
                    "positive_patients": 4,
                    "negative_patients": 8,
                    "auprc_grid": 0.9,
                },
            },
        }
        safe = public_metrics(report)
        self.assertEqual(safe["window"]["f1"], 0.75)
        self.assertIsNone(safe["event_fully_exposed"])
        self.assertNotIn("restricted", json.dumps(safe))
        self.assertNotIn("privatehash", json.dumps(safe))
        report["dev"]["window"]["patients"] = 9
        self.assertIsNone(public_metrics(report)["window"])
        with TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "report.json", Path(tmp) / "public.json"
            source.write_text(json.dumps(report))
            with redirect_stdout(StringIO()):
                self.assertEqual(
                    main(
                        [
                            "export-tusz-metrics",
                            "--report",
                            str(source),
                            "--out",
                            str(out),
                        ]
                    ),
                    0,
                )
                self.assertEqual(
                    main(
                        [
                            "export-tusz-metrics",
                            "--report",
                            str(source),
                            "--out",
                            str(out),
                        ]
                    ),
                    1,
                )
            self.assertEqual(json.loads(out.read_text()), public_metrics(report))

    def test_event_export_requires_support_for_rare_outcomes(self):
        dev = {
            "window": {"patients": 14, "positive_patients": 6, "negative_patients": 8},
            "event": {
                "positive_patients": 6,
                "negative_patients": 8,
                "sensitivity": 0.75,
                "f1": 0.816,
                "false_alarms_per_hour": 1.46,
                "auprc_grid": 1,
                "auprc_interpretable_as_ranking": False,
            },
            "patient_bootstrap": {"intervals": {}},
        }
        report = {"report_schema": "neurotrace-tusz-v0.4.1", "dev": dev}
        release = public_metrics(report)["event_fully_exposed"]
        self.assertEqual(release, {"sensitivity": 0.75, "auprc_grid": None})
        dev["patient_bootstrap"]["intervals"] = {
            "false_alarms_per_hour": [0.2, 2],
            "event_f1": [0.5, 0.9],
        }
        release = public_metrics(report)["event_fully_exposed"]
        self.assertEqual(release["f1"], 0.82)
        self.assertEqual(release["false_alarms_per_hour"], 1.5)
