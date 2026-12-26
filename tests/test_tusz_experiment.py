"""End-to-end CPU benchmarks and freeze checks on generated EDF files."""

import json
import stat
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from test_tusz import write_synthetic_edf
from test_tusz_controls import sidecars

from neurotrace.cli import main
from neurotrace.tusz_cohort import _read_record, aggregate_summary, audit_tusz
from neurotrace.tusz_experiment import (
    BenchmarkError,
    ExperimentConfig,
    _grouped_folds,
    frozen_config,
    run_experiment,
)
from neurotrace.tusz_pipeline import PipelineConfig


def generate(root, split, patient, amplitude):
    path = sidecars(root, split, patient)
    write_synthetic_edf(
        path,
        (("EEG FP1-REF", "uV", 128, 0), ("EEG F7-REF", "uV", 128, 0)),
        records=16,
    )
    header = path.read_bytes()[:768]
    time = np.arange(2048) / 128
    signal = np.concatenate(
        [
            amplitude * np.sin(2 * np.pi * tone * time[index * 512 : (index + 1) * 512])
            for index, tone in enumerate((11, 3, 9, 7))
        ]
    )
    values = np.zeros((16, 2, 128), dtype="<i2")
    values[:, 0, :] = signal.round().astype("<i2").reshape(16, 128)
    path.write_bytes(header + values.tobytes())
    rows = "TERM,0,4,bckg,1\nTERM,4,8,absz,1\nTERM,8,12,tcsz,1\nTERM,12,16,fnsz,1\n"
    prefix = "# duration = 16 secs\nchannel,start_time,stop_time,label,confidence\n"
    path.with_suffix(".csv").write_text(prefix + rows.replace("TERM", "FP1-F7"))
    path.with_suffix(".csv_bi").write_text(prefix + rows)
    return path


class TestExperimentDesign(unittest.TestCase):
    def test_grouped_folds_reduce_and_keep_both_classes(self):
        labels = np.tile([0, 1], 3)
        groups = np.repeat(["subject-a", "subject-b", "subject-c"], 2)
        folds = _grouped_folds(labels, groups, requested=4, seed=42)
        self.assertEqual(len(folds), 3)
        for fit, validation in folds:
            self.assertFalse(set(groups[fit]) & set(groups[validation]))
            self.assertEqual(set(labels[validation]), {0, 1})
        with self.assertRaisesRegex(BenchmarkError, "insufficient_grouped"):
            _grouped_folds(
                np.array([1, 1, 0, 0]), np.array(["p", "p", "q", "r"]), 4, 42
            )

    def test_non_overlapping_benchmark_and_environment_checks(self):
        with self.assertRaisesRegex(ValueError, "disjoint"):
            ExperimentConfig(PipelineConfig(("FP1-F7",), stride_seconds=2))
        with self.assertRaisesRegex(ValueError, "version differs"):
            frozen_config({"schema": 9})
        with self.assertRaisesRegex(ValueError, "official partition"):
            run_experiment([], ExperimentConfig(PipelineConfig(("FP1-F7",))))


class TestDurationAudit(unittest.TestCase):
    def test_raw_and_reconciled_durations_remain_distinct(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = generate(root, "train", "synthduration", 20)
            prefix = (
                "# duration = 16 secs\nchannel,start_time,stop_time,label,confidence\n"
            )
            path.with_suffix(".csv").write_text(
                prefix + "FP1-F7,0,16,bckg,1\nFP1-F7,1,2,absz,1\n"
            )
            path.with_suffix(".csv_bi").write_text(
                prefix + "TERM,0,0.1,bckg,1\nTERM,1,2,seiz,1\n"
            )
            classes = aggregate_summary(audit_tusz(root), min_patients=1)["splits"][
                "train"
            ]["classes"]
            self.assertEqual(classes["bckg"]["timeline_minutes"], 0.0)
            self.assertEqual(classes["bckg"]["timeline_seconds"], 0.1)
            self.assertEqual(classes["bckg"]["csv_seconds"], 16)
            self.assertEqual(classes["bckg"]["csv_bi_seconds"], 0.1)
            self.assertEqual(classes["seiz"]["timeline_seconds"], 0)
            self.assertEqual(classes["seiz"]["csv_bi_seconds"], 1)
            self.assertEqual(classes["absz"]["timeline_seconds"], 1)


@unittest.skipUnless(find_spec("mne"), "Optional MNE EDF support")
class TestBenchmarkCli(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.train = [
            generate(self.root, "train", f"synthtrain{i}", 20 + i) for i in range(4)
        ]
        self.dev = generate(self.root, "dev", "synthdev", 40)
        self.eval = generate(self.root, "eval", "syntheval", 55)
        self.report = self.root / "development.tusz-report.json"
        self.recipe = self.root / "frozen.tusz-manifest.json"
        self.final = self.root / "final.tusz-report.json"

    def cli(self, command, *extra):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            code = main(
                [
                    command,
                    "--data",
                    str(self.root),
                    "--recipe",
                    str(self.recipe),
                    *extra,
                ]
            )
        self.assertEqual(stderr.getvalue(), "")
        self.assertNotIn("synthtrain", stdout.getvalue())
        return code, json.loads(stdout.getvalue())

    def test_real_feature_path_on_synthetic_edf_and_frozen_eval(self):
        eval_contents = self.eval.read_bytes()
        self.eval.write_bytes(b"invalid recording excluded from development")
        with patch("neurotrace.tusz_cohort._read_record", wraps=_read_record) as reader:
            code, summary = self.cli(
                "benchmark-tusz",
                "--channels",
                "FP1-F7",
                "--folds",
                "2",
                "--report",
                str(self.report),
            )
        self.assertEqual(code, 0, summary)
        self.assertNotIn("eval", {call.args[0].split for call in reader.call_args_list})

        first_recipe = self.recipe
        self.recipe = self.root / "replay.tusz-manifest.json"
        replay = self.root / "replay.tusz-report.json"
        code, summary = self.cli(
            "benchmark-tusz",
            "--channels",
            "FP1-F7",
            "--folds",
            "2",
            "--report",
            str(replay),
        )
        self.assertEqual(code, 0, summary)
        self.assertEqual(replay.read_bytes(), self.report.read_bytes())
        self.assertEqual(self.recipe.read_bytes(), first_recipe.read_bytes())
        self.recipe = first_recipe

        self.assertEqual(stat.S_IMODE(self.recipe.stat().st_mode), 0o600)
        report = json.loads(self.report.read_text())
        self.assertEqual(len(report["train_models"]), 5)
        self.assertEqual(len(report["train_folds"]), 2)
        self.assertIn("auprc_grid", report["dev"]["event"])
        self.assertEqual(report["dev"]["window_dispositions"]["unknown"], 1)
        self.assertEqual(report["dev"]["window_dispositions"]["other_seizure"], 1)
        recipe = json.loads(self.recipe.read_text())
        self.assertEqual(len(recipe["training_snapshot"]), 64)
        self.eval.write_bytes(eval_contents)
        with patch("neurotrace.tusz_cohort._read_record", wraps=_read_record) as reader:
            code, summary = self.cli("evaluate-tusz-final", "--report", str(self.final))
        self.assertEqual(code, 0, summary)
        self.assertNotIn("dev", {call.args[0].split for call in reader.call_args_list})
        self.assertIn("eval", json.loads(self.final.read_text()))
        self.eval.write_bytes(self.dev.read_bytes())
        code, summary = self.cli(
            "evaluate-tusz-final",
            "--report",
            str(self.root / "duplicate.tusz-report.json"),
        )
        self.assertEqual(code, 1)
        self.assertEqual(summary["issue"], "eval_edf_matches_dev")
        self.eval.write_bytes(eval_contents)
        original = self.recipe.read_bytes()
        recipe["option"] += 1
        self.recipe.write_text(json.dumps(recipe))
        with patch("neurotrace.tusz_cohort._read_record") as reader:
            code, summary = self.cli(
                "evaluate-tusz-final",
                "--report",
                str(self.root / "changed.tusz-report.json"),
            )
        self.assertEqual(code, 1)
        self.assertEqual(summary["issue"], "frozen_recipe_changed")
        reader.assert_not_called()
        self.recipe.write_bytes(original)
        # Change only a source byte while retaining valid EDF geometry.
        with self.train[0].open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\x01")
        with patch("neurotrace.tusz_cohort._read_record", wraps=_read_record) as reader:
            code, summary = self.cli(
                "evaluate-tusz-final",
                "--report",
                str(self.root / "another.tusz-report.json"),
            )
        self.assertEqual(code, 1)
        self.assertEqual(summary["issue"], "frozen_training_snapshot_changed")
        self.assertNotIn("eval", {call.args[0].split for call in reader.call_args_list})

    def test_label_preflight_opens_headers_only(self):
        output = StringIO()
        with (
            redirect_stdout(output),
            patch("neurotrace.tusz_pipeline.read_eeg") as decode,
            patch("neurotrace.tusz_cohort._read_record", wraps=_read_record) as reader,
        ):
            status = main(
                [
                    "audit-tusz-windows",
                    "--data",
                    str(self.root),
                    "--channels",
                    "FP1-F7",
                    "--mixed-policy",
                    "drop",
                ]
            )
        self.assertEqual(status, 0)
        self.assertNotIn("eval", {call.args[0].split for call in reader.call_args_list})
        decode.assert_not_called()
        counts = json.loads(output.getvalue())["splits"]["train"]
        self.assertEqual(counts["positive_patients"], 4)
        self.assertEqual(counts["eligible_windows"], 12)
        self.assertEqual(counts["excluded_seconds"], 16)
