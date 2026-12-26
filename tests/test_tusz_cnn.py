"""Synthetic CPU CNN contract, patient isolation, and full CLI benchmarks."""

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
from neurotrace.tusz_cohort import _read_record, audit_tusz
from neurotrace.tusz_experiment import BenchmarkError, ExperimentConfig

if find_spec("torch"):
    import torch

    from neurotrace.tusz_cnn import (
        CNNConfig,
        CompactEEGCNN,
        checkpoint_bytes,
        cpu_reproducible,
        fit_cnn,
        load_checkpoint,
        predict,
    )
    from neurotrace.tusz_deep_experiment import run_deep_experiment
    from neurotrace.tusz_pipeline import cnn_reference_pipeline


def generated(root: Path, split: str, patient: str, amplitude: int) -> Path:
    path = sidecars(root, split, patient)
    write_synthetic_edf(
        path,
        tuple(
            (f"EEG {label}-REF", "uV", 128, 0) for label in ("FP1", "F7", "FP2", "F8")
        ),
        records=16,
    )
    header = path.read_bytes()[:1280]
    time = np.arange(512) / 128
    waveforms = [
        np.concatenate(
            [amplitude * np.sin(2 * np.pi * hz * time + phase) for hz in (10, 3, 15, 7)]
        ).reshape(16, 128)
        for phase in (0.0, 0.5)
    ]
    payload = np.zeros((16, 4, 128), dtype="<i2")
    payload[:, 0] = np.rint(waveforms[0]).astype("<i2")
    payload[:, 2] = np.rint(waveforms[1]).astype("<i2")
    path.write_bytes(header + payload.tobytes())
    rows = "TERM,0,4,bckg,1\nTERM,4,8,absz,1\nTERM,8,12,tcsz,1\nTERM,12,16,seiz,1\n"
    prefix = "# duration = 16 secs\nchannel,start_time,stop_time,label,confidence\n"
    path.with_suffix(".csv").write_text(prefix + rows.replace("TERM", "FP1-F7"))
    path.with_suffix(".csv_bi").write_text(prefix + rows)
    return path


@unittest.skipUnless(find_spec("torch"), "Optional PyTorch")
class TestCNN(unittest.TestCase):
    def test_model_shape_numeric_checkpoint_and_cpu(self):
        with cpu_reproducible(1):
            model = CompactEEGCNN()
            x = torch.zeros(3, 2, 512)
            self.assertEqual(tuple(model(x).shape), (3,))
            with self.assertRaises(ValueError):
                model(torch.zeros(1, 512, 2))
            raw = checkpoint_bytes(model)
            self.assertLess(len(raw), 64 * 1024)
            np.testing.assert_array_equal(
                predict(model, x, 2), predict(load_checkpoint(raw), x, 2)
            )
            for invalid in (
                raw[:-1],
                np.asarray([np.nan], dtype="<f4").tobytes() + raw[4:],
            ):
                with self.subTest(size=len(invalid)), self.assertRaises(ValueError):
                    load_checkpoint(invalid)

    def test_fit_only_normalization_and_weighting(self):
        data = torch.zeros(5, 2, 512)
        data[:3] += 2
        data[3:] += 1000
        labels = torch.tensor([0, 0, 1, 1, 1], dtype=torch.float32)
        patient = np.array(["a", "a", "b", "c", "c"])
        train = np.arange(3)
        with cpu_reproducible(1):
            fit = fit_cnn(
                data,
                labels,
                patient,
                train,
                config=CNNConfig(epochs=2, patience=1),
                learning_rate=0.001,
                seed=7,
                epochs=2,
                validation=np.arange(3, 5),
            )
            self.assertEqual(fit.positive_weight, 2)
            self.assertTrue(torch.all(fit.model.center_uv == 2))
            self.assertTrue(torch.all(fit.model.scale_uv == 1))
            self.assertIn("stopping_bce", fit.learning_curve[0])
            with self.assertRaisesRegex(ValueError, "disjoint"):
                fit_cnn(
                    data,
                    labels,
                    patient,
                    train,
                    config=CNNConfig(),
                    learning_rate=0.001,
                    seed=7,
                    epochs=1,
                    validation=np.array([1]),
                )
            with self.assertRaisesRegex(BenchmarkError, "fit_classes"):
                fit_cnn(
                    data,
                    labels,
                    patient,
                    np.array([0, 1]),
                    config=CNNConfig(),
                    learning_rate=0.001,
                    seed=7,
                    epochs=1,
                )

    def test_config_and_settings_are_restored(self):
        previous = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
        rng = torch.random.get_rng_state()
        with cpu_reproducible(1):
            torch.rand(2)
            self.assertEqual(torch.get_num_threads(), 1)
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
        self.assertEqual(
            previous,
            (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()),
        )
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        with self.assertRaisesRegex(BenchmarkError, "invalid_cnn_config"):
            CNNConfig(threads=0)


@unittest.skipUnless(
    find_spec("torch") and find_spec("mne"), "Optional PyTorch and MNE"
)
class TestCNNWorkflow(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.paths = [
            generated(self.root, "train", f"synthetictrain{i}", i + 20)
            for i in range(4)
        ]
        self.dev = generated(self.root, "dev", "syntheticdev", 50)
        self.eval = generated(self.root, "eval", "syntheticeval", 60)
        self.eval.write_bytes(b"sealed synthetic holdout with an invalid header")

    def cli(self, name, *arguments):
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main([name, "--data", str(self.root), *map(str, arguments)])
        self.assertEqual(stderr.getvalue(), "")
        self.assertNotIn(str(self.root), stdout.getvalue())
        self.assertNotIn("synthetictrain", stdout.getvalue())
        return status, json.loads(stdout.getvalue())

    def test_benchmark_shared_grid_and_verified_artifacts(self):
        out = self.root / "benchmark"
        from neurotrace.tusz_deep_experiment import fit_cnn as implementation

        with (
            patch("neurotrace.tusz_cohort._read_record", wraps=_read_record) as reader,
            patch(
                "neurotrace.tusz_deep_experiment.fit_cnn", wraps=implementation
            ) as fit,
        ):
            status, result = self.cli(
                "benchmark-tusz-cnn",
                "--out",
                out,
                "--folds",
                "2",
                "--epochs",
                "2",
                "--patience",
                "1",
                "--threads",
                "1",
            )
        self.assertEqual(status, 0, result)
        self.assertEqual(
            {call.args[0].split for call in reader.call_args_list}, {"train", "dev"}
        )
        for call in fit.call_args_list:
            groups, indices = call.args[2:]
            self.assertFalse(any("dev" in group or "eval" in group for group in groups))
            if "validation" in call.kwargs:
                self.assertFalse(
                    set(groups[indices]) & set(groups[call.kwargs["validation"]])
                )
        report = json.loads((out / "cnn.tusz-report.json").read_text())
        self.assertEqual(
            set(report["dev_comparison"]),
            {
                "cnn_1d",
                "dummy",
                "logistic_regression",
                "random_forest",
                "svm",
                "gradient_boosting",
            },
        )
        self.assertEqual(report["cnn"]["input_shape"], [2, 512])
        self.assertEqual(len(report["train_folds"]), 2)
        for family in report["dev_comparison"].values():
            self.assertEqual(family["window_dispositions"]["unknown"], 1)
            self.assertEqual(
                sum(family["window"][k] for k in ("tp", "tn", "fp", "fn")), 3
            )
            self.assertIn("event_any_overlap", family)
        self.assertTrue(
            (out / "cnn.tusz-learning.png").read_bytes().startswith(b"\x89PNG")
        )
        self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE((out / "cnn.tusz-weights").stat().st_mode), 0o600)
        status, audit = self.cli("audit-tusz-cnn", "--run", out)
        self.assertEqual(status, 0, audit)
        self.assertTrue(audit["artifacts_verified"])

        with self.paths[0].open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\x01")
        status, result = self.cli("audit-tusz-cnn", "--run", out)
        self.assertEqual(status, 1)
        self.assertEqual(result["issue"], "cnn_cohort_snapshot_changed")
        checkpoint = out / "cnn.tusz-weights"
        checkpoint.write_bytes(checkpoint.read_bytes() + b"unexpected")
        status, result = self.cli("audit-tusz-cnn", "--run", out)
        self.assertEqual(status, 1)
        self.assertEqual(result["issue"], "cnn_artifact_changed")

    def test_train_reads_no_dev_and_replays_weights(self):
        self.dev.write_bytes(b"bad header must not be opened")
        args = ("--folds", "2", "--epochs", "1", "--threads", "1")
        one, two = self.root / "first", self.root / "replay"
        for out in (one, two):
            with patch(
                "neurotrace.tusz_cohort._read_record", wraps=_read_record
            ) as reader:
                status, summary = self.cli("train-tusz-cnn", "--out", out, *args)
            self.assertEqual(status, 0, summary)
            self.assertEqual(
                {call.args[0].split for call in reader.call_args_list}, {"train"}
            )
        self.assertEqual(
            (one / "cnn.tusz-weights").read_bytes(),
            (two / "cnn.tusz-weights").read_bytes(),
        )
        train_reports = [
            json.loads((path / "cnn.tusz-report.json").read_text())
            for path in (one, two)
        ]
        self.assertEqual(
            train_reports[0]["cnn"]["refit_curve"],
            train_reports[1]["cnn"]["refit_curve"],
        )
        self.assertNotIn("dev", train_reports[0])

    def test_insufficient_nested_support_and_memory_fail_closed(self):
        audit = audit_tusz(self.root, splits=("train",))
        config = ExperimentConfig(cnn_reference_pipeline(), folds=2)
        with self.assertRaisesRegex(BenchmarkError, "early_stop_groups"):
            run_deep_experiment(
                audit.recordings[:2], config, CNNConfig(epochs=1), benchmark=False
            )
        from neurotrace.tusz_deep_experiment import _prepare

        with self.assertRaisesRegex(BenchmarkError, "memory_budget"):
            _prepare(audit.recordings, config.pipeline, "train", 1, classical=False)
