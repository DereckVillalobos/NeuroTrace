"""Regression tests for isolation of patients and deterministic experiments."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

from neurotrace.data import synthetic_recordings
from neurotrace.experiment import run
from neurotrace.features import windows
from neurotrace.protocol import partition, raw_datasets


class IsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(synthetic_recordings(subjects=6))

    def test_only_train_windows_fit_scaler(self):
        parts = partition(self.records)
        expected = np.concatenate([windows(self.records[i])[0] for i in parts["train"]])
        fit = StandardScaler.fit
        with (
            TemporaryDirectory() as tmp,
            patch.object(StandardScaler, "fit", autospec=True, side_effect=fit) as spy,
        ):
            a = run(self.records, Path(tmp))
            spy.assert_called_once()
            np.testing.assert_array_equal(spy.call_args.args[1], expected)
            train, val, test = (set(a[k + "_subjects"]) for k in parts)
            self.assertFalse((train & val) | (train & test) | (val & test))
            self.assertEqual({r["subject"] for r in a["metrics"]["per_record"]}, test)

    def test_replay_and_fail_before_fit(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            a = run(self.records, path)
            ref = path / "manifest.json"
            b = run(reversed(self.records), path / "second", expected_manifest=ref)
            self.assertEqual(a, b)
            self.assertEqual(
                ref.read_bytes(), (path / "second" / "manifest.json").read_bytes()
            )
            with patch.object(StandardScaler, "fit") as fit:
                with self.assertRaisesRegex(ValueError, "Manifest mismatch"):
                    run(self.records, path / "bad", seed=99, expected_manifest=ref)
                fit.assert_not_called()
                self.assertFalse((path / "bad").exists())

    def test_dataset_roles_and_order(self):
        sets = raw_datasets(self.records)
        reverse = raw_datasets(self.records[::-1])
        for role, ids in partition(self.records).items():
            self.assertEqual(len(sets[role]), 30 * len(ids))
            np.testing.assert_array_equal(sets[role][0][0], reverse[role][0][0])
        rec = self.records[0]
        with self.assertRaisesRegex(ValueError, "montage"):
            raw_datasets(
                [replace(rec, channel_names=rec.channel_names[::-1]), *self.records[1:]]
            )

    def test_unusable_cohort_and_invalid_threshold(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Threshold"):
                run(self.records, Path(tmp), threshold=float("nan"))
            for role, error in [
                ("train", "Training split"),
                ("test", "No positive test"),
            ]:
                ids = partition(self.records)[role]
                rows = [
                    replace(rec, events=()) if i in ids else rec
                    for i, rec in enumerate(self.records)
                ]
                with self.assertRaisesRegex(ValueError, error):
                    run(rows, Path(tmp))

    def test_all_positive_test_set_stops_before_fit(self):
        ids = partition(self.records)["test"]
        rows = [
            replace(rec, events=((0, rec.duration),)) if i in ids else rec
            for i, rec in enumerate(self.records)
        ]
        with TemporaryDirectory() as tmp, patch.object(StandardScaler, "fit") as fit:
            with self.assertRaisesRegex(ValueError, "No negative test"):
                run(rows, Path(tmp))
            fit.assert_not_called()
