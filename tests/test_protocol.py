import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

from neurotrace.data import synthetic_recordings
from neurotrace.protocol import audit, partition, raw_datasets, verify_manifest


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = list(synthetic_recordings(subjects=6))

    def test_alias_cannot_cross_roles(self):
        records = [
            replace(rec, subject=f"chb{i:02}") for i, rec in enumerate(self.records, 1)
        ]
        records[-1] = replace(records[-1], subject="CHB21")
        for seed in range(30):
            roles = partition(records, seed)
            self.assertEqual(set(roles), {"train", "validation", "test"})
            self.assertEqual(
                sorted(i for ids in roles.values() for i in ids), list(range(6))
            )
            self.assertTrue(all((0 in ids) == (5 in ids) for ids in roles.values()))
            self.assertTrue(all(len(ids) for ids in roles.values()))

    def test_small_cohort_and_duplicate_subjects(self):
        with self.assertRaises(ValueError):
            partition(self.records[:3], 42)
        with self.assertRaises(ValueError):
            partition([replace(rec, subject="same") for rec in self.records], 42)

    def test_reject_corrupt_cohort(self):
        for extra in [
            replace(self.records[0], record_id="new", subject="different"),
            replace(self.records[0], eeg_uv=self.records[1].eeg_uv),
            replace(self.records[0], source="CHB-MIT/general seizure", record_id="new"),
        ]:
            with self.subTest(record=extra.record_id), self.assertRaises(ValueError):
                audit([*self.records, extra], 42, 4.0)

    def test_single_record_inventory(self):
        report = audit(self.records[:1], 42, 4.0)
        self.assertEqual(report["subjects"], 1)
        self.assertEqual(report["records"][0]["windows"], 30)
        self.assertIsNone(report["records"][0]["role"])
        self.assertEqual(report["records"][0]["event_count"], 2)
        self.assertNotIn("eeg_uv", json.dumps(report))

    def test_direct_chb_record_must_match_subject(self):
        row = replace(
            self.records[0],
            source="CHB-MIT/general seizure",
            record_id="chb21_01.edf",
            subject="chb02",
            sfreq=256,
            events=(),
        )
        with self.assertRaisesRegex(ValueError, "subject"):
            audit([row])
        result = audit([replace(row, subject=" CHB01 ")])
        self.assertEqual(result["records"][0]["subject"], "chb01")

    def test_reader_mismatch_cannot_bypass_duplicate_check(self):
        with self.assertRaisesRegex(ValueError, "reader"):
            audit([self.records[0], replace(self.records[1], reader="numpy")])

    def test_raw_adapter_verifies_frozen_assignment(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frozen.json"
            path.write_text(json.dumps(audit(self.records)), encoding="utf-8")
            datasets = raw_datasets(self.records[::-1], expected_manifest=path)
            self.assertEqual(set(datasets), {"train", "validation", "test"})
            with self.assertRaisesRegex(ValueError, "Manifest mismatch"):
                raw_datasets(self.records, seed=8, expected_manifest=path)

    def test_input_precision_matches_fingerprint(self):
        signal = self.records[0].eeg_uv.astype("float64")
        rec = replace(self.records[0], eeg_uv=signal)
        self.assertEqual(rec.eeg_uv.dtype.name, "float32")
        self.assertEqual(audit([rec]), audit(self.records[:1]))

    def test_order_and_replay(self):
        original = audit(self.records, 42, 4.0)
        replay = audit(reversed(self.records), 42, 4.0)
        self.assertEqual(original, replay)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "manifest.json"
            path.write_text(json.dumps(original), encoding="utf-8")
            verify_manifest(replay, path)
            self.assertEqual(
                {r["role"] for r in original["records"]},
                {"train", "validation", "test"},
            )
            for changes in [
                dict(events=()),
                dict(eeg_uv=self.records[0].eeg_uv + np.float32(1)),
            ]:
                altered = [replace(self.records[0], **changes), *self.records[1:]]
                with self.assertRaises(ValueError):
                    verify_manifest(audit(altered, 42, 4.0), path)
            with self.assertRaises(ValueError):
                verify_manifest(audit(self.records, 13, 4.0), path)
