import tempfile
import unittest
from pathlib import Path
import json
import numpy as np
from neurotrace.data import (
    canonical_subject,
    parse_chb_summary,
    synthetic_recordings,
    discover_chbmit,
)
from neurotrace.features import windows, FEATURE_NAMES
from neurotrace.evaluation import event_counts, merged_events
from neurotrace.experiment import split_subjects, run

SUMMARY = """
File Name: chb01_03.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 20 seconds
Seizure 1 End Time: 35 seconds
Seizure 2 Start Time: 55 seconds
Seizure 2 End Time: 62 seconds
File Name: chb01_04.edf
Number of Seizures in File: 0
File Name: chb01_05.edf
Number of Seizures in File: 1
Seizure Start Time: 10 seconds
Seizure End Time: 15 seconds
"""


class TestPipeline(unittest.TestCase):
    def test_parser_multiple_single_no_event(self):
        self.assertEqual(
            parse_chb_summary(SUMMARY),
            {
                "chb01_03.edf": ((20.0, 35.0), (55.0, 62.0)),
                "chb01_04.edf": (),
                "chb01_05.edf": ((10.0, 15.0),),
            },
        )

    def test_malformed_annotation(self):
        with self.assertRaises(ValueError):
            parse_chb_summary(SUMMARY.replace("Seizure 2 End Time: 62 seconds", ""))

    def test_missing_summary(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d) / "chb01"
            folder.mkdir()
            (folder / "chb01_01.edf").touch()
            with self.assertRaises(FileNotFoundError):
                list(discover_chbmit(Path(d)))

    def test_subject_alias(self):
        self.assertEqual(canonical_subject("chb21"), canonical_subject("chb01"))

    def test_window_schema(self):
        rec = next(synthetic_recordings())
        x, y, t = windows(rec)
        self.assertEqual(x.shape, (30, len(FEATURE_NAMES)))
        self.assertTrue(np.isfinite(x).all())
        self.assertTrue(y.sum() > 0)
        self.assertEqual(t[-1, 1], 120)

    def test_split_disjoint(self):
        records = list(synthetic_recordings())
        a, b = split_subjects(records)
        self.assertFalse(
            {records[i].subject for i in a} & {records[i].subject for i in b}
        )

    def test_one_to_one_events(self):
        self.assertEqual(event_counts([(1, 3), (4, 5)], [(1, 5)]), (1, 0, 1))
        self.assertEqual(event_counts([(1, 3)], [(0, 1), (1, 2), (4, 5)]), (1, 2, 0))

    def test_merge(self):
        self.assertEqual(
            merged_events([(0, 4), (4, 8), (8, 12), (12, 16)], [1, 1, 0, 1]),
            [(0.0, 8.0), (12.0, 16.0)],
        )

    def test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            a = run(synthetic_recordings(), out)
            self.assertTrue((out / "synthetic_demo.png").is_file())
            self.assertEqual(a, json.loads((out / "metrics.json").read_text()))
            self.assertFalse(set(a["train_subjects"]) & set(a["test_subjects"]))
            self.assertTrue(a["research_only"])


if __name__ == "__main__":
    unittest.main()
