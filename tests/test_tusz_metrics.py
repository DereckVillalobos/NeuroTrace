"""Deterministic window metrics and support-aware event scoring tests."""

import unittest

from neurotrace.tusz_metrics import ScoredWindow, patient_bootstrap, score_tusz


def window(start, stop, label, score, kind="background", record="generated"):
    return ScoredWindow(record, "synth", start, stop, label, score, kind)


class TestMetrics(unittest.TestCase):
    def test_window_and_event_denominators(self):
        report = score_tusz(
            [
                window(0, 1, 1, 0.91, "absence"),
                window(1, 2, 0, 0.1),
                window(4, 5, 0, 0.92, "other_seizure"),
                window(5, 6, 1, 0.2, "absence"),
            ],
            {"generated": [(0.5, 1.5), (2, 3), (5.25, 6.25)]},
            threshold=0.5,
        )
        w, e = report["window"], report["event_any_overlap"]
        self.assertEqual((w["tp"], w["fp"], w["fn"], w["tn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(w["auprc"], (0.5 + 2 / 3) / 2)
        self.assertEqual(w["specificity"], 0.5)
        self.assertEqual((e["tp"], e["fp"], e["fn"]), (1, 1, 1))
        self.assertEqual(e["reference_excluded"], 1)
        self.assertEqual(e["reference_partially_exposed"], 1)
        self.assertAlmostEqual(e["scored_hours"], 4 / 3600)
        self.assertEqual(e["false_alarms_per_hour"], 900)
        self.assertEqual(e["false_alarms_by_window_kind"], {"other_seizure": 1})
        self.assertEqual(e["f1"], 0.5)
        self.assertGreater(e["auprc_grid"], 0)
        primary = report["event"]
        self.assertEqual((primary["tp"], primary["fp"], primary["fn"]), (1, 1, 0))
        self.assertEqual(primary["reference_excluded"], 2)
        self.assertAlmostEqual(primary["censored_partial_seconds"], 0.75)
        self.assertAlmostEqual(primary["scored_hours"], 3.25 / 3600)

    def test_match_cardinality_and_no_gap_bridge(self):
        report = score_tusz(
            [window(0, 2, 1, 0.9), window(3, 9, 1, 0.9)],
            {"generated": [(1, 5), (7, 10)]},
            threshold=0.5,
        )
        self.assertEqual(report["event_any_overlap"]["tp"], 2)
        self.assertEqual(report["event_any_overlap"]["auprc_grid"], 1)
        joined = score_tusz(
            [window(0, 4, 1, 0.9), window(4, 9, 1, 0.9)],
            {"generated": [(1, 2), (7, 8)]},
            threshold=0.5,
        )
        self.assertEqual(joined["event"]["tp"], 1)
        self.assertEqual(joined["event"]["fn"], 1)
        self.assertEqual(joined["event"]["auprc_grid"], 0.5)

    def test_undefined_and_invalid_inputs(self):
        empty = score_tusz([], {"unscored": [(0, 1)]}, threshold=0.5)
        self.assertIsNone(empty["event"]["false_alarms_per_hour"])
        self.assertIsNone(empty["event"]["auprc_grid"])
        self.assertIsNone(empty["window"]["auprc"])
        for rows, refs, threshold in (
            ([window(0, 3, 0, 0.1), window(2, 3, 1, 0.5)], {}, 0.5),
            ([window(0, 3, 0, 2.0)], {}, 0.5),
            ([], {"generated": [(0, 2), (1, 3)]}, 0.5),
            ([], {}, 2.0),
        ):
            with (
                self.subTest(threshold=threshold, refs=refs),
                self.assertRaises(ValueError),
            ):
                score_tusz(rows, refs, threshold=threshold)

    def test_constant_dummy_has_no_discrimination_despite_high_event_area(self):
        report = score_tusz(
            [window(0, 1, 0, 0.2), window(1, 2, 1, 0.2, "absence")],
            {"generated": [(1, 2)]},
            threshold=0.5,
        )
        event = report["event"]
        self.assertEqual(event["f1"], 0)
        self.assertEqual(event["auprc_grid"], 1)
        self.assertEqual(event["always_alarm_area"], 1)
        self.assertFalse(event["auprc_interpretable_as_ranking"])
        self.assertEqual(report["window"]["auprc"], 0.5)

    def test_partial_mask_keeps_alarm_outside_reference(self):
        result = score_tusz(
            [window(0, 4, 1, 0.9)],
            {"generated": [(3, 5)]},
            threshold=0.5,
        )
        self.assertEqual(result["event_any_overlap"]["tp"], 1)
        self.assertEqual(result["event"]["fp"], 1)
        self.assertAlmostEqual(result["event"]["scored_hours"], 3 / 3600)
        self.assertEqual(result["event"]["false_alarms_per_hour"], 1200)

    def test_bootstrap_resamples_patients_and_suppresses_small_support(self):
        rows = [ScoredWindow(str(i), str(i), 0, 4, int(i < 5), 0.9) for i in range(10)]
        refs = {str(i): [(0, 4)] for i in range(5)}
        small = patient_bootstrap(rows[:9], refs, threshold=0.5, seed=42)
        self.assertEqual(small["status"], "insufficient_patients")
        first = patient_bootstrap(rows, refs, threshold=0.5, seed=42)
        self.assertEqual(
            first, patient_bootstrap(list(reversed(rows)), refs, threshold=0.5, seed=42)
        )
        self.assertEqual(
            set(first["intervals"]), {"window_f1", "event_f1", "false_alarms_per_hour"}
        )
