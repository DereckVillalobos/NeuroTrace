"""Synthetic integration checks from an official-style tree through the CLI."""

import json
import shutil
import stat
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from test_tusz import write_synthetic_edf

from neurotrace.cli import main
from neurotrace.tusz import Event, TUSZDependencyError
from neurotrace.tusz_cohort import (
    CohortError,
    aggregate_summary,
    audit_tusz,
    private_manifest,
    verify_private_manifest,
    write_private_manifest,
)
from neurotrace.tusz_pipeline import (
    PipelineConfig,
    TuszWindowDataset,
    fit_train_normalization,
)

HEADER = (
    "# version = csv_v1.0.0\n# duration = 4.0000 secs\n"
    "channel,start_time,stop_time,label,confidence\n"
)


class TestTuszCohort(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.temp = Path(temp.name)
        self.root = self.temp / "restricted-fixture"

    def recording(
        self,
        split="train",
        patient="fakesubject",
        token=0,
        *,
        edf=True,
        session="s001",
        montage="01_tcp_ar",
    ):
        path = self.root / "edf" / split / patient / session / montage
        path.mkdir(parents=True, exist_ok=True)
        path /= f"{patient}_s001_t{token:03d}.edf"
        if edf:
            write_synthetic_edf(path)
        path.with_suffix(".csv").write_text(
            HEADER + "FP1-F7,0,4,bckg,1\nFP1-F7,1,2,absz,1\nF7-T3,1.5,2.5,absz,1\n",
            encoding="utf-8",
        )
        path.with_suffix(".csv_bi").write_text(
            HEADER + "TERM,0,1,bckg,1\nTERM,1,3,seiz,1\nTERM,3,4,bckg,1\n",
            encoding="utf-8",
        )
        return path

    def cli(self, *flags):
        output, errors = StringIO(), StringIO()
        with redirect_stdout(output), redirect_stderr(errors):
            code = main(["audit-tusz", "--data", str(self.root), *flags])
        self.assertEqual(errors.getvalue(), "")
        self.assertNotIn("fakesubject", output.getvalue())
        self.assertNotIn(str(self.temp), output.getvalue())
        return code, json.loads(output.getvalue())

    def test_partition_and_absence_timeline(self):
        self.recording()
        self.recording("dev", "otherpatient", edf=False)
        audit = audit_tusz(self.root)
        self.assertTrue(audit.ok)
        self.assertEqual([entry.split for entry in audit.entries], ["train", "dev"])
        (record,) = audit.recordings
        self.assertEqual(record.annotation_source, "csv+csv_bi")
        self.assertEqual(
            record.events,
            (
                Event(0, 1, "bckg"),
                Event(1, 2.5, "absz"),
                Event(2.5, 3, "seiz"),
                Event(3, 4, "bckg"),
            ),
        )
        code, safe = self.cli()
        self.assertEqual(code, 0)
        self.assertIsNone(safe["splits"]["train"]["validated"])
        code, local = self.cli("--local-detail")
        self.assertEqual(code, 0)
        classes = local["splits"]["train"]["classes"]
        self.assertEqual(classes["absz"]["csv_rows"], 2)
        self.assertEqual(classes["absz"]["timeline_intervals"], 1)
        self.assertEqual(classes["absz"]["recordings"], 1)
        self.assertEqual(local["splits"]["dev"]["catalog"]["entries"], 1)
        self.assertEqual(
            local["splits"]["train"]["annotation_coverage_disagreement"]["recordings"],
            1,
        )

    def test_year_only_layout_with_intentionally_partial_edfs(self):
        self.recording(token=1, session="s001_2003", montage="02_tcp_le")
        self.recording("dev", "subjectdev", session="s001_2004", edf=False)
        self.recording("eval", "subjecteval", session="s001_2005_03_10", edf=False)
        code, summary = self.cli("--local-detail")
        self.assertEqual(code, 0)
        self.assertEqual(summary["issues"], {})
        self.assertIs(summary["patient_split_overlap"], False)
        self.assertEqual(
            summary["inventory"],
            {
                "annotation_entries": 3,
                "annotation_only_entries": 2,
                "edf_available": 1,
                "edf_validated": 1,
            },
        )
        self.assertEqual(summary["splits"]["dev"]["catalog"]["entries"], 1)
        self.assertEqual(summary["splits"]["dev"]["edf_available"]["recordings"], 0)
        self.assertNotIn("inventory", self.cli()[1])

    def test_overlap_is_indeterminate_for_empty_or_incomplete_catalog(self):
        (self.root / "edf").mkdir(parents=True)
        self.assertIsNone(self.cli()[1]["patient_split_overlap"])
        self.recording()
        self.assertIsNone(self.cli()[1]["patient_split_overlap"])
        self.recording("dev", "subjectdev", edf=False)
        self.recording("eval", "subjecteval", session="s002_2003", edf=False)
        self.recording("eval", "subjecteval", token=1, edf=False)
        code, summary = self.cli()
        self.assertEqual(code, 1)
        self.assertEqual(summary["issues"]["invalid_layout"], 1)
        self.assertIsNone(summary["patient_split_overlap"])

    def test_partial_formats_conservative_fallback(self):
        path = self.recording()
        path.with_suffix(".csv_bi").unlink()
        (record,) = audit_tusz(self.root / "edf").recordings
        self.assertEqual(record.events, (Event(1, 2.5, "absz"),))
        path = self.recording()
        path.with_suffix(".csv").unlink()
        (record,) = audit_tusz(self.root).recordings
        self.assertEqual(
            [event.label for event in record.events], ["bckg", "seiz", "bckg"]
        )

    def test_reconcile_specific_term_with_multichannel_csv(self):
        path = self.recording(session="s001_2003", montage="02_tcp_le")
        term = path.with_suffix(".csv_bi")
        term.write_text(
            HEADER + "TERM,0,1,bckg,1\nTERM,1,2.5,absz,1\nTERM,2.5,4,bckg,1\n",
            encoding="utf-8",
        )
        (record,) = audit_tusz(self.root).recordings
        self.assertEqual(
            record.events,
            (
                Event(0, 1, "bckg"),
                Event(1, 2.5, "absz"),
                Event(2.5, 4, "bckg"),
            ),
        )
        self.assertFalse(record.annotation_coverage_disagrees)
        term.write_text(
            term.read_text(encoding="utf-8").replace("absz", "fnsz"), encoding="utf-8"
        )
        (record,) = audit_tusz(self.root).recordings
        self.assertIn(Event(1, 2.5, "absz"), record.events)
        self.assertIn(Event(1, 2.5, "fnsz"), record.events)

    def test_catalog_detects_patient_overlap_without_edf(self):
        self.recording()
        self.recording("eval", token=1, session="s001_2003", edf=False)
        code, summary = self.cli()
        self.assertEqual(code, 1)
        self.assertTrue(summary["patient_split_overlap"])
        with self.assertRaises(CohortError):
            private_manifest(audit_tusz(self.root))

    def test_cli_reports_aggregate_failures(self):
        self.assertEqual(self.cli()[0], 1)
        (self.root / "edf").mkdir(parents=True)
        self.assertEqual(
            self.cli()[1]["issues"], {"empty_catalog": 1, "no_valid_edf": 1}
        )
        path = self.recording()
        path.with_suffix(".csv").write_text(HEADER + "FP1-F7,3,40,absz,1\n")
        _, summary = self.cli("--local-detail")
        self.assertEqual(
            summary["issues"], {"invalid_recordings": 1, "no_valid_edf": 1}
        )
        self.assertEqual(summary["inventory"]["edf_available"], 1)
        self.assertEqual(summary["inventory"]["edf_validated"], 0)
        self.assertIsNone(summary["patient_split_overlap"])
        path.with_suffix(".csv").unlink()
        path.with_suffix(".csv_bi").unlink()
        self.assertEqual(self.cli()[1]["issues"]["missing_annotations"], 1)

    def test_unsafe_inventory_layout(self):
        path = self.recording()
        wrong = path.with_name("different_s001_t000.edf")
        path.rename(wrong)
        path.symlink_to(wrong)
        wrong.with_name("replacement.csv").symlink_to(path.with_suffix(".csv"))
        folder = path.parent / "copy"
        folder.symlink_to(self.temp, target_is_directory=True)
        code, summary = self.cli()
        self.assertEqual(code, 1)
        self.assertEqual(summary["issues"]["unsafe_files"], 2)
        self.assertEqual(summary["issues"]["symlinks"], 1)
        self.assertEqual(summary["issues"]["invalid_layout"], 1)

    def test_private_manifest_integrity_and_relocation(self):
        path = self.recording()
        self.recording("dev", "subjectdev", edf=False)
        self.recording("eval", "subjecteval", edf=False)
        manifest = self.temp / "fixture.tusz-manifest.json"
        audit = audit_tusz(self.root)
        write_private_manifest(audit, manifest)
        self.assertEqual(stat.S_IMODE(manifest.stat().st_mode), 0o600)
        with self.assertRaises(FileExistsError):
            write_private_manifest(audit, manifest)
        relocated = self.temp / "other-root"
        shutil.copytree(self.root, relocated)
        verify_private_manifest(audit_tusz(relocated), manifest)
        code, summary = self.cli("--expect-private-manifest", str(manifest))
        self.assertEqual(code, 0)
        self.assertIs(summary["patient_split_overlap"], False)
        with path.open("r+b") as stream:
            stream.seek(-1, 2)
            stream.write(b"\x01")
        code, summary = self.cli("--expect-private-manifest", str(manifest))
        self.assertEqual(code, 1)
        self.assertIn("private_manifest_verification_failed", summary["issues"])
        self.assertIsNone(summary["patient_split_overlap"])

    def test_manifest_refuses_byte_duplicate_recordings(self):
        self.recording()
        self.recording("dev", "otherpatient")
        with self.assertRaisesRegex(CohortError, "Duplicate EDF"):
            private_manifest(audit_tusz(self.root))

    def test_dependency_failure_stays_aggregate(self):
        self.recording()
        with patch("neurotrace.tusz_cohort.read_eeg", side_effect=TUSZDependencyError):
            code, summary = self.cli("--decode")
        self.assertEqual(code, 1)
        self.assertEqual(summary["issues"], {"mne_unavailable": 1})

    def test_unexpected_error_is_redacted(self):
        path = self.recording()
        with patch(
            "neurotrace.tusz_cohort.audit_tusz",
            side_effect=TypeError(f"Library failure in {path}"),
        ):
            code, summary = self.cli()
        self.assertEqual(code, 1)
        self.assertEqual(summary["issues"], {"validation_error": 1})

    @unittest.skipUnless(find_spec("mne"), "Install .[edf] for decoded EDF check")
    def test_decode_subprocess_exit_and_privacy(self):
        path = self.recording(token=1, session="s001_2003", montage="02_tcp_le")
        command = [
            sys.executable,
            "-m",
            "neurotrace",
            "audit-tusz",
            "--data",
            str(self.root),
            "--decode",
        ]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stdout)["validation"], "decoded")
        self.assertEqual(result.stderr, "")
        path.write_bytes(b"broken fixture")
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, "")
        self.assertNotIn(path.name, result.stdout)
        self.assertNotIn(str(self.root), result.stdout)

    @unittest.skipUnless(find_spec("mne"), "Install .[edf] for decoded EDF check")
    def test_audited_annotations_flow_into_normalized_windows(self):
        self.recording()
        cohort = audit_tusz(self.root)
        self.assertTrue(cohort.ok)
        config = PipelineConfig(
            ("FP1-F7",), window_seconds=1, stride_seconds=1, cache_bytes=0
        )
        normalization = fit_train_normalization(cohort.recordings, config)
        self.assertEqual(normalization.sample_count, 512)
        dataset = TuszWindowDataset(
            cohort.recordings, config, split="train", normalization=normalization
        )
        self.assertEqual(len(dataset), 3)
        self.assertEqual([dataset.window(i).start for i in range(3)], [0, 1, 3])
        self.assertEqual([dataset[i][1] for i in range(3)], [0, 1, 0])
        self.assertEqual(dataset.window_counts["unknown"], 1)
        signal, _ = dataset[1]
        self.assertEqual(signal.shape, (1, 128))
        np.testing.assert_array_equal(signal, dataset[1][0])
        values, label = dataset.features(1)
        self.assertEqual(label, 1)
        self.assertTrue(np.isfinite(values).all())

    def test_redaction_validation(self):
        self.recording()
        with self.assertRaises(ValueError):
            aggregate_summary(audit_tusz(self.root), min_patients=0)
