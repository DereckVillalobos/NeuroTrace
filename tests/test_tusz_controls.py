"""Offline control selection on a generated annotation mirror."""

import json
import stat
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from neurotrace.cli import main
from neurotrace.tusz_controls import ControlConfig, select_controls, write_control_plan

HEADER = "# duration = 12 secs\nchannel,start_time,stop_time,label,confidence\n"


def sidecars(
    root: Path,
    split: str,
    patient: str,
    *,
    montage: str = "01_tcp_ar",
    label: str = "bckg",
    token: int = 1,
) -> Path:
    path = (
        root
        / "edf"
        / split
        / patient
        / "s001_2003"
        / montage
        / f"{patient}_s001_t{token:03d}.edf"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    intervals = (
        "TERM,0,12,bckg,1\n"
        if label == "bckg"
        else f"TERM,0,4,bckg,1\nTERM,4,8,{label},1\nTERM,8,12,bckg,1\n"
    )
    path.with_suffix(".csv_bi").write_text(HEADER + intervals, encoding="utf-8")
    path.with_suffix(".csv").write_text(
        HEADER + intervals.replace("TERM", "FP1-F7"), encoding="utf-8"
    )
    return path


class TestControls(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.first = sidecars(self.root, "train", "synthea")
        self.second = sidecars(self.root, "train", "syntheb", montage="02_tcp_le")
        sidecars(self.root, "train", "synthc")
        sidecars(self.root, "train", "synthd", label="tcsz")
        sidecars(self.root, "train", "synthe", label="fnsz")
        sidecars(self.root, "dev", "synthf")
        # Unreadable sidecar contents in the held-out split are never used.
        sidecars(self.root, "eval", "synthg").with_suffix(".csv").write_text("broken")
        sidecars(self.root, "train", "synthpos")
        sidecars(self.root, "train", "synthpos", label="absz", token=2)
        sidecars(self.root, "train", "synthinstalled", label="tcsz").touch()
        bad = sidecars(self.root, "dev", "synthbad")
        bad.with_suffix(".csv").write_text("broken")
        sidecars(self.root, "dev", "synthbad", token=2)
        # TERM must provide actual global negative evidence.
        no_term = sidecars(self.root, "dev", "synthnoterm")
        no_term.with_suffix(".csv_bi").unlink()
        self.config = ControlConfig(
            train_background=2, train_other=1, dev_background=1, dev_other=0
        )

    def test_diversity_exclusions_and_reproducibility(self):
        first = select_controls(self.root, self.config)
        second = select_controls(self.root, self.config)
        self.assertEqual(first.controls, second.controls)
        self.assertEqual(first.summary()["selected"], 4)
        self.assertEqual(first.summary()["invalid_annotations"], 1)
        self.assertEqual(len({item.entry.patient for item in first.controls}), 4)
        self.assertTrue(
            {"synthd", "synthf"} <= {item.entry.patient for item in first.controls}
        )
        self.assertEqual(
            {
                item.montage
                for item in first.controls
                if item.entry.split == "train" and item.kind == "background"
            },
            {"01_tcp_ar", "02_tcp_le"},
        )
        self.assertEqual(first.summary()["estimated_size_files"], 4)
        restricted = {"synthg", "synthpos", "synthe", "synthinstalled", "synthbad"}
        self.assertFalse(restricted & {item.entry.patient for item in first.controls})

    def test_private_artifacts_exact_size_and_safe_repeat(self):
        paths = [
            str(item.relative_edf)
            for item in select_controls(self.root, self.config).controls
        ]
        sizes = self.root / "sizes.json"
        sizes.write_text(json.dumps(dict.fromkeys(paths, 8765)), encoding="utf-8")
        plan = select_controls(self.root, self.config, size_inventory=sizes)
        self.assertEqual(plan.summary()["transfer_size_bytes"], 4 * 8765)
        self.assertEqual(plan.summary()["known_size_files"], 4)
        manifest = self.root / "plan.tusz-manifest.json"
        files = self.root / "plan.tusz-files"
        write_control_plan(plan, manifest, files)
        for path in (files, manifest):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(
            files.read_bytes(), b"".join(path.encode() + b"\0" for path in paths)
        )
        self.assertTrue(
            json.loads(manifest.read_text())["records"][0]["annotation_sha256"]
        )
        with self.assertRaises(FileExistsError):
            write_control_plan(plan, manifest, files)
        alternate = self.root / "failed.tusz-manifest.json"
        with self.assertRaises(FileExistsError):
            write_control_plan(plan, alternate, files)
        self.assertFalse(alternate.exists())

    def test_cli_simulates_before_artifact_write(self):
        output = StringIO()
        with redirect_stdout(output):
            status = main(
                [
                    "select-tusz-controls",
                    "--data",
                    str(self.root),
                    "--manifest",
                    str(self.root / "plan.tusz-manifest.json"),
                    "--files-from",
                    str(self.root / "plan.tusz-files"),
                    "--max-mib",
                    "0.01",
                ]
            )
        summary = json.loads(output.getvalue())
        self.assertEqual(status, 1)
        self.assertEqual(summary["issue"], "simulated_transfer_exceeds_budget")
        self.assertNotIn("syntha", output.getvalue())
        self.assertFalse((self.root / "plan.tusz-files").exists())
        output = StringIO()
        with redirect_stdout(output):
            self.assertEqual(
                main(["select-tusz-controls", "--data", str(self.root)]), 0
            )
        self.assertFalse(json.loads(output.getvalue())["private_plan_written"])

    def test_rejects_invalid_config_and_no_eligible_controls(self):
        for kwargs in (
            {"train_background": -1},
            {"window_seconds": 0},
            {"estimated_bytes_per_second": 0},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ControlConfig(**kwargs)
        config = ControlConfig(
            train_background=0, train_other=0, dev_background=0, dev_other=2
        )
        self.assertFalse(select_controls(self.root, config).controls)

    def test_generic_seizure_requires_full_typed_coverage(self):
        sidecar = sidecars(self.root, "dev", "synthspecific", label="tcsz")
        binary = sidecar.with_suffix(".csv_bi")
        binary.write_text(binary.read_text().replace("tcsz", "seiz"))
        cfg = ControlConfig(
            train_background=0, train_other=0, dev_background=0, dev_other=1
        )
        self.assertEqual(len(select_controls(self.root, cfg).controls), 1)
        binary.write_text(binary.read_text().replace("4,8,seiz", "4,9,seiz"))
        self.assertFalse(select_controls(self.root, cfg).controls)

    def test_prior_round_excludes_pending_patients_before_download(self):
        first = select_controls(self.root, self.config)
        manifest = self.root / "round1.tusz-manifest.json"
        write_control_plan(first, manifest, self.root / "round1.tusz-files")
        second = select_controls(self.root, self.config, prior_plans=(manifest,))
        self.assertTrue(second.controls)
        self.assertFalse(
            {item.entry.patient for item in first.controls}
            & {item.entry.patient for item in second.controls}
        )
        self.assertEqual(second.summary()["prior_rounds"], 1)
        self.assertEqual(
            second, select_controls(self.root, self.config, prior_plans=(manifest,))
        )
