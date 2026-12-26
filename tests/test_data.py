"""Ingestion checks. The generated EDF contains only artificial samples."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from neurotrace.data import (
    Recording,
    discover_chbmit,
    load_chbmit,
    parse_chb_summary,
    synthetic_recordings,
)

SUMMARY = """File Name: chb01_03.edf
Number of Seizures in File: 1
Seizure Start Time: 1 seconds
Seizure End Time: 3 seconds
"""


class TestRecording(unittest.TestCase):
    def test_signal_contract(self):
        for signal in (
            np.zeros(3),
            np.zeros((0, 3)),
            np.zeros((1, 0)),
            np.array([[np.nan]]),
            np.array([[np.inf]]),
            np.array([[1j]]),
        ):
            with self.subTest(shape=signal.shape), self.assertRaises(ValueError):
                Recording("fixture", "a", "b", 128, signal, ())

    def test_metadata_contract(self):
        for rate, events, names in (
            (0, (), ()),
            (float("nan"), (), ()),
            (128, ((-1, 1),), ()),
            (128, ((0, 2.1),), ()),
            (128, ((0, 1), (0.5, 2)), ()),
            (128, ((0, float("nan")),), ()),
            (128, (), ("F3", "F3")),
            (128, (), ("F3",)),
        ):
            with (
                self.subTest(rate=rate, events=events, names=names),
                self.assertRaises(ValueError),
            ):
                Recording("fixture", "a", "b", rate, np.ones((2, 256)), events, names)
        rec = next(synthetic_recordings())
        self.assertEqual(len(rec.channel_names), rec.eeg_uv.shape[0])

    def test_physionet_filename_variants(self):
        for case, name in (("chb02", "chb02_16+.edf"), ("chb17", "chb17c_02.edf")):
            self.assertEqual(
                parse_chb_summary(SUMMARY.replace("chb01_03.edf", name), case),
                {name: ((1.0, 3.0),)},
            )

    def test_fail_closed(self):
        for text in (
            SUMMARY.replace("chb01", "chb21"),
            SUMMARY.replace("chb01", "../chb01"),
            SUMMARY.replace("File: 1", "File: 1.1"),
            SUMMARY + "Seizure Start Time: bad",
            SUMMARY + "Number of Seizures in File: 0",
            SUMMARY.replace("End", "Start"),
            SUMMARY + SUMMARY,
            SUMMARY.replace("3 seconds", "0 seconds"),
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_chb_summary(text, case="chb01")

    def test_wrong_case_in_summary(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "chb02"
            folder.mkdir()
            (folder / "chb02-summary.txt").write_text(SUMMARY)
            (folder / "chb01_03.edf").touch()
            with self.assertRaises(ValueError):
                list(discover_chbmit(Path(root)))

    def test_repeated_end_ordinal_in_chb09(self):
        # The official chb09_08 summary repeats 1 on its last end marker.
        text = """File Name: chb09_08.edf
Number of Seizures in File: 2
Seizure 1 Start Time: 2951 seconds
Seizure 1 End Time: 3030 seconds
Seizure 2 Start Time: 9196 seconds
Seizure 1 End Time: 9267 seconds"""
        self.assertEqual(
            parse_chb_summary(text, "chb09")["chb09_08.edf"],
            ((2951, 3030), (9196, 9267)),
        )

    def test_oversize_local_summary(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "chb01"
            folder.mkdir()
            (folder / "chb01-summary.txt").write_bytes(
                b" " * (2**21) + SUMMARY.encode()
            )
            (folder / "chb01_03.edf").touch()
            with self.assertRaisesRegex(ValueError, "size"):
                list(discover_chbmit(Path(root)))


def _write_edf(path, unit="uV", rate=256):
    """Four seconds of EDF with unity digital-to-microvolt calibration."""
    labels = [
        "FP1-F7",
        "F7-T7",
        "T7-P7",
        "P7-O1",
        "T7-P7",
        "P7-T7",
        "-",
        "VNS",
        "LOC-ROC",
    ]
    n = len(labels)
    header = f"{'0':8}{'X':80}{'X':80}01.01.0000.00.00{256 * (1 + n):<8}{'':44}{4:<8}{1:<8}{n:<4}"
    header += "".join(f"{name:<16}" for name in labels)
    for value, width in (
        ("", 80),
        (unit, 8),
        (-32768, 8),
        (32767, 8),
        (-32768, 8),
        (32767, 8),
        ("", 80),
        (rate, 8),
        ("", 32),
    ):
        header += f"{value:<{width}}" * n
    samples = np.arange(4 * n * rate, dtype="<i2").reshape(4, n, rate)
    path.write_bytes(header.encode("ascii") + samples.tobytes())
    return samples[:, :4, :].transpose(1, 0, 2).reshape(4, -1)


class TestEdf(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "chb01_03.edf"

    def test_numpy_calibration(self):
        for unit, scale in (("uV", 1), ("mV", 1000)):
            samples = _write_edf(self.path, unit=unit)
            rec = load_chbmit(self.path, "chb01", ((1.0, 3.0),), reader="numpy")
            self.assertEqual(rec.channel_names, ("FP1-F7", "F7-T7", "T7-P7", "P7-O1"))
            np.testing.assert_allclose(rec.eeg_uv, samples.astype(float) * scale)

    def test_nonzero_offset(self):
        expected = _write_edf(self.path)
        payload = self.path.read_bytes().replace(b"-32768  " * 9, b"-100    " * 9, 1)
        self.path.write_bytes(payload.replace(b"32767   " * 9, b"300     " * 9, 1))
        rec = load_chbmit(self.path, "chb01", (), reader="numpy")
        np.testing.assert_allclose(
            rec.eeg_uv, (expected.astype(float) + 32768) * 400 / 65535 - 100, rtol=1e-6
        )

    def test_audit_cli(self):
        import json
        from neurotrace.cli import main

        root = self.path.parent
        folder = root / "chb01"
        folder.mkdir()
        _write_edf(folder / self.path.name)
        (folder / "chb01-summary.txt").write_text(SUMMARY)
        args = [
            "audit-chbmit",
            "--data",
            str(root),
            "--out",
            str(root / "out"),
            "--reader",
            "numpy",
        ]
        main(args)
        path = root / "out" / "manifest.json"
        item = json.loads(path.read_text())["records"][0]
        self.assertEqual(item["positive_windows"], 1)
        self.assertEqual(item["reader"], "numpy")
        main(args + ["--expect-manifest", str(path)])
        self.assertFalse((root / "out" / "metrics.json").exists())

    def test_invalid_edf_before_mne(self):
        for kwargs in ({"rate": 128}, {"unit": "?"}, {}):
            _write_edf(self.path, **kwargs)
            if not kwargs:
                self.path.write_bytes(self.path.read_bytes()[:-2])
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                load_chbmit(self.path, "chb01", ())

    def test_audit_with_local_checksums(self):
        from hashlib import sha256
        from neurotrace.cli import main

        root = self.path.parent
        folder = root / "chb01"
        folder.mkdir()
        edf = folder / self.path.name
        _write_edf(edf)
        summary = folder / "chb01-summary.txt"
        summary.write_text(SUMMARY)
        catalog = root / "SHA256SUMS.txt"
        catalog.write_text(
            "".join(
                f"{sha256(p.read_bytes()).hexdigest()}  chb01/{p.name}\n"
                for p in (summary, edf)
            )
        )
        args = [
            "audit-chbmit",
            "--reader",
            "numpy",
            "--data",
            str(root),
            "--checksums",
            str(catalog),
            "--out",
            str(root / "verified"),
        ]
        main(args)
        for target in (summary, edf):
            original = target.read_bytes()
            target.write_bytes(original + b"\n")
            with self.assertRaisesRegex(ValueError, "mismatch"):
                main(args)
            target.write_bytes(original)

    def test_rejects_discontinuous_or_mixed_native_rates(self):
        _write_edf(self.path)
        original = self.path.read_bytes()
        for offset, value in ((192, b"EDF+D"), (256 + 216 * 9 + 8, b"128     ")):
            data = bytearray(original)
            data[offset : offset + len(value)] = value
            self.path.write_bytes(data)
            with self.assertRaises(ValueError):
                load_chbmit(self.path, "chb01", (), reader="numpy")

    def test_patient_mismatch_before_reading(self):
        with self.assertRaises(ValueError):
            load_chbmit(self.path, "chb02", ())

    def test_mne_adapter_contract(self):
        expected = _write_edf(self.path)
        backend = Mock()
        raw = backend.io.read_raw_edf.return_value
        raw.info = {"sfreq": 256}
        raw.n_times = 1024
        raw.ch_names = ["fixture"] * 9
        raw.get_data.return_value = expected
        with patch.dict("sys.modules", {"mne": backend}):
            rec = load_chbmit(self.path, "chb01", ((1.0, 3.0),))
            self.assertEqual(rec.channel_names, ("FP1-F7", "F7-T7", "T7-P7", "P7-O1"))
            raw.get_data.assert_called_once_with(
                picks=[0, 1, 2, 3], start=0, stop=1024, units="uV"
            )
            raw.close.assert_called_once()
            raw.close.reset_mock()
            raw.get_data.side_effect = OSError("read failed")
            with self.assertRaises(OSError):
                load_chbmit(self.path, "chb01", ())
            raw.close.assert_called_once()

    def test_duration_checked_without_mne(self):
        _write_edf(self.path)
        with self.assertRaises(ValueError):
            load_chbmit(self.path, "chb01", ((2.0, 4.5),))

    @unittest.skipUnless(importlib.util.find_spec("mne"), "install .[edf] for MNE")
    def test_calibrated_edf(self):
        expected = _write_edf(self.path)
        rec = load_chbmit(self.path, "chb01", ((1.0, 3.0),))
        self.assertEqual(rec.channel_names, ("FP1-F7", "F7-T7", "T7-P7", "P7-O1"))
        self.assertEqual((rec.duration, rec.sfreq), (4, 256))
        self.assertEqual(rec.eeg_uv.dtype, np.float32)
        np.testing.assert_allclose(rec.eeg_uv, expected, atol=1e-5)

    @unittest.skipUnless(
        os.environ.get("NEUROTRACE_CHBMIT_DIR"),
        "set NEUROTRACE_CHBMIT_DIR for official chb01_03.edf",
    )
    def test_official_chb01_03(self):
        root = Path(os.environ["NEUROTRACE_CHBMIT_DIR"])
        path, subject, events = next(
            item for item in discover_chbmit(root) if item[0].name == "chb01_03.edf"
        )
        from hashlib import sha256

        # PhysioNet CHB-MIT 1.0.0 / SHA256SUMS.txt
        self.assertEqual(
            sha256(path.read_bytes()).hexdigest(),
            "4c4a95a9b4331aeaadadd538763eb2e735950d9aa615b85ee6246c784be8ae90",
        )
        self.assertEqual(
            sha256((path.parent / "chb01-summary.txt").read_bytes()).hexdigest(),
            "77e86183845192d147c88a9bb4263c2b4a32e936c6236029770f86ca2ea023db",
        )
        rec = load_chbmit(path, subject, events)
        self.assertEqual((rec.subject, rec.sfreq, rec.duration), ("chb01", 256, 3600))
        self.assertEqual(rec.events, ((2996.0, 3036.0),))
        self.assertEqual(rec.eeg_uv.shape, (21, 921600))
        self.assertGreater(np.ptp(rec.eeg_uv[0]), 0)
        direct = load_chbmit(path, subject, events, reader="numpy")
        np.testing.assert_allclose(rec.eeg_uv, direct.eeg_uv, rtol=1e-5, atol=1e-4)
        from neurotrace.windowing import window_layout

        _, labels, _ = window_layout(rec)
        self.assertEqual((len(labels), int(labels.sum())), (900, 10))
