"""Synthetic TUSZ sidecars and minimal EDF files with independent header geometry."""

import unittest
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from neurotrace.tusz import (
    Annotation,
    Event,
    TUSZDependencyError,
    TUSZError,
    inspect_edf,
    merge_events,
    read_annotations,
    read_eeg,
)

_HEADER = "channel,start_time,stop_time,label,confidence\n"
_SCALP = (
    ("EEG Fp1-REF", "uV", 128, 12),
    ("EEG F7-REF", "mV", 256, 1),
    ("EEG T3-LE", "V", 256, 0),
    ("ECG EKG", "mV", 512, 0),
)


def write_synthetic_edf(
    path: Path,
    channels: tuple[tuple[str, str, int, int], ...] = _SCALP,
    *,
    records: int = 4,
    declared_records: int | None = None,
    reserved: str = "",
    record_seconds: float = 1.0,
) -> None:
    """Write constant-valued channels with unity physical scaling in native units."""
    count = len(channels)
    declared = records if declared_records is None else declared_records
    fields = (
        ("0", 8),
        ("SYNTHETIC", 80),
        ("SYNTHETIC", 80),
        ("01.01.0000.00.00", 16),
        (256 * (1 + count), 8),
        (reserved, 44),
        (declared, 8),
        (record_seconds, 8),
        (count, 4),
    )
    header = "".join(f"{value:<{width}}" for value, width in fields)
    header += "".join(f"{name:<16}" for name, _, _, _ in channels)
    header += " " * (80 * count)
    header += "".join(f"{unit:<8}" for _, unit, _, _ in channels)
    for value in (-32768, 32767, -32768, 32767):
        header += f"{value:<8}" * count
    header += " " * (80 * count)
    header += "".join(f"{rate:<8}" for _, _, rate, _ in channels)
    header += " " * (32 * count)

    record = b"".join(
        np.full(rate, value, dtype="<i2").tobytes() for _, _, rate, value in channels
    )
    path.write_bytes(header.encode("latin-1") + record * records)


class TestAnnotations(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "synthetic.csv"

    def test_typed_multichannel_csv(self):
        self.path.write_text(
            "\ufeff# version = csv_v1.0.0\n# duration = 10 secs\n\n"
            + _HEADER
            + " Fp1-F7,1,3,ABSZ,0.9\nF7-T3,2,5,absz,1\n"
            + "FP1-F7,5,6,absz,1\nFP1-F7,3,7,mysz,1\nall,0,10,bckg,1\n",
            encoding="utf-8",
        )
        rows = read_annotations(self.path, duration=10.0)
        self.assertEqual(rows[0], Annotation("FP1-F7", 1.0, 3.0, "absz", 0.9))
        self.assertEqual(rows[1].channel, "F7-T7")
        self.assertEqual(len(rows), 5)
        self.assertEqual(
            merge_events(rows),
            (
                Event(0.0, 10.0, "bckg"),
                Event(1.0, 5.0, "absz"),
                Event(3.0, 7.0, "mysz"),
                Event(5.0, 6.0, "absz"),
            ),
        )
        self.assertEqual(merge_events(reversed(rows + rows)), merge_events(rows))

    def test_binary_sidecar_and_rounded_eof(self):
        path = self.path.with_suffix(".csv_bi")
        path.write_text(
            "# duration = 4.0005 seconds\nlabel,channel,stop_time,start_time,confidence\n"
            'seiz,"TERM",4.0005,3,1\nbckg,TERM,3,0,1\n',
            encoding="utf-8",
        )
        self.assertEqual(
            read_annotations(path, duration=4),
            (
                Annotation("TERM", 3, 4, "seiz", 1),
                Annotation("TERM", 0, 3, "bckg", 1),
            ),
        )
        self.assertEqual(read_annotations(path)[0].stop, 4.0005)

    def test_binary_sidecar_requires_term_and_accepts_explicit_subtype(self):
        path = self.path.with_suffix(".csv_bi")
        path.write_text(_HEADER + "TERM,0,1,absz,1\n", encoding="utf-8")
        self.assertEqual(read_annotations(path)[0].label, "absz")
        path.write_text(_HEADER + "Fp1-F7,0,1,absz,1\n", encoding="utf-8")
        with self.assertRaisesRegex(TUSZError, "TERM"):
            read_annotations(path)

    def test_missing_declared_duration_is_supported(self):
        self.path.write_text(_HEADER + "all,0,1,absz,1\n", encoding="utf-8")
        self.assertEqual(read_annotations(self.path)[0].stop, 1)

    def test_invalid_annotation_cases(self):
        cases = (
            ("all,NaN,3,absz,1\n", "interval"),
            ("all,1,inf,absz,1\n", "interval"),
            ("all,3,3,absz,1\n", "interval"),
            ("all,-0.1,3,absz,1\n", "interval"),
            ("all,1,3,absz,2\n", "confidence"),
            ("all,1,3,absz,nan\n", "confidence"),
            ("all,1,3,new_label,1\n", "label"),
            (",1,3,absz,1\n", "channel"),
            ("all,1,3,absz,1,extra\n", "width"),
            ("all,1,3,absz\n", "width"),
            ("all,1,5,absz,1\n", "exceeds"),
            ("all,4,4.0005,absz,1\n", "exceeds"),
            ("all,1,invalid,absz,1\n", "parse"),
            ('"unterminated,1,3,absz,1\n', "parse"),
            ("", "no intervals"),
        )
        for line, problem in cases:
            with self.subTest(line=line):
                self.path.write_text(_HEADER + line, encoding="utf-8")
                with self.assertRaisesRegex(TUSZError, problem):
                    read_annotations(self.path, duration=4)

    def test_invalid_metadata_and_header(self):
        for preamble in (
            "# duration =\n",
            "# duration = nan secs\n",
            "# duration = 4\n# duration = 4\n",
        ):
            with self.subTest(preamble=preamble):
                self.path.write_text(
                    preamble + _HEADER + "all,1,2,absz,1\n", encoding="utf-8"
                )
                with self.assertRaisesRegex(TUSZError, "metadata"):
                    read_annotations(self.path)
        self.path.write_text("channel,start,stop,label,confidence\n", encoding="utf-8")
        with self.assertRaisesRegex(TUSZError, "columns"):
            read_annotations(self.path)
        self.path.write_text(
            "# duration = 4\n" + _HEADER + "all,1,2,absz,1\n", encoding="utf-8"
        )
        with self.assertRaisesRegex(TUSZError, "disagree"):
            read_annotations(self.path, duration=5)
        with self.assertRaisesRegex(TUSZError, "recording duration"):
            read_annotations(self.path, duration=0)
        with self.assertRaisesRegex(TUSZError, "sidecar"):
            read_annotations(self.path.with_suffix(".txt"))


class TestEDF(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "synthetic.edf"

    def test_header_channel_order_rates_and_reference(self):
        write_synthetic_edf(self.path)
        info = inspect_edf(self.path)
        self.assertEqual(info.channels, ("FP1", "F7", "T7"))
        self.assertEqual(info.references, ("REF", "REF", "LE"))
        self.assertEqual(info.source_sfreqs, (128, 256))
        self.assertEqual((info.n_samples, info.sfreq, info.duration), (1024, 256, 4))
        selected = inspect_edf(self.path, channels=("EEG Fp1-REF",))
        self.assertEqual((selected.n_samples, selected.source_sfreqs), (512, (128,)))

    def test_unknown_declared_record_count_and_record_duration(self):
        write_synthetic_edf(self.path, declared_records=-1, record_seconds=0.5)
        info = inspect_edf(self.path)
        self.assertEqual((info.n_samples, info.sfreq, info.duration), (1024, 512, 2))

    def test_fail_on_truncated_extra_payload_or_noncontiguous_layout(self):
        write_synthetic_edf(self.path)
        signal = self.path.read_bytes()
        for corrupted in (signal[:-1], signal + b"\0", signal[:100]):
            with self.subTest(size=len(corrupted)):
                self.path.write_bytes(corrupted)
                with self.assertRaises(TUSZError):
                    inspect_edf(self.path)
        write_synthetic_edf(self.path, declared_records=5)
        with self.assertRaisesRegex(TUSZError, "payload"):
            inspect_edf(self.path)
        write_synthetic_edf(self.path, reserved="EDF+D")
        with self.assertRaisesRegex(TUSZError, "unsupported"):
            inspect_edf(self.path)

    def test_missing_duplicate_or_reference_errors(self):
        write_synthetic_edf(self.path)
        for channels, message in (
            (("F8",), "missing"),
            (("FP1", "FP1"), "unique"),
            ((), "unique"),
            (("FP1-LE",), "different reference"),
            (("T3-F7",), "common reference"),
            (("ECG",), "Invalid requested"),
        ):
            with (
                self.subTest(channels=channels),
                self.assertRaisesRegex(TUSZError, message),
            ):
                inspect_edf(self.path, channels=channels)
        write_synthetic_edf(self.path, (("T7", "uV", 256, 0), ("T3", "uV", 256, 0)))
        with self.assertRaisesRegex(TUSZError, "Ambiguous"):
            inspect_edf(self.path)
        write_synthetic_edf(self.path, (("EKG", "mV", 256, 0),))
        with self.assertRaisesRegex(TUSZError, "no recognizable"):
            inspect_edf(self.path)

    def test_unknown_units_or_degenerate_calibration(self):
        write_synthetic_edf(self.path, (("Fp1", "invalid", 128, 0),))
        with self.assertRaisesRegex(TUSZError, "units"):
            inspect_edf(self.path)
        write_synthetic_edf(self.path, (("Fp1", "uV", 128, 0),))
        signal = self.path.read_bytes()
        self.path.write_bytes(signal[:360] + b"32767   " + signal[368:])
        with self.assertRaisesRegex(TUSZError, "calibration"):
            inspect_edf(self.path)

    def test_memory_budget_and_missing_optional_reader(self):
        write_synthetic_edf(self.path)
        with self.assertRaisesRegex(TUSZError, "memory budget"):
            read_eeg(self.path, max_bytes=1)
        with (
            patch.dict("sys.modules", {"mne": None}),
            self.assertRaises(TUSZDependencyError),
        ):
            read_eeg(self.path)

    @unittest.skipUnless(find_spec("mne"), "MNE extra is required")
    def test_mne_mixed_rate_calibration_and_bipolar_projection(self):
        write_synthetic_edf(self.path)
        signal = read_eeg(self.path, channels=("F7", "FP1-F7", "T7"))
        self.assertEqual(
            signal.info, inspect_edf(self.path, channels=("F7", "FP1-F7", "T7"))
        )
        self.assertEqual(signal.info.references, ("REF", None, "LE"))
        self.assertEqual(signal.data.dtype, np.float32)
        self.assertEqual(signal.data.shape, (3, 1024))
        np.testing.assert_allclose(signal.data[0], 1e-3)
        np.testing.assert_allclose(signal.data[1], 12e-6 - 1e-3)
        np.testing.assert_array_equal(signal.data[2], 0)

    @unittest.skipUnless(find_spec("mne"), "MNE extra is required")
    def test_mne_exact_and_reversed_bipolar_channel_polarity(self):
        write_synthetic_edf(self.path, (("F7-T3", "µV", 128, 15),))
        signal = read_eeg(self.path, channels=("T7-F7", "F7-T7"))
        self.assertEqual(signal.info.references, (None, None))
        self.assertEqual(signal.info.sfreq, 128)
        np.testing.assert_allclose(signal.data[0], -15e-6)
        np.testing.assert_allclose(signal.data[1], 15e-6)

    @unittest.skipUnless(find_spec("mne"), "MNE extra is required")
    def test_decoder_error_does_not_expose_source_details(self):
        write_synthetic_edf(self.path)
        with (
            patch(
                "mne.io.read_raw_edf",
                side_effect=RuntimeError("synthetic private detail"),
            ),
            self.assertRaisesRegex(
                TUSZError, "^MNE could not decode the EDF signal$"
            ) as error,
        ):
            read_eeg(self.path)
        self.assertTrue(error.exception.__suppress_context__)


if __name__ == "__main__":
    unittest.main()
