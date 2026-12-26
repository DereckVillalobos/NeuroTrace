"""Offline tests for the PhysioNet boundary. No clinical data or credentials."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from neurotrace.download import download_sample


SUMMARY = b"""File Name: chb01_03.edf
Number of Seizures in File: 1
Seizure Start Time: 20 seconds
Seizure End Time: 35 seconds
File Name: chb01_04.edf
Number of Seizures in File: 0
"""
META = "chb01/chb01-summary.txt"
POS = "chb01/chb01_03.edf"
NEG = "chb01/chb01_04.edf"


def manifest(files):
    return "".join(
        f"{hashlib.sha256(data).hexdigest()}  {name}\n" for name, data in files.items()
    ).encode("ascii")


class TestDownload(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.files = {META: SUMMARY, POS: b"positive", NEG: b"negative"}
        self.files["SHA256SUMS.txt"] = manifest(self.files)
        mock = patch(
            "neurotrace.download._open",
            side_effect=lambda key: io.BytesIO(self.files[key]),
        )
        # Do not present fixture hashes as verification of real recordings in CI logs.
        quiet = patch("neurotrace.download.print", create=True)
        quiet.start()
        self.addCleanup(quiet.stop)
        self.open = mock.start()
        self.addCleanup(mock.stop)

    def test_verify_new_and_cached_files(self):
        download_sample(self.root, ["chb01"])
        for name in (META, POS, NEG):
            self.assertEqual((self.root / name).read_bytes(), self.files[name])
        self.open.reset_mock()
        download_sample(self.root, ["chb01"])
        self.open.assert_called_once_with("SHA256SUMS.txt")

    def test_preexisting_mismatch_preserves_local_file(self):
        path = self.root / POS
        path.parent.mkdir()
        path.write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            download_sample(self.root, ["chb01"])
        self.assertEqual(path.read_bytes(), b"unexpected")
        self.assertFalse((self.root / NEG).exists())

    def test_incomplete_transfer_never_published(self):
        self.files[POS] = b"truncated"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            download_sample(self.root, ["chb01"])
        self.assertFalse((self.root / POS).exists())
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_summary_checked_before_parsing(self):
        self.files[META] = b"broken"
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            download_sample(self.root, ["chb01"])
        self.assertFalse((self.root / META).exists())

    def test_budget_across_files(self):
        files = {META: SUMMARY, POS: b"x" * (1024**2 - 1), NEG: b"yy"}
        self.files.update(files)
        self.files["SHA256SUMS.txt"] = manifest(files)
        with self.assertRaisesRegex(ValueError, "Download limit"):
            download_sample(self.root, ["chb01"], max_mb=1)
        self.assertTrue((self.root / POS).is_file())
        self.assertFalse((self.root / NEG).exists())
        self.assertFalse(list(self.root.rglob("*.part")))

    def test_bad_manifests(self):
        row = manifest({META: SUMMARY})
        for content in (row * 2, b"???", row, b"a" * (1024**2 + 1)):
            self.files["SHA256SUMS.txt"] = content
            with self.assertRaisesRegex(ValueError, "checksum"):
                download_sample(self.root, ["chb01"])
        self.assertFalse((self.root / POS).exists())

    def test_invalid_request_never_contacts_server(self):
        for cases in ([], ["../x"], ["chb00"], ["chb25"], ["chb01"] * 2):
            with self.assertRaises(ValueError):
                download_sample(self.root, cases)
        with self.assertRaises(ValueError):
            download_sample(self.root, ["chb01"], max_mb=0)
        self.open.assert_not_called()

    def test_local_integrity_is_offline_and_fail_closed(self):
        from neurotrace.download import read_checksums, verify_local

        path = self.root / POS
        path.parent.mkdir()
        path.write_bytes(self.files[POS])
        catalog = self.root / "SHA256SUMS.txt"
        catalog.write_bytes(self.files["SHA256SUMS.txt"])
        checksums = read_checksums(catalog)
        verify_local(path, checksums)
        with self.assertRaisesRegex(ValueError, "Missing official"):
            verify_local(path, {})
        path.write_bytes(b"different")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            verify_local(path, checksums)
        with self.assertRaises(FileNotFoundError):
            verify_local(self.root / NEG, checksums)
        self.open.assert_not_called()
