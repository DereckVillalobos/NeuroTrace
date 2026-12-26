"""Shared raw and spectral window contracts on artificial signals."""

import unittest
from dataclasses import replace
from importlib.util import find_spec

import numpy as np

from neurotrace.data import Recording
from neurotrace.features import FEATURE_NAMES, windows
from neurotrace.windowing import WindowDataset, window_layout


def fixture():
    samples = np.arange(13 * 128) / 128
    # An exact 45-Hz bin tests the exclusive upper edge of the last band.
    signal = np.sin(2 * np.pi * 10 * samples) + np.sin(2 * np.pi * 45 * samples)
    return Recording(
        source="SYNTHETIC_ENGINEERING_ONLY",
        subject="sim-1",
        record_id="rec-1",
        sfreq=128,
        eeg_uv=np.stack([signal, signal]),
        events=((3.0, 4.0), (4.0, 4.75), (6.0, 6.5), (11.0, 12.5)),
        channel_names=("A", "B"),
    )


class TestWindowing(unittest.TestCase):
    def test_label_boundary_and_incomplete_tail(self):
        width, labels, intervals = window_layout(fixture())
        self.assertEqual(width, 512)
        # Separate sub-second annotations must not be summed.
        np.testing.assert_array_equal(labels, [1, 0, 1])
        np.testing.assert_array_equal(intervals, [[0, 4], [4, 8], [8, 12]])

    def test_no_cross_record_windows_or_shared_mutable_data(self):
        first = fixture()
        second = replace(first, record_id="rec-2", eeg_uv=first.eeg_uv + 10, events=())
        ds = WindowDataset(iter([first, second]))
        self.assertEqual(len(ds), 6)
        raw, label = ds[3]
        self.assertEqual(label, 0)
        self.assertEqual(raw.shape, (2, 512))
        self.assertEqual(raw.dtype, np.float32)
        self.assertTrue(raw.flags.c_contiguous)
        np.testing.assert_allclose(raw, second.eeg_uv[:, :512])
        raw[:] = 0
        np.testing.assert_allclose(ds[3][0], second.eeg_uv[:, :512])
        np.testing.assert_array_equal(ds[-1][0], ds[5][0])
        for i in (-7, 6):
            with self.assertRaises(IndexError):
                ds[i]

    def test_mismatched_partitions(self):
        rec = fixture()
        for partition in (
            [],
            [replace(rec, channel_names=())],
            [rec, replace(rec, sfreq=100)],
            [rec, replace(rec, channel_names=("B", "A"))],
            [rec, replace(rec, source="other")],
        ):
            with self.assertRaises(ValueError):
                WindowDataset(partition)

    def test_invalid_window_parameters(self):
        rec = fixture()
        for seconds in (0.5, np.nan, np.inf, 14):
            with self.assertRaises(ValueError):
                WindowDataset([rec], seconds)
        with self.assertRaises(ValueError):
            window_layout(replace(rec, sfreq=99))

    def test_spectral_parity_and_band_normalization(self):
        rec = fixture()
        dataset = WindowDataset([rec])
        features, labels, intervals = windows(rec)
        np.testing.assert_array_equal(labels, [label for _, label in dataset])
        np.testing.assert_array_equal(intervals, window_layout(rec)[2])
        median_bands = [
            i
            for i, name in enumerate(FEATURE_NAMES)
            if name.startswith("rel_") and name.endswith("_median")
        ]
        np.testing.assert_allclose(features[:, median_bands].sum(axis=1), 1.0)

    @unittest.skipUnless(find_spec("torch"), "Optional PyTorch is unavailable")
    def test_torch_default_collation(self):
        import torch
        from torch.utils.data import DataLoader

        loader = DataLoader(WindowDataset([fixture()]), batch_size=2, shuffle=False)
        signals, labels = next(iter(loader))
        self.assertEqual(tuple(signals.shape), (2, 2, 512))
        self.assertEqual(signals.dtype, torch.float32)
        self.assertEqual(labels.dtype, torch.int64)
        self.assertEqual(labels.tolist(), [1, 0])
