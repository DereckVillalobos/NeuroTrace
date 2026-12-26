"""Offline TUSZ pipeline tests using only generated signals and annotations."""

import importlib.util
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np

from neurotrace.features import FEATURE_NAMES
from neurotrace.tusz import EDFInfo, EEGSignal, Event, inspect_edf
from neurotrace.tusz_cohort import TuszRecording
from neurotrace.tusz_pipeline import (
    PipelineConfig,
    TuszWindowDataset,
    fit_train_normalization,
)

CHANNELS = ("F3-C3",)
CONFIG = PipelineConfig(CHANNELS)


def recording(
    name, events, *, split="train", patient=None, sfreq=256, duration=16, refs=(None,)
):
    info = EDFInfo(round(duration * sfreq), duration, sfreq, CHANNELS, refs, (sfreq,))
    return TuszRecording(
        Path(f"/synthetic/{name}.edf"),
        split,
        patient or name,
        f"{split}/{name}",
        info,
        tuple(Event(*event) for event in events),
        "csv_bi",
        (),
        0,
    )


def specs(*records):
    infos = {rec.path: rec.info for rec in records}

    def load(path, **_kwargs):
        info = infos[path]
        time = np.arange(info.n_samples) / info.sfreq
        amplitude = 2e-5 if path.stem == "train_a" else 5e-5
        signal = (amplitude * np.sin(2 * np.pi * 3 * time)).astype(np.float32)
        return EEGSignal(info, signal[None, :])

    return (
        patch(
            "neurotrace.tusz_pipeline.inspect_edf",
            side_effect=lambda path, **_: infos[path],
        ),
        patch("neurotrace.tusz_pipeline.read_eeg", side_effect=load),
    )


class TestWindowLabels(unittest.TestCase):
    def test_mixed_unknown_and_other_are_distinct(self):
        fixture = recording(
            "a",
            [
                (0, 4, "bckg"),
                (4, 5.5, "absz"),
                (5.5, 8, "bckg"),
                (8, 12, "fnsz"),
                (12, 14, "seiz"),
                (14, 16, "absz"),
                (16, 17, "absz"),
                (17, 20, "bckg"),
                (20, 20.5, "absz"),
                (20.5, 24, "bckg"),
                (24, 28, "absz"),
                (27, 28, "fnsz"),
            ],
            duration=32,
        )
        header, decode = specs(fixture)
        with header, decode as mock:
            drop = TuszWindowDataset([fixture], CONFIG, split="train")
            cfg = replace(
                CONFIG, mixed_policy="threshold", include_other_seizures=False
            )
            keep = TuszWindowDataset([fixture], cfg, split="train")
            mock.assert_not_called()
        self.assertEqual(
            [drop.window(i).kind for i in range(len(drop))],
            [
                "background",
                "other_seizure",
            ],
        )
        self.assertEqual(
            drop.window_counts,
            {
                "background": 1,
                "other_seizure": 1,
                "mixed": 3,
                "unknown": 2,
                "conflict": 1,
            },
        )
        self.assertEqual([keep.window(i).label for i in range(len(keep))], [0, 1, 1])
        self.assertEqual(keep.window_counts["excluded_other"], 1)
        self.assertEqual(keep.window_counts["mixed"], 1)
        self.assertEqual((keep.window(-1).start, keep.window(-1).stop), (16, 20))

    def test_half_open_overlapping_windows_and_tail(self):
        fixture = recording("a", [(0, 4, "absz"), (4, 9.25, "bckg")], duration=9.25)
        header, decode = specs(fixture)
        with header, decode:
            data = TuszWindowDataset(
                [fixture], replace(CONFIG, stride_seconds=2), split="train"
            )
        self.assertEqual([data.window(i).start for i in range(len(data))], [0, 4])
        self.assertEqual([data.window(i).label for i in range(len(data))], [1, 0])
        self.assertEqual(data.window_counts["mixed"], 1)
        with self.assertRaises(IndexError):
            data[len(data)]

    def test_invalid_configurations(self):
        for values in (
            {"channels": ()},
            {"channels": ("F3", "F3")},
            {"high_hz": 64},
            {"window_seconds": 0.001},
            {"stride_seconds": float("nan")},
            {"filter_order": 0},
            {"min_absence_fraction": 0},
            {"seed": -1},
            {"cache_bytes": -1},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(CONFIG, **values)

    def test_rejects_leakage_duplicates_and_missing_partition(self):
        train = recording("a", [], patient="same")
        dev = recording("b", [], split="dev", patient="same")
        split_errors = [
            ([train, dev], "train", "multiple official"),
            ([train, train], "train", "Repeated"),
            ([train], "unknown", "Unknown official"),
            ([train], "eval", "no records"),
        ]
        for records, split, message in split_errors:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                TuszWindowDataset(records, CONFIG, split=split)

    def test_rejects_bad_signal_or_label_time(self):
        missing = recording("a", [(0, 17, "absz")])
        very_slow = recording("b", [], sfreq=80)
        different_ref = recording("c", [], refs=("REF",))
        header, decode = specs(missing, very_slow, different_ref)
        with header, decode:
            for records, cfg, message in (
                ([missing], CONFIG, "exceed EDF duration"),
                ([very_slow], CONFIG, "native Nyquist"),
                ([missing, different_ref], CONFIG, "Inconsistent EEG references"),
                ([missing], replace(CONFIG, max_record_bytes=128), "working set"),
            ):
                with (
                    self.subTest(message=message),
                    self.assertRaisesRegex(ValueError, message),
                ):
                    TuszWindowDataset(records, cfg, split="train")


class TestPipelineSignals(unittest.TestCase):
    def setUp(self):
        events = [(0, 8, "absz"), (8, 16, "bckg")]
        self.train_a = recording("train_a", events)
        self.train_b = recording("train_b", events, sfreq=250)
        self.dev = recording("dev_a", events, split="dev")

    def test_lazy_cache_copy_features_and_determinism(self):
        cfg = replace(CONFIG, cache_bytes=CONFIG.target_sfreq * 16 * 4)
        header, decode = specs(self.train_a, self.train_b)
        with header, decode as mock:
            dataset = TuszWindowDataset(
                [self.train_b, self.train_a], cfg, split="train"
            )
            mock.assert_not_called()
            first, label = dataset[0]
            second, _ = dataset[0]
            self.assertEqual(mock.call_count, 1)
            self.assertEqual(
                (first.shape, first.dtype, label), ((1, 512), np.float32, 1)
            )
            first[:] = 0
            np.testing.assert_array_equal(second, dataset[0][0])
            self.assertEqual(mock.call_count, 1)
            features, label = dataset.features(1)
            self.assertEqual(features.shape, (len(FEATURE_NAMES),))
            self.assertTrue(np.isfinite(features).all())
            self.assertGreater(features[FEATURE_NAMES.index("rel_delta_median")], 0.9)
            self.assertEqual(label, 1)
            self.assertEqual(dataset.window(4).record_id, self.train_b.id)
            self.assertEqual(dataset[4][0].shape, second.shape)
            self.assertEqual(len(dataset._cache), 1)
            self.assertFalse(dataset.__getstate__()["_cache"])
            np.testing.assert_array_equal(second, dataset[0][0])
            self.assertEqual(mock.call_count, 3)

    def test_train_only_statistics_and_grouped_holdout(self):
        header, decode = specs(self.train_a, self.train_b, self.dev)
        with header, decode as mock:
            stats = fit_train_normalization([self.train_b, self.train_a], CONFIG)
            again = fit_train_normalization([self.train_a, self.train_b], CONFIG)
            self.assertEqual(stats, again)
            self.assertEqual(stats.train_records, (self.train_a.id, self.train_b.id))
            self.assertEqual(stats.sample_count, 4096)
            self.assertEqual(mock.call_count, 4)
            self.assertTrue(
                all(call.args[0] != self.dev.path for call in mock.call_args_list)
            )
            with self.assertRaisesRegex(ValueError, "train records"):
                fit_train_normalization([self.train_a, self.dev], CONFIG)
            with self.assertRaisesRegex(ValueError, "fit patients"):
                TuszWindowDataset(
                    [self.train_b],
                    CONFIG,
                    split="train",
                    normalization=stats,
                    held_out=True,
                )
            with self.assertRaisesRegex(ValueError, "incompatible"):
                TuszWindowDataset(
                    [self.dev],
                    replace(CONFIG, low_hz=1.0),
                    split="dev",
                    normalization=stats,
                )
            data = TuszWindowDataset(
                [self.train_a, self.dev], CONFIG, split="dev", normalization=stats
            )
            plain = TuszWindowDataset([self.dev], CONFIG, split="dev")
            normalized, _ = data[0]
            uv, _ = plain[0]
            expected = (uv.astype(np.float64) - stats.mean_uv[0]) / stats.scale_uv[0]
            np.testing.assert_array_equal(normalized, expected.astype(np.float32))
            np.testing.assert_array_equal(data.features(0)[0], plain.features(0)[0])
            training = TuszWindowDataset(
                [self.train_a, self.train_b], CONFIG, split="train", normalization=stats
            )
            all_values = np.concatenate([training[i][0] for i in range(len(training))])
            self.assertAlmostEqual(float(all_values.mean()), 0, places=6)
            self.assertAlmostEqual(float(all_values.std()), 1, places=6)

    def test_constant_signal_at_target_rate(self):
        record = recording("constant", [(0, 4, "bckg")], sfreq=128, duration=4)
        signal = EEGSignal(record.info, np.zeros((1, 512), dtype=np.float32))
        with (
            patch("neurotrace.tusz_pipeline.inspect_edf", return_value=record.info),
            patch("neurotrace.tusz_pipeline.read_eeg", return_value=signal),
            patch("neurotrace.tusz_pipeline.resample_poly") as resample,
        ):
            norm = fit_train_normalization([record], CONFIG)
            self.assertEqual(norm.scale_uv, (1.0,))
            data = TuszWindowDataset(
                [record], CONFIG, split="train", normalization=norm
            )
            np.testing.assert_array_equal(data[0][0], np.zeros((1, 512)))
            np.testing.assert_array_equal(
                data.features(0)[0], np.zeros(len(FEATURE_NAMES))
            )
            resample.assert_not_called()

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "install .[torch] for PyTorch"
    )
    def test_cpu_dataloader_collation_and_seed(self):
        from torch.utils.data import DataLoader

        header, decode = specs(self.train_a)
        with header, decode:
            dataset = TuszWindowDataset([self.train_a], CONFIG, split="train")
            batches_a = list(
                DataLoader(
                    dataset,
                    batch_size=2,
                    shuffle=True,
                    generator=dataset.torch_generator(),
                )
            )
            batches_b = list(
                DataLoader(
                    dataset,
                    batch_size=2,
                    shuffle=True,
                    generator=dataset.torch_generator(),
                )
            )
        self.assertEqual(len(batches_a), 2)
        for (x_a, y_a), (x_b, y_b) in zip(batches_a, batches_b):
            self.assertEqual(tuple(x_a.shape), (2, 1, 512))
            self.assertTrue(x_a.equal(x_b) and y_a.equal(y_b))


def write_edf(path, rate, reference):
    seconds = 12
    labels = [f"EEG F3-{reference}", f"EEG C3-{reference}"]
    n = len(labels)
    header = (
        f"{'0':8}{'X':80}{'X':80}01.01.0000.00.00"
        f"{256 * (1 + n):<8}{'':44}{seconds:<8}{1:<8}{n:<4}"
    )
    header += "".join(f"{name:<16}" for name in labels)
    for value, width in (
        ("", 80),
        ("uV", 8),
        (-32768, 8),
        (32767, 8),
        (-32768, 8),
        (32767, 8),
        ("", 80),
        (rate, 8),
        ("", 32),
    ):
        header += f"{value:<{width}}" * n
    time = np.arange(rate * seconds) / rate
    eeg = 100 * np.sin(2 * np.pi * 3 * time) + 1000 * np.sin(2 * np.pi * 122 * time)
    data = np.stack((eeg, np.zeros_like(eeg))).reshape(n, seconds, rate)
    samples = np.rint(data).transpose(1, 0, 2).astype("<i2")
    path.write_bytes(header.encode("ascii") + samples.tobytes())


@unittest.skipUnless(importlib.util.find_spec("mne"), "install .[edf] for MNE")
class TestSyntheticEdfPipeline(unittest.TestCase):
    def test_bipolar_output_multiple_rates_and_antialiasing(self):
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for rate, reference in ((250, "LE"), (256, "REF")):
                rec = recording(str(rate), [(0, 12, "absz")], duration=12)
                path = Path(tmp) / rec.path.name
                write_edf(path, rate, reference)
                files.append(replace(rec, path=path, info=inspect_edf(path)))
            dataset = TuszWindowDataset(files, CONFIG, split="train")
            self.assertEqual(len(dataset), 6)
            self.assertEqual(dataset.references, (None,))
            x250, _ = dataset[1]
            x256, _ = dataset[4]
            ideal = 100 * np.sin(2 * np.pi * 3 * np.arange(512) / 128)
            for window in (x250[0], x256[0]):
                np.testing.assert_allclose(window, ideal, atol=2.5)
                frequencies = np.abs(np.fft.rfft(window)) / 256
                self.assertAlmostEqual(float(frequencies[12]), 100, delta=0.5)
                # 122 Hz would alias to 6 Hz when downsampling to 128 Hz.
                self.assertLess(frequencies[24], 0.1)
