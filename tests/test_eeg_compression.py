"""Bitstream, corpus isolation and CPU integration on synthetic EEG only."""

from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import BytesIO, StringIO
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from neurotrace.cli import main
from neurotrace.eeg_codec import (
    CodecError,
    _HEADER,
    _MAGIC,
    decode,
    encode,
    haar_forward,
    haar_inverse,
    inspect_stream,
    reference_parameter,
)
from neurotrace.eeg_compression_commands import read_window_npy
from neurotrace.eeg_compression_metrics import Measurements, pareto, roundtrip

if find_spec("torch"):
    import torch

    from neurotrace.eeg_autoencoder import load_model, train_autoencoder
    from neurotrace.tusz_cnn import CompactEEGCNN, checkpoint_bytes, cpu_reproducible


def artificial(n=3):
    t = np.arange(512) / 128
    channel = 23 * np.sin(2 * np.pi * 3 * t) + 5 * np.cos(2 * np.pi * 17 * t)
    signal = np.stack((channel, -0.6 * channel)).astype(np.float32)
    return np.stack([signal * (1 + i / 10) for i in range(n)])


def invoke(argv):
    output, errors = StringIO(), StringIO()
    with redirect_stdout(output), redirect_stderr(errors):
        code = main(argv)
    assert not errors.getvalue()
    return code, json.loads(output.getvalue())


class TestBitstreams(unittest.TestCase):
    def test_ladder_effective_bytes_and_signal_roundtrips(self):
        x = artificial()
        x[0, 0, 0] = -0.0
        self.assertEqual(decode(encode(x, "zlib")).tobytes(), x.tobytes())
        np.testing.assert_allclose(haar_inverse(haar_forward(x)), x, atol=1e-12)
        for method in ("uniform", "haar"):
            previous = x.nbytes + 100
            for ratio in (2, 4, 8, 16, 32):
                with self.subTest(method=method, ratio=ratio):
                    parameter = reference_parameter(method, ratio)
                    payload = encode(x, method, parameter)
                    self.assertLess(len(payload), previous)
                    self.assertEqual(
                        len(payload), inspect_stream(payload).encoded_bytes
                    )
                    self.assertEqual(
                        len(payload),
                        _HEADER.size
                        + len(x)
                        * (
                            16 + 1024 * parameter // 8
                            if method == "uniform"
                            else 4 + 4 * parameter
                        ),
                    )
                    recovered = decode(payload)
                    self.assertEqual(recovered.shape, x.shape)
                    self.assertTrue(np.isfinite(recovered).all())
                    previous = len(payload)
        constant = np.full((1, 2, 512), 4.5, dtype=np.float32)
        np.testing.assert_array_equal(decode(encode(constant, "uniform", 1)), constant)

    def test_bad_crc_header_and_bounded_zlib(self):
        x = artificial()
        valid = encode(x, "zlib")
        too_large = zlib.compress(bytes(2 * 4096))
        header = _HEADER.pack(_MAGIC, 1, 0, 0, 1, len(too_large), 0)
        bomb = (
            header[:-4]
            + zlib.crc32(too_large, zlib.crc32(header[:-4])).to_bytes(4, "little")
            + too_large
        )
        with self.assertRaisesRegex(CodecError, "Unexpected zlib output length"):
            decode(bomb)
        for payload in (
            valid[:8],
            valid[:-1],
            valid[:-1] + bytes([valid[-1] ^ 1]),
            bomb,
        ):
            with self.subTest(length=len(payload)), self.assertRaises(CodecError):
                decode(payload)
        with self.assertRaises(CodecError):
            encode(x.astype(np.float64), "haar", 2)
        with self.assertRaises(CodecError):
            encode(x, "uniform", 3)

    def test_reject_duplicate_wavelet_positions(self):
        valid = encode(artificial(1), "haar", 2)
        head = list(_HEADER.unpack_from(valid))
        body = bytearray(valid[_HEADER.size :])
        body[6:8] = body[4:6]
        head[-1] = zlib.crc32(body, zlib.crc32(valid[: _HEADER.size - 4]))
        with self.assertRaisesRegex(CodecError, "wavelet coefficients"):
            decode(_HEADER.pack(*head) + body)

    def test_metrics_and_front_use_real_bytes(self):
        orig = artificial(2)
        lossless, lossy = Measurements(), Measurements()
        roundtrip(orig, "zlib", 0, None, lossless, profile_allocation=True)
        roundtrip(orig, "uniform", 4, None, lossy, profile_allocation=True)
        a, b = lossless.summary(), lossy.summary()
        self.assertEqual(a["mse_uv2"], 0)
        self.assertIsNone(a["snr_db"])
        self.assertTrue(a["zero_squared_error"])
        self.assertEqual(a["band_fraction_mae"]["2p5_to_4_hz"], 0)
        self.assertGreater(b["rmse_uv"], 0)
        self.assertGreater(b["representative_python_peak_bytes"], 0)
        self.assertAlmostEqual(b["effective_ratio"], orig.nbytes / b["encoded_bytes"])
        a["mean_fold_ap"], b["mean_fold_ap"] = 1.0, 0.5
        self.assertNotIn(
            "dominated",
            pareto(
                {
                    "a": a,
                    "b": b,
                    "dominated": {**b, "mean_fold_ap": 0.1, "bits_per_sample": 200},
                }
            ),
        )

    def test_file_roundtrip_permissions_and_bad_npy(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, stream, reconstruction = (
                root / "in.npy",
                root / "x.tusz-ntc",
                root / "out.npy",
            )
            np.save(source, artificial(), allow_pickle=False)
            status, report = invoke(
                [
                    "compress-eeg",
                    "--input",
                    str(source),
                    "--out",
                    str(stream),
                    "--codec",
                    "zlib",
                ]
            )
            self.assertEqual(status, 0, report)
            self.assertEqual(report["encoded_bytes"], stream.stat().st_size)
            self.assertEqual(stat.S_IMODE(stream.stat().st_mode), 0o600)
            self.assertEqual(
                invoke(["audit-tusz-compression", "--input", str(stream)])[0], 0
            )
            self.assertEqual(
                invoke(
                    [
                        "decompress-eeg",
                        "--input",
                        str(stream),
                        "--out",
                        str(reconstruction),
                    ]
                )[0],
                0,
            )
            np.testing.assert_array_equal(
                read_window_npy(source), read_window_npy(reconstruction)
            )
            self.assertEqual(
                invoke(
                    [
                        "decompress-eeg",
                        "--input",
                        str(stream),
                        "--out",
                        str(reconstruction),
                    ]
                )[0],
                1,
            )
            buffer = BytesIO()
            np.save(buffer, np.array([{"untrusted": "pickle"}]))
            source.write_bytes(buffer.getvalue())
            with self.assertRaises(CodecError):
                read_window_npy(source)


@unittest.skipUnless(find_spec("torch"), "Optional PyTorch")
class TestNeuralCodec(unittest.TestCase):
    def test_train_scales_task_loss_decoder_and_repeat(self):
        windows = artificial(4)
        held = windows.copy()
        held[2:] *= 900
        subset = np.array([0, 1])
        with cpu_reproducible(1):
            teacher = CompactEEGCNN().eval()
            before = checkpoint_bytes(teacher)
            settings = dict(channels=4, epochs=1, batch_size=2, seed=22)
            pure, _ = train_autoencoder(torch.from_numpy(windows), subset, **settings)
            replay, _ = train_autoencoder(torch.from_numpy(held), subset, **settings)
            task, curve = train_autoencoder(
                torch.from_numpy(windows), subset, teacher=teacher, **settings
            )
            self.assertEqual(pure.to_bytes(), replay.to_bytes())
            self.assertNotEqual(task.to_bytes(), pure.to_bytes())
            self.assertEqual(before, checkpoint_bytes(teacher))
            self.assertTrue(
                all(parameter.grad is None for parameter in teacher.parameters())
            )
            self.assertIsNotNone(curve["learning_curve"][0]["teacher_soft_bce"])
            decoder = load_model(task.to_bytes(decoder_only=True))
            stream = encode(windows, "autoencoder", 4, task)
            self.assertEqual(len(stream), _HEADER.size + 32 + 4 * 4 * 64)
            np.testing.assert_allclose(decode(stream, decoder), decode(stream, task))
            with self.assertRaises(CodecError):
                decode(stream, pure)
            with self.assertRaises(CodecError):
                encode(windows, "autoencoder", 4, decoder)
            with self.assertRaises(CodecError):
                load_model(task.to_bytes()[:-1])
            with TemporaryDirectory() as tmp:
                root = Path(tmp)
                model_path = root / "model.tusz-ntae"
                model_path.write_bytes(task.to_bytes())
                src = root / "windows.npy"
                np.save(src, windows)
                bitstream, recovered = root / "sample.tusz-ntc", root / "decoded.npy"
                code, _ = invoke(
                    [
                        "compress-eeg",
                        "--input",
                        str(src),
                        "--out",
                        str(bitstream),
                        "--codec",
                        "autoencoder",
                        "--model",
                        str(model_path),
                    ]
                )
                self.assertEqual(code, 0)
                self.assertEqual(
                    invoke(
                        [
                            "decompress-eeg",
                            "--input",
                            str(bitstream),
                            "--out",
                            str(recovered),
                            "--model",
                            str(model_path),
                        ]
                    )[0],
                    0,
                )
                np.testing.assert_array_equal(
                    read_window_npy(recovered), decode(stream, task)
                )


@unittest.skipUnless(
    find_spec("torch") and find_spec("mne"), "Optional PyTorch and MNE"
)
class TestCompressionIntegration(unittest.TestCase):
    def test_same_frozen_cohort_grouped_train_and_dev(self):
        from test_tusz_cnn import generated
        from neurotrace.eeg_compression_experiment import _learn, _run_point
        from neurotrace.tusz_cohort import _read_record
        from neurotrace.tusz_experiment import environment_versions

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(4):
                generated(root, "train", f"synthetictrain{i}", 20 + i)
            generated(root, "dev", "syntheticdev", 50)
            generated(root, "eval", "syntheticeval", 63).write_bytes(b"held out")
            old_run, new_run = root / "cnn", root / "comparison"
            with patch(
                "neurotrace.tusz_deep_experiment.environment_versions",
                return_value={**environment_versions(), "neurotrace": "0.5.0"},
            ):
                code, result = invoke(
                    [
                        "benchmark-tusz-cnn",
                        "--data",
                        tmp,
                        "--out",
                        str(old_run),
                        "--folds",
                        "2",
                        "--epochs",
                        "1",
                        "--threads",
                        "1",
                    ]
                )
            self.assertEqual(code, 0, result)
            with (
                patch(
                    "neurotrace.tusz_cohort._read_record", wraps=_read_record
                ) as reader,
                patch(
                    "neurotrace.eeg_compression_experiment._learn", wraps=_learn
                ) as learn,
                patch(
                    "neurotrace.eeg_compression_experiment._run_point", wraps=_run_point
                ) as scoring,
            ):
                code, result = invoke(
                    [
                        "benchmark-tusz-compression",
                        "--data",
                        tmp,
                        "--cnn-run",
                        str(old_run),
                        "--out",
                        str(new_run),
                        "--ratios",
                        "8",
                        "--ae-epochs",
                        "1",
                        "--teacher-epochs",
                        "1",
                        "--threads",
                        "1",
                        "--stream-windows",
                        "4",
                    ]
                )
            self.assertEqual(code, 0, result)
            self.assertEqual(
                {call.args[0].split for call in reader.call_args_list}, {"train", "dev"}
            )
            for fit, held in zip(learn.call_args_list, scoring.call_args_list):
                self.assertTrue(
                    all("train" in group for group in fit.args[0].table.groups)
                )
                if held.args[0] is fit.args[0]:
                    self.assertFalse(
                        set(fit.args[0].table.groups[fit.args[1]])
                        & set(held.args[0].table.groups[held.args[1]])
                    )
            report = json.loads((new_run / "compression.tusz-report.json").read_text())
            self.assertEqual(len(report["dev"]["points"]), 5)
            lossless = report["dev"]["points"]["zlib"]
            self.assertEqual(lossless["task"], report["dev"]["baseline"])
            self.assertEqual(lossless["float32_reference_bytes"], 3 * 4096)
            self.assertEqual(lossless["streams"], 1)
            self.assertGreater(
                report["dev"]["points"]["ae_task_aware-8"]["decoder_artifact_bytes"], 0
            )
            self.assertTrue(report["train_cv"]["pareto"])
            status, info = invoke(
                [
                    "audit-tusz-compression",
                    "--run",
                    str(new_run),
                    "--data",
                    tmp,
                    "--cnn-run",
                    str(old_run),
                ]
            )
            self.assertEqual(status, 0, info)
            self.assertTrue(info["cohort_verified"])
            image = new_run / "rate-curves.tusz-compression.png"
            image.write_bytes(b"corrupted file")
            self.assertEqual(
                invoke(["audit-tusz-compression", "--run", str(new_run)])[0], 1
            )
