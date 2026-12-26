"""Exercise Phase B against in-memory artificial EEG only."""

from hashlib import sha256
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np

from studio.api import phase_b
from studio.api.main import app


class PhaseBTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, base_url="http://localhost")
        self.addCleanup(self.client.close)

    def test_filter_is_aligned_and_different(self):
        query = {"start_s": 20}
        original = self.client.get("/api/v1/synthetic/window", params=query).json()
        response = self.client.get("/api/v1/synthetic/preprocessed", params=query)
        self.assertEqual(response.status_code, 200)
        filtered = response.json()
        self.assertEqual(filtered["start_s"], original["start_s"])
        self.assertEqual(filtered["end_s"], original["end_s"])
        samples = np.asarray(filtered["samples_uv"])
        self.assertEqual(samples.shape, (6, 512))
        self.assertTrue(np.isfinite(samples).all())
        self.assertFalse(np.array_equal(samples, original["samples_uv"]))

    def test_compare_reports_actual_lossless_and_lossy_results(self):
        request = {"start_s": 20, "target": 8, "codecs": ["zlib", "haar", "uniform"]}
        response = self.client.post("/api/v1/compression/compare", json=request)
        self.assertEqual(response.status_code, 200, response.text[:500])
        result = response.json()
        self.assertEqual(result["source"], "interface_run")
        self.assertEqual(len(result["frequency_hz"]), 129)
        lossless, haar, uniform = result["trials"]
        self.assertEqual(lossless["restored_uv"], result["original_uv"])
        self.assertEqual(lossless["metrics"]["rmse_uv"], 0)
        self.assertEqual(np.count_nonzero(lossless["residual_uv"]), 0)
        for trial in (haar, uniform):
            metrics = trial["metrics"]
            expected = np.asarray(result["original_uv"]) - np.asarray(
                trial["restored_uv"]
            )
            np.testing.assert_array_equal(expected, trial["residual_uv"])
            self.assertAlmostEqual(metrics["rmse_uv"], np.sqrt(np.mean(expected**2)))
            self.assertAlmostEqual(
                metrics["storage_reduction"], 1 - metrics["encoded_bytes"] / 4096
            )
        self.assertEqual(
            self.client.get("/api/v1/compression/example").json()["source"],
            "precomputed",
        )

    def test_rejects_invalid_geometry_fields_and_requests(self):
        endpoint = "/api/v1/compression/compare"
        for changes in (
            {"start_s": 117},
            {"start_s": True},
            {"target": 3},
            {"codecs": ["zlib", "zlib"]},
            {"path": "/tmp/fixture.edf"},
            {"codecs": ["autoencoder"], "target": 2},
        ):
            with self.subTest(changes=changes):
                request = {"start_s": 0, "target": 8, "codecs": ["zlib"]} | changes
                self.assertEqual(
                    self.client.post(endpoint, json=request).status_code, 422
                )
        self.assertEqual(
            self.client.post(endpoint, content="x" * 1025).status_code, 413
        )

    def test_synthetic_autoencoder_and_integrity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "autoencoder.json").write_bytes(
                (phase_b.FIXTURES / "autoencoder.json").read_bytes()
            )
            (root / "autoencoder.nta").write_bytes(b"invalid weights")
            phase_b.verified_autoencoder.cache_clear()
            with patch.object(phase_b, "FIXTURES", root):
                self.assertFalse(
                    self.client.get("/api/v1/compression/capabilities").json()[
                        "autoencoder_available"
                    ]
                )
            phase_b.verified_autoencoder.cache_clear()
        if not self.client.get("/api/v1/compression/capabilities").json()[
            "autoencoder_available"
        ]:
            self.skipTest("Optional PyTorch runtime is unavailable")
        response = self.client.post(
            "/api/v1/compression/compare",
            json={"start_s": 20, "target": 8, "codecs": ["autoencoder"]},
        )
        self.assertEqual(response.status_code, 200, response.text[:500])
        result = response.json()
        self.assertEqual(
            result["autoencoder_sha256"],
            sha256((phase_b.FIXTURES / "autoencoder.nta").read_bytes()).hexdigest(),
        )
        metrics = result["trials"][0]["metrics"]
        self.assertGreater(metrics["decoder_artifact_bytes"], 0)
        self.assertLess(metrics["ratio_with_decoder"], metrics["effective_ratio"])
