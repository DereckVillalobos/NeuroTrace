"""Contract checks against the authorized synthetic aggregate only."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from studio.api import intelligence
from studio.api.main import app


class IntelligenceTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, base_url="http://localhost")
        self.addCleanup(self.client.close)

    def test_synthetic_model_and_detection_invariants(self):
        response = self.client.get("/api/v1/research/report")
        self.assertEqual(response.status_code, 200)
        report = response.json()["report"]
        groups = report["protocol"]["groups"]
        self.assertEqual(
            {key: row["groups"] for key, row in groups.items()},
            {"fit": 12, "design": 6, "development": 8},
        )
        self.assertEqual(len({row["seed"] for row in groups.values()}), 3)
        self.assertEqual(len(report["models"]), 6)
        for model in report["models"].values():
            confusion = model["confusion"]
            self.assertEqual(
                sum(sum(row) for row in confusion), groups["development"]["windows"]
            )
            self.assertEqual(sum(confusion[1]), groups["development"]["positives"])
            self.assertEqual(len(model["pr"]["x"]), len(model["pr"]["y"]))
        for split in report["compression"].values():
            self.assertEqual(split["points"]["zlib"]["compression"]["rmse_uv"], 0)
            self.assertEqual(split["points"]["zlib"]["detection"], split["baseline"])
            self.assertEqual(len(split["points"]), 12)
        for key, frontier in report["design_pareto"].items():
            points = report["compression"]["design"]["points"]
            for point_id in frontier:
                candidate = points[point_id]["compression"]
                self.assertFalse(
                    any(
                        point["compression"][key] <= candidate[key]
                        and point["compression"]["rmse_uv"] <= candidate["rmse_uv"]
                        and (
                            point["compression"][key] < candidate[key]
                            or point["compression"]["rmse_uv"] < candidate["rmse_uv"]
                        )
                        for point in points.values()
                    )
                )
        audit = report["autoencoder_audit"]
        self.assertTrue(audit["normalization_matches"])
        self.assertTrue(audit["decoder_exact_match"])
        self.assertGreater(
            audit["conditions"]["raw"]["rmse_uv"],
            audit["conditions"]["raw"]["zero_reference_rmse_uv"],
        )

    def test_authorized_export_and_runtime(self):
        response = self.client.get("/api/v1/research/export")
        self.assertEqual(response.status_code, 200)
        self.assertIn("attachment", response.headers["content-disposition"])
        digest = self.client.get("/api/v1/research/report").json()["sha256"]
        self.assertEqual(sha256(response.content).hexdigest(), digest)
        self.assertEqual(response.json()["mode"], "synthetic")
        self.assertEqual(response.headers["cache-control"], "no-store")
        status = self.client.get("/api/v1/research/status").json()
        self.assertTrue(status["verified_report_available"])
        self.assertTrue(status["reserved_evaluation"])
        self.assertFalse(status["private_mode"])
        self.assertFalse(status["telemetry"])
        self.assertIn("torch", status["dependencies"])
        self.assertEqual(status["api_binding"], "loopback")

    def test_fails_closed_on_altered_or_non_authorized_report(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            payload = json.dumps({"mode": "private", "schema": 1}).encode()
            (folder / "research-v08.json").write_bytes(payload)
            (folder / "research-v08.sha256").write_bytes(b"0" * 64)
            with patch.object(intelligence, "FIXTURES", folder):
                self.assertEqual(
                    self.client.get("/api/v1/research/export").status_code, 503
                )
                (folder / "research-v08.sha256").write_text(sha256(payload).hexdigest())
                self.assertEqual(
                    self.client.get("/api/v1/research/report").status_code, 503
                )
                self.assertFalse(
                    self.client.get("/api/v1/research/status").json()[
                        "verified_report_available"
                    ]
                )
