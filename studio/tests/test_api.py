"""HTTP contracts exercised exclusively against the deterministic fixture."""

import unittest

from fastapi.testclient import TestClient

from neurotrace.data import synthetic_recordings
from studio.api.main import app


class ResearchStudioApiTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, base_url="http://localhost")
        self.addCleanup(self.client.close)

    def test_overview_inventory_and_privacy_headers(self):
        response = self.client.get("/api/v1/overview")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertNotIn("access-control-allow-origin", response.headers)
        data = response.json()
        self.assertEqual(data["mode"], "synthetic")
        self.assertEqual(data["engine_version"], "0.6.0")
        self.assertEqual(data["active_runs"], 0)
        self.assertEqual(sum(item["kind"] == "Model" for item in data["inventory"]), 6)
        self.assertEqual(sum(item["kind"] == "Codec" for item in data["inventory"]), 4)

    def test_window_preserves_samples_units_order_and_annotations(self):
        fixture = next(synthetic_recordings(seed=42, subjects=1))
        for start in (0, 20, 32, 116):
            with self.subTest(start=start):
                response = self.client.get(
                    "/api/v1/synthetic/window", params={"start_s": start}
                )
                self.assertEqual(response.status_code, 200)
                data = response.json()
                self.assertEqual(data["recording_id"], fixture.record_id)
                self.assertEqual(data["channel_names"], list(fixture.channel_names))
                self.assertEqual(data["sample_rate_hz"], fixture.sfreq)
                self.assertEqual(data["end_s"], start + 4)
                self.assertEqual(
                    data["samples_uv"],
                    fixture.eeg_uv[:, start * 128 : (start + 4) * 128].tolist(),
                )
                expected = (
                    [{"start_s": 22.0, "end_s": 32.0, "kind": "synthetic_annotation"}]
                    if start == 20
                    else []
                )
                self.assertEqual(data["markers"], expected)

    def test_boundaries_no_paths_or_mutations(self):
        endpoint = "/api/v1/synthetic/window"
        for params in (
            {"start_s": -1},
            {"start_s": 117},
            {"start_s": "1.5"},
            {"path": "record.edf"},
        ):
            with self.subTest(params=params):
                self.assertEqual(
                    self.client.get(endpoint, params=params).status_code, 422
                )
        self.assertEqual(self.client.get(endpoint).json()["start_s"], 0)
        self.assertEqual(self.client.post(endpoint, json={}).status_code, 405)
        self.assertEqual(self.client.get("/api/v1/artifacts").status_code, 404)
        self.assertEqual(
            self.client.get(endpoint, headers={"Host": "other.invalid"}).status_code,
            400,
        )
