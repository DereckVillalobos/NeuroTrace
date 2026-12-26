"""Readiness contracts exercise only synthetic, local endpoints."""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from studio.api import readiness
from studio.api.main import app


class ReleaseReadinessTest(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app, base_url="http://localhost")
        self.addCleanup(self.client.close)

    def test_release_and_routes_agree(self):
        response = self.client.get("/api/v1/readiness")
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertTrue(result["ready"])
        for key in ("studio_version", "api_schema", "report_schema", "engine_version"):
            self.assertEqual(result[key], readiness.CONTRACT[key])
        self.assertEqual(
            self.client.get("/api/v1/overview").json()["studio_version"],
            result["studio_version"],
        )
        for path, method in readiness.REQUIRED_ROUTES.items():
            with self.subTest(path=path):
                probe = self.client.head(path)
                self.assertEqual(probe.status_code, 204)
                self.assertEqual(probe.headers["X-NeuroTrace-Method"], method)
                self.assertEqual(probe.content, b"")

    def test_missing_routes_and_artifacts_degrade_readiness(self):
        with patch.object(readiness, "has_route", return_value=False):
            self.assertEqual(self.client.get("/api/v1/readiness").status_code, 503)
        with patch.object(readiness, "example", side_effect=FileNotFoundError):
            response = self.client.get("/api/v1/readiness")
            self.assertEqual(response.status_code, 503)
            self.assertFalse(response.json()["ready"])
