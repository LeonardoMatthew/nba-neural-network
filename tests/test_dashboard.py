"""
Tests for src/phase3_production/dashboard.py — Phase 3.2

Test classes:
  TestDashboardHTML        - GET / returns HTML with expected content
  TestApiPredictions       - GET /api/predictions returns correct structure
  TestApiAccuracy          - GET /api/accuracy returns correct structure
  TestApiStatus            - GET /api/status returns scheduler status
"""

import json
import os

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.phase3_production.dashboard import app

client = TestClient(app)


# ---------------------------------------------------------------------------
# TestDashboardHTML
# ---------------------------------------------------------------------------

class TestDashboardHTML:

    def test_root_returns_200(self):
        response = client.get("/")
        assert response.status_code == 200

    def test_root_is_html(self):
        response = client.get("/")
        assert "text/html" in response.headers["content-type"]

    def test_html_contains_title(self):
        response = client.get("/")
        assert "NBA Prediction Model" in response.text

    def test_html_contains_chart_js(self):
        response = client.get("/")
        assert "chart.js" in response.text.lower()

    def test_html_has_api_calls(self):
        response = client.get("/")
        assert "/api/predictions" in response.text
        assert "/api/accuracy" in response.text
        assert "/api/status" in response.text


# ---------------------------------------------------------------------------
# TestApiPredictions
# ---------------------------------------------------------------------------

class TestApiPredictions:

    def test_returns_list(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        # No file → empty list
        response = client.get("/api/predictions")
        assert response.status_code == 200
        assert response.json() == []

    def test_returns_predictions_when_file_present(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        df = pd.DataFrame([
            {"game_date": "2026-03-16", "home": "NYK", "away": "GSW",
             "P_home_win": 0.73, "predicted_winner": "NYK"},
            {"game_date": "2026-03-16", "home": "LAL", "away": "BOS",
             "P_home_win": 0.45, "predicted_winner": "BOS"},
        ])
        df.to_csv(os.path.join(str(tmp_path), "predictions_latest.csv"), index=False)
        response = client.get("/api/predictions")
        assert response.status_code == 200
        data = response.json()
        assert len(data) == 2
        assert data[0]["home"] == "NYK"
        assert data[0]["predicted_winner"] == "NYK"

    def test_prob_is_rounded(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        df = pd.DataFrame([
            {"game_date": "2026-03-16", "home": "NYK", "away": "GSW",
             "P_home_win": 0.731234567, "predicted_winner": "NYK"},
        ])
        df.to_csv(os.path.join(str(tmp_path), "predictions_latest.csv"), index=False)
        response = client.get("/api/predictions")
        assert response.status_code == 200
        data = response.json()
        # Should be rounded to 4 decimal places
        assert data[0]["P_home_win"] == pytest.approx(0.7312, abs=0.001)


# ---------------------------------------------------------------------------
# TestApiAccuracy
# ---------------------------------------------------------------------------

class TestApiAccuracy:

    def test_returns_dict_with_required_keys(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        # No predictions file — should return neutral defaults
        response = client.get("/api/accuracy")
        assert response.status_code == 200
        data = response.json()
        assert "accuracy" in data
        assert "total" in data
        assert "correct" in data
        assert "rolling_30" in data
        assert "series" in data

    def test_returns_zero_total_when_no_predictions(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        response = client.get("/api/accuracy")
        data = response.json()
        assert data["total"] == 0
        assert data["accuracy"] is None

    def test_series_is_list(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        response = client.get("/api/accuracy")
        data = response.json()
        assert isinstance(data["series"], list)


# ---------------------------------------------------------------------------
# TestApiStatus
# ---------------------------------------------------------------------------

class TestApiStatus:

    def test_returns_dict(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        response = client.get("/api/status")
        assert response.status_code == 200
        assert isinstance(response.json(), dict)

    def test_empty_when_no_status_file(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        response = client.get("/api/status")
        assert response.json() == {}

    def test_returns_status_when_file_exists(self, tmp_path, monkeypatch):
        from src import config
        monkeypatch.setattr(config, "CHECKPOINTS_DIR", str(tmp_path))
        status = {
            "ingest": {"last_run": "2026-03-21 10:00:00", "success": True, "detail": "ok"},
        }
        with open(os.path.join(str(tmp_path), "scheduler_status.json"), "w") as f:
            json.dump(status, f)
        response = client.get("/api/status")
        data = response.json()
        assert "ingest" in data
        assert data["ingest"]["success"] is True
