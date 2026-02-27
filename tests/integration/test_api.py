"""
Integration tests for FastAPI endpoints.

Tests API endpoints using FastAPI TestClient.
"""

import numpy as np
import pytest
import tempfile
import os
import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent.parent))


@pytest.fixture
def test_model_path(trained_model, temp_directory):
    """Create a test model file."""
    model_path = os.path.join(temp_directory, "test_model.pt")
    trained_model.save(model_path)
    return model_path


@pytest.fixture
def api_client(test_model_path, monkeypatch):
    """Create test client with model loaded."""
    monkeypatch.setenv("MODEL_PATH", test_model_path)

    from src.api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture
def api_client_no_model(monkeypatch):
    """Create test client without model."""
    monkeypatch.setenv("MODEL_PATH", "nonexistent_model.pt")

    from src.api.main import app

    with TestClient(app) as client:
        yield client


class TestRootEndpoint:
    """Tests for root endpoint."""

    def test_root_returns_info(self, api_client):
        """Test root endpoint returns API info."""
        response = api_client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "name" in data
        assert "version" in data
        assert "status" in data


class TestHealthEndpoint:
    """Tests for health endpoint."""

    def test_health_check_with_model(self, api_client):
        """Test health check when model is loaded."""
        response = api_client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "version" in data
        assert "uptime_seconds" in data

    def test_health_check_without_model(self, api_client_no_model):
        """Test health check when model is not loaded."""
        response = api_client_no_model.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["degraded", "unhealthy"]

    def test_readiness_probe_ready(self, api_client):
        """Test readiness probe when service is ready."""
        response = api_client.get("/ready")

        assert response.status_code == 200
        assert response.json()["status"] == "ready"

    def test_liveness_probe(self, api_client):
        """Test liveness probe always returns alive."""
        response = api_client.get("/live")

        assert response.status_code == 200
        assert response.json()["status"] == "alive"


class TestPredictEndpoint:
    """Tests for prediction endpoint."""

    def test_predict_valid_input(self, api_client):
        """Test prediction with valid input."""
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = 150.0

        response = api_client.post("/predict", json=features)

        assert response.status_code == 200
        data = response.json()
        assert "prediction" in data
        assert "probability" in data
        assert "is_fraud" in data
        assert "confidence" in data
        assert "inference_time_ms" in data
        assert data["prediction"] in [0, 1]

    def test_predict_missing_feature(self, api_client):
        """Test prediction with missing feature."""
        features = {"V1": 0.5, "Amount": 100.0}

        response = api_client.post("/predict", json=features)

        assert response.status_code == 422

    def test_predict_invalid_amount(self, api_client):
        """Test prediction with negative amount."""
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = -100.0

        response = api_client.post("/predict", json=features)

        assert response.status_code == 422

    def test_predict_without_model(self, api_client_no_model):
        """Test prediction when model is not loaded."""
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = 150.0

        response = api_client_no_model.post("/predict", json=features)

        assert response.status_code == 503


class TestSimplePredictEndpoint:
    """Tests for simple prediction endpoint."""

    def test_predict_simple_valid(self, api_client):
        """Test simple prediction with valid input."""
        data = {"features": [np.random.randn() for _ in range(29)]}

        response = api_client.post("/predict/simple", json=data)

        assert response.status_code == 200
        result = response.json()
        assert "prediction" in result

    def test_predict_simple_wrong_length(self, api_client):
        """Test simple prediction with wrong feature count."""
        data = {"features": [1.0, 2.0, 3.0]}

        response = api_client.post("/predict/simple", json=data)

        assert response.status_code == 422


class TestBatchPredictEndpoint:
    """Tests for batch prediction endpoint."""

    def test_predict_batch_valid(self, api_client):
        """Test batch prediction with valid input."""
        samples = [
            {"features": [np.random.randn() for _ in range(29)]}
            for _ in range(5)
        ]
        data = {"samples": samples}

        response = api_client.post("/predict/batch", json=data)

        assert response.status_code == 200
        result = response.json()
        assert "predictions" in result
        assert "probabilities" in result
        assert "batch_size" in result
        assert result["batch_size"] == 5

    def test_predict_batch_empty(self, api_client):
        """Test batch prediction with empty list."""
        data = {"samples": []}

        response = api_client.post("/predict/batch", json=data)

        assert response.status_code == 422

    def test_predict_batch_too_large(self, api_client):
        """Test batch prediction with too many samples."""
        samples = [
            {"features": [np.random.randn() for _ in range(29)]}
            for _ in range(150)
        ]
        data = {"samples": samples}

        response = api_client.post("/predict/batch", json=data)

        assert response.status_code == 422


class TestStatisticsEndpoint:
    """Tests for statistics endpoint."""

    def test_statistics_empty(self, api_client):
        """Test statistics with no predictions made."""
        response = api_client.get("/statistics")

        assert response.status_code == 200
        data = response.json()
        assert "total_predictions" in data

    def test_statistics_after_predictions(self, api_client):
        """Test statistics after making predictions."""
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = 150.0

        for _ in range(3):
            api_client.post("/predict", json=features)

        response = api_client.get("/statistics")

        assert response.status_code == 200
        data = response.json()
        assert data["total_predictions"] >= 3


class TestConfidenceDistributionEndpoint:
    """Tests for confidence distribution endpoint."""

    def test_confidence_distribution(self, api_client):
        """Test confidence distribution endpoint."""
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = 150.0

        for _ in range(10):
            api_client.post("/predict", json=features)

        response = api_client.get("/confidence-distribution?bins=5")

        assert response.status_code == 200
        data = response.json()
        assert "histogram" in data or "status" in data


class TestThresholdEndpoint:
    """Tests for threshold update endpoint."""

    def test_update_threshold_valid(self, api_client):
        """Test updating threshold with valid value."""
        response = api_client.post("/threshold?threshold=0.7")

        assert response.status_code == 200
        assert response.json()["new_threshold"] == 0.7

    def test_update_threshold_invalid(self, api_client):
        """Test updating threshold with invalid value."""
        response = api_client.post("/threshold?threshold=1.5")

        assert response.status_code == 400


class TestAPIIntegration:
    """Integration tests for API workflow."""

    def test_full_prediction_workflow(self, api_client):
        """Test complete prediction workflow."""
        health = api_client.get("/health")
        assert health.status_code == 200

        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = 150.0

        prediction = api_client.post("/predict", json=features)
        assert prediction.status_code == 200

        stats = api_client.get("/statistics")
        assert stats.status_code == 200
        assert stats.json()["total_predictions"] >= 1

    def test_threshold_affects_predictions(self, api_client):
        """Test that threshold changes affect predictions."""
        features = {f"V{i}": 0.0 for i in range(1, 29)}
        features["Amount"] = 100.0

        api_client.post("/threshold?threshold=0.1")
        pred_low = api_client.post("/predict", json=features).json()

        api_client.post("/threshold?threshold=0.9")
        pred_high = api_client.post("/predict", json=features).json()

        assert pred_low["threshold"] == 0.1
        assert pred_high["threshold"] == 0.9

    def test_batch_and_single_predictions_match(self, api_client):
        """Test batch and single predictions are consistent."""
        features_list = [
            [np.random.randn() for _ in range(29)]
            for _ in range(3)
        ]

        batch_result = api_client.post(
            "/predict/batch",
            json={"samples": [{"features": f} for f in features_list]}
        ).json()

        single_results = []
        for features in features_list:
            result = api_client.post(
                "/predict/simple",
                json={"features": features}
            ).json()
            single_results.append(result["probability"])

        for batch_prob, single_prob in zip(batch_result["probabilities"], single_results):
            assert abs(batch_prob - single_prob) < 0.0001
