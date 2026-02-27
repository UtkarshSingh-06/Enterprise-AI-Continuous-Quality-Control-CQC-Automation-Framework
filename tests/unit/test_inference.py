"""
Unit tests for model inference module.

Tests cover:
- Model loading
- Single predictions
- Batch predictions
- Input validation
- Statistics tracking
- Health checks
"""

import numpy as np
import pytest
import tempfile
import os

from src.model.inference import ModelInference


class TestModelInference:
    """Test suite for ModelInference class."""

    def test_initialization(self):
        """Test inference engine initialization."""
        inference = ModelInference()

        assert not inference.is_ready
        assert inference.threshold == 0.5

    def test_initialization_with_threshold(self):
        """Test initialization with custom threshold."""
        inference = ModelInference(threshold=0.7)

        assert inference.threshold == 0.7

    def test_load_model(self, temp_model_path):
        """Test model loading."""
        inference = ModelInference()
        inference.load_model(temp_model_path)

        assert inference.is_ready
        assert inference.model is not None

    def test_load_model_not_found(self):
        """Test loading non-existent model."""
        inference = ModelInference()

        with pytest.raises(FileNotFoundError):
            inference.load_model("nonexistent_model.pt")

    def test_predict_without_model(self):
        """Test prediction fails without loaded model."""
        inference = ModelInference()

        with pytest.raises(RuntimeError, match="not loaded"):
            inference.predict([0.0] * 29)

    def test_predict_array_input(self, temp_model_path):
        """Test prediction with numpy array input."""
        inference = ModelInference(model_path=temp_model_path)

        features = np.random.randn(29)
        result = inference.predict(features)

        assert "prediction" in result
        assert "probability" in result
        assert "is_fraud" in result
        assert "confidence" in result
        assert "inference_time_ms" in result
        assert result["prediction"] in [0, 1]

    def test_predict_list_input(self, temp_model_path):
        """Test prediction with list input."""
        inference = ModelInference(model_path=temp_model_path)

        features = [np.random.randn() for _ in range(29)]
        result = inference.predict(features)

        assert result["prediction"] in [0, 1]

    def test_predict_dict_input(self, temp_model_path):
        """Test prediction with dictionary input."""
        inference = ModelInference(model_path=temp_model_path)

        features = {f"V{i}": np.random.randn() for i in range(1, 30)}
        result = inference.predict(features)

        assert result["prediction"] in [0, 1]

    def test_predict_batch(self, temp_model_path):
        """Test batch prediction."""
        inference = ModelInference(model_path=temp_model_path)

        batch_size = 10
        features_batch = np.random.randn(batch_size, 29)
        result = inference.predict_batch(features_batch)

        assert "predictions" in result
        assert "probabilities" in result
        assert "fraud_count" in result
        assert "batch_size" in result
        assert len(result["predictions"]) == batch_size
        assert result["batch_size"] == batch_size

    def test_predict_batch_list_input(self, temp_model_path):
        """Test batch prediction with list input."""
        inference = ModelInference(model_path=temp_model_path)

        features_batch = [[np.random.randn() for _ in range(29)] for _ in range(5)]
        result = inference.predict_batch(features_batch)

        assert len(result["predictions"]) == 5

    def test_statistics_tracking(self, temp_model_path):
        """Test that statistics are tracked."""
        inference = ModelInference(model_path=temp_model_path)

        stats_before = inference.get_statistics()
        assert stats_before["total_predictions"] == 0

        for _ in range(5):
            inference.predict(np.random.randn(29))

        stats_after = inference.get_statistics()
        assert stats_after["total_predictions"] == 5
        assert "average_inference_time_ms" in stats_after

    def test_confidence_distribution(self, temp_model_path):
        """Test confidence distribution tracking."""
        inference = ModelInference(model_path=temp_model_path)

        for _ in range(50):
            inference.predict(np.random.randn(29))

        dist = inference.get_confidence_distribution(bins=5)

        assert "histogram" in dist
        assert "bin_edges" in dist
        assert "total_samples" in dist
        assert dist["total_samples"] == 50

    def test_update_threshold(self, temp_model_path):
        """Test threshold updating."""
        inference = ModelInference(model_path=temp_model_path)
        inference.update_threshold(0.8)

        assert inference.threshold == 0.8

    def test_update_threshold_invalid(self, temp_model_path):
        """Test invalid threshold raises error."""
        inference = ModelInference(model_path=temp_model_path)

        with pytest.raises(ValueError):
            inference.update_threshold(1.5)

        with pytest.raises(ValueError):
            inference.update_threshold(-0.1)

    def test_health_check_ready(self, temp_model_path):
        """Test health check when model is loaded."""
        inference = ModelInference(model_path=temp_model_path)

        health = inference.health_check()

        assert health["status"] == "healthy"
        assert health["model_loaded"]
        assert health["inference_test"] == "passed"

    def test_health_check_not_ready(self):
        """Test health check when model is not loaded."""
        inference = ModelInference()

        health = inference.health_check()

        assert health["status"] == "unhealthy"
        assert not health["model_loaded"]

    def test_prediction_timestamp(self, temp_model_path):
        """Test prediction includes timestamp."""
        inference = ModelInference(model_path=temp_model_path)

        result = inference.predict(np.random.randn(29))

        assert "timestamp" in result
        assert "T" in result["timestamp"]

    def test_confidence_calculation(self, temp_model_path):
        """Test confidence is calculated correctly."""
        inference = ModelInference(model_path=temp_model_path)

        result = inference.predict(np.random.randn(29))

        prob = result["probability"]
        conf = result["confidence"]

        if result["prediction"] == 1:
            assert conf == prob
        else:
            assert abs(conf - (1 - prob)) < 0.0001

    def test_inference_time_positive(self, temp_model_path):
        """Test inference time is positive."""
        inference = ModelInference(model_path=temp_model_path)

        result = inference.predict(np.random.randn(29))

        assert result["inference_time_ms"] > 0

    def test_batch_average_time(self, temp_model_path):
        """Test batch prediction includes average time."""
        inference = ModelInference(model_path=temp_model_path)

        result = inference.predict_batch(np.random.randn(20, 29))

        assert "average_time_per_sample_ms" in result
        assert result["average_time_per_sample_ms"] > 0
        assert result["average_time_per_sample_ms"] < result["inference_time_ms"]

    def test_confidence_history_limit(self, temp_model_path):
        """Test confidence history is limited to prevent memory issues."""
        inference = ModelInference(model_path=temp_model_path)

        for _ in range(100):
            inference.predict(np.random.randn(29))

        assert len(inference._confidence_history) <= 10000
