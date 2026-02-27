"""
Unit tests for fraud detection model.

Tests cover:
- Model architecture
- Forward pass
- Predictions
- Model saving/loading
- Configuration
"""

import numpy as np
import pytest
import torch
import tempfile
import os

from src.model.fraud_detector import FraudDetectionModel, FraudDetectionModelWithAttention


class TestFraudDetectionModel:
    """Test suite for FraudDetectionModel class."""

    def test_initialization_default(self):
        """Test model initialization with default parameters."""
        model = FraudDetectionModel()

        assert model.input_features == 30
        assert model.hidden_layers == [64, 32, 16]
        assert model.dropout_rate == 0.3

    def test_initialization_custom(self):
        """Test model initialization with custom parameters."""
        model = FraudDetectionModel(
            input_features=29,
            hidden_layers=[128, 64],
            dropout_rate=0.5,
        )

        assert model.input_features == 29
        assert model.hidden_layers == [128, 64]
        assert model.dropout_rate == 0.5

    def test_forward_pass_shape(self, fraud_detection_model):
        """Test forward pass output shape."""
        batch_size = 32
        x = torch.randn(batch_size, 29)

        output = fraud_detection_model(x)

        assert output.shape == (batch_size, 1)

    def test_forward_pass_range(self, fraud_detection_model):
        """Test forward pass output is in valid range [0, 1]."""
        x = torch.randn(100, 29)

        output = fraud_detection_model(x)

        assert (output >= 0).all()
        assert (output <= 1).all()

    def test_predict_binary(self, fraud_detection_model):
        """Test binary prediction method."""
        x = torch.randn(10, 29)

        predictions = fraud_detection_model.predict(x)

        assert predictions.shape == (10, 1)
        assert set(predictions.unique().tolist()).issubset({0.0, 1.0})

    def test_predict_threshold(self, fraud_detection_model):
        """Test prediction with different thresholds."""
        x = torch.randn(100, 29)

        preds_low = fraud_detection_model.predict(x, threshold=0.1)
        preds_high = fraud_detection_model.predict(x, threshold=0.9)

        assert preds_low.sum() >= preds_high.sum()

    def test_predict_proba(self, fraud_detection_model):
        """Test probability prediction method."""
        x = torch.randn(10, 29)

        probabilities = fraud_detection_model.predict_proba(x)

        assert probabilities.shape == (10, 1)
        assert (probabilities >= 0).all()
        assert (probabilities <= 1).all()

    def test_model_config(self, fraud_detection_model):
        """Test model configuration retrieval."""
        config = fraud_detection_model.get_model_config()

        assert "input_features" in config
        assert "hidden_layers" in config
        assert "dropout_rate" in config
        assert "total_parameters" in config
        assert "trainable_parameters" in config
        assert config["total_parameters"] > 0

    def test_save_and_load(self, fraud_detection_model, temp_directory):
        """Test model saving and loading."""
        filepath = os.path.join(temp_directory, "model.pt")

        x = torch.randn(5, 29)
        original_output = fraud_detection_model(x).detach()

        fraud_detection_model.save(filepath)

        loaded_model = FraudDetectionModel.load(filepath)
        loaded_output = loaded_model(x).detach()

        torch.testing.assert_close(original_output, loaded_output)

    def test_load_with_config(self, fraud_detection_model, temp_directory):
        """Test that loaded model has correct configuration."""
        filepath = os.path.join(temp_directory, "model.pt")
        fraud_detection_model.save(filepath, include_config=True)

        loaded_model = FraudDetectionModel.load(filepath)

        assert loaded_model.input_features == fraud_detection_model.input_features
        assert loaded_model.hidden_layers == fraud_detection_model.hidden_layers

    def test_train_mode(self, fraud_detection_model):
        """Test model in training mode."""
        fraud_detection_model.train()

        assert fraud_detection_model.training

    def test_eval_mode(self, fraud_detection_model):
        """Test model in evaluation mode."""
        fraud_detection_model.eval()

        assert not fraud_detection_model.training

    def test_device_placement(self, fraud_detection_model):
        """Test model can be moved to device."""
        fraud_detection_model.to("cpu")

        for param in fraud_detection_model.parameters():
            assert param.device == torch.device("cpu")

    def test_gradient_computation(self, fraud_detection_model):
        """Test gradients are computed correctly."""
        fraud_detection_model.train()
        x = torch.randn(10, 29, requires_grad=False)
        y = torch.randint(0, 2, (10, 1)).float()

        output = fraud_detection_model(x)
        loss = torch.nn.functional.binary_cross_entropy(output, y)
        loss.backward()

        for param in fraud_detection_model.parameters():
            if param.requires_grad:
                assert param.grad is not None

    def test_reproducibility(self):
        """Test model initialization is reproducible."""
        torch.manual_seed(42)
        model1 = FraudDetectionModel(input_features=29, hidden_layers=[32])

        torch.manual_seed(42)
        model2 = FraudDetectionModel(input_features=29, hidden_layers=[32])

        for p1, p2 in zip(model1.parameters(), model2.parameters()):
            torch.testing.assert_close(p1, p2)


class TestFraudDetectionModelWithAttention:
    """Test suite for attention-based model."""

    def test_initialization(self):
        """Test attention model initialization."""
        model = FraudDetectionModelWithAttention(
            input_features=29,
            hidden_layers=[32, 16],
            attention_heads=4,
        )

        assert model.attention_heads == 4
        assert model.attention is not None

    def test_forward_pass(self):
        """Test attention model forward pass."""
        model = FraudDetectionModelWithAttention(input_features=29)
        x = torch.randn(10, 29)

        output = model(x)

        assert output.shape == (10, 1)
        assert (output >= 0).all()
        assert (output <= 1).all()

    def test_attention_different_from_base(self):
        """Test attention model produces different outputs."""
        torch.manual_seed(42)
        base_model = FraudDetectionModel(input_features=29)

        torch.manual_seed(42)
        attn_model = FraudDetectionModelWithAttention(input_features=29)

        x = torch.randn(10, 29)

        base_output = base_model(x)
        attn_output = attn_model(x)

        assert not torch.allclose(base_output, attn_output)
