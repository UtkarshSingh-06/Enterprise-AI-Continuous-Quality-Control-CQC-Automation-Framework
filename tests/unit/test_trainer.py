"""
Unit tests for model training module.

Tests cover:
- Training loop
- Early stopping
- Metrics calculation
- Model evaluation
- Training results saving
"""

import numpy as np
import pytest
import torch
import tempfile
import os

from src.model.fraud_detector import FraudDetectionModel
from src.model.trainer import ModelTrainer, EarlyStopping


class TestEarlyStopping:
    """Test suite for EarlyStopping class."""

    def test_initialization(self):
        """Test early stopping initialization."""
        es = EarlyStopping(patience=5, min_delta=0.001)

        assert es.patience == 5
        assert es.min_delta == 0.001
        assert es.counter == 0
        assert not es.early_stop

    def test_improving_loss(self):
        """Test early stopping with improving loss."""
        es = EarlyStopping(patience=3)

        for loss in [1.0, 0.9, 0.8, 0.7]:
            should_stop = es(loss)
            assert not should_stop

        assert es.counter == 0

    def test_stagnant_loss_triggers_stop(self):
        """Test early stopping triggers after patience exceeded."""
        es = EarlyStopping(patience=3)

        es(1.0)
        es(1.0)
        es(1.0)
        should_stop = es(1.0)

        assert should_stop
        assert es.early_stop

    def test_min_delta_threshold(self):
        """Test minimum delta is respected."""
        es = EarlyStopping(patience=2, min_delta=0.1)

        es(1.0)
        es(0.95)

        assert es.counter == 1

    def test_reset_after_improvement(self):
        """Test counter resets after improvement."""
        es = EarlyStopping(patience=3)

        es(1.0)
        es(1.0)
        assert es.counter == 1

        es(0.8)
        assert es.counter == 0


class TestModelTrainer:
    """Test suite for ModelTrainer class."""

    def test_initialization(self, fraud_detection_model):
        """Test trainer initialization."""
        trainer = ModelTrainer(fraud_detection_model, device="cpu")

        assert trainer.device == torch.device("cpu")
        assert trainer.model is fraud_detection_model
        assert trainer.training_history == []

    def test_train_basic(self, fraud_detection_model, sample_features, sample_targets):
        """Test basic training loop."""
        trainer = ModelTrainer(fraud_detection_model, device="cpu")

        split_idx = int(len(sample_features) * 0.8)
        X_train, X_val = sample_features[:split_idx], sample_features[split_idx:]
        y_train, y_val = sample_targets[:split_idx], sample_targets[split_idx:]

        result = trainer.train(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=3,
            batch_size=32,
        )

        assert "epochs_trained" in result
        assert "training_time_seconds" in result
        assert "best_metrics" in result
        assert result["epochs_trained"] <= 3

    def test_training_history_populated(
        self, fraud_detection_model, sample_features, sample_targets
    ):
        """Test training history is populated."""
        trainer = ModelTrainer(fraud_detection_model, device="cpu")

        split_idx = int(len(sample_features) * 0.8)
        trainer.train(
            X_train=sample_features[:split_idx],
            y_train=sample_targets[:split_idx],
            X_val=sample_features[split_idx:],
            y_val=sample_targets[split_idx:],
            epochs=2,
            batch_size=32,
        )

        assert len(trainer.training_history) > 0
        assert "train_loss" in trainer.training_history[0]
        assert "val_loss" in trainer.training_history[0]

    def test_early_stopping_works(
        self, fraud_detection_model, sample_features, sample_targets
    ):
        """Test early stopping stops training."""
        trainer = ModelTrainer(fraud_detection_model, device="cpu")

        split_idx = int(len(sample_features) * 0.8)
        result = trainer.train(
            X_train=sample_features[:split_idx],
            y_train=sample_targets[:split_idx],
            X_val=sample_features[split_idx:],
            y_val=sample_targets[split_idx:],
            epochs=100,
            batch_size=32,
            early_stopping_patience=2,
        )

        assert result["epochs_trained"] < 100

    def test_evaluate(self, trained_model, sample_features, sample_targets):
        """Test model evaluation."""
        trainer = ModelTrainer(trained_model, device="cpu")

        result = trainer.evaluate(sample_features, sample_targets)

        assert "test_loss" in result
        assert "metrics" in result
        assert "average_inference_time_ms" in result
        assert "samples_evaluated" in result
        assert result["samples_evaluated"] == len(sample_targets)

    def test_metrics_calculation(self, trained_model, sample_features, sample_targets):
        """Test metrics are calculated correctly."""
        trainer = ModelTrainer(trained_model, device="cpu")

        result = trainer.evaluate(sample_features, sample_targets)
        metrics = result["metrics"]

        assert "accuracy" in metrics
        assert "precision" in metrics
        assert "recall" in metrics
        assert "f1_score" in metrics
        assert "roc_auc" in metrics

        assert 0 <= metrics["accuracy"] <= 1
        assert 0 <= metrics["f1_score"] <= 1

    def test_confusion_matrix_in_metrics(
        self, trained_model, sample_features, sample_targets
    ):
        """Test confusion matrix components in metrics."""
        trainer = ModelTrainer(trained_model, device="cpu")

        result = trainer.evaluate(sample_features, sample_targets)
        metrics = result["metrics"]

        assert "true_negatives" in metrics
        assert "false_positives" in metrics
        assert "false_negatives" in metrics
        assert "true_positives" in metrics

        total = (
            metrics["true_negatives"]
            + metrics["false_positives"]
            + metrics["false_negatives"]
            + metrics["true_positives"]
        )
        assert total == len(sample_targets)

    def test_save_training_results(
        self, trained_model, sample_features, sample_targets, temp_directory
    ):
        """Test saving training results."""
        trainer = ModelTrainer(trained_model, device="cpu")

        split_idx = int(len(sample_features) * 0.8)
        trainer.train(
            X_train=sample_features[:split_idx],
            y_train=sample_targets[:split_idx],
            X_val=sample_features[split_idx:],
            y_val=sample_targets[split_idx:],
            epochs=2,
            batch_size=32,
        )

        filepath = os.path.join(temp_directory, "results.json")
        trainer.save_training_results(filepath)

        assert os.path.exists(filepath)

    def test_training_summary(self, trained_model, sample_features, sample_targets):
        """Test training summary generation."""
        trainer = ModelTrainer(trained_model, device="cpu")

        summary_before = trainer.get_training_summary()
        assert summary_before["status"] == "not_trained"

        split_idx = int(len(sample_features) * 0.8)
        trainer.train(
            X_train=sample_features[:split_idx],
            y_train=sample_targets[:split_idx],
            X_val=sample_features[split_idx:],
            y_val=sample_targets[split_idx:],
            epochs=2,
            batch_size=32,
        )

        summary_after = trainer.get_training_summary()
        assert "total_epochs" in summary_after
        assert "best_val_f1" in summary_after

    def test_class_weights(self, fraud_detection_model, sample_features, sample_targets):
        """Test training with class weights."""
        trainer = ModelTrainer(fraud_detection_model, device="cpu")

        split_idx = int(len(sample_features) * 0.8)
        result = trainer.train(
            X_train=sample_features[:split_idx],
            y_train=sample_targets[:split_idx],
            X_val=sample_features[split_idx:],
            y_val=sample_targets[split_idx:],
            epochs=2,
            batch_size=32,
            class_weights=(0.1, 0.9),
        )

        assert result["epochs_trained"] > 0

    def test_reproducibility(self, sample_features, sample_targets):
        """Test training reproducibility with same seed."""
        model1 = FraudDetectionModel(input_features=29, hidden_layers=[16])
        model2 = FraudDetectionModel(input_features=29, hidden_layers=[16])

        trainer1 = ModelTrainer(model1, device="cpu", random_seed=42)
        trainer2 = ModelTrainer(model2, device="cpu", random_seed=42)

        split_idx = int(len(sample_features) * 0.8)
        train_args = {
            "X_train": sample_features[:split_idx],
            "y_train": sample_targets[:split_idx],
            "X_val": sample_features[split_idx:],
            "y_val": sample_targets[split_idx:],
            "epochs": 2,
            "batch_size": 32,
        }

        result1 = trainer1.train(**train_args)
        result2 = trainer2.train(**train_args)

        assert abs(result1["final_train_loss"] - result2["final_train_loss"]) < 0.01
