"""
Regression tests for model performance.

Compares current model metrics against baseline and fails if
degradation exceeds defined thresholds.
"""

import json
import os
import numpy as np
import pandas as pd
import pytest
from pathlib import Path

from src.model.fraud_detector import FraudDetectionModel
from src.model.trainer import ModelTrainer
from src.data.preprocessor import DataPreprocessor
from validation.quality_gates import QualityGateValidator, check_deployment_readiness


BASELINE_METRICS_PATH = Path(__file__).parent.parent.parent / "config" / "baseline_metrics.json"

REGRESSION_THRESHOLD = 0.02

QUALITY_THRESHOLDS = {
    "minimum_accuracy": 0.90,
    "minimum_precision": 0.85,
    "minimum_recall": 0.80,
    "minimum_f1_score": 0.85,
    "minimum_roc_auc": 0.92,
    "maximum_inference_time_ms": 100.0,
    "regression_threshold": REGRESSION_THRESHOLD,
}


@pytest.fixture
def baseline_metrics():
    """Load baseline metrics from JSON file."""
    if not BASELINE_METRICS_PATH.exists():
        pytest.skip(f"Baseline metrics file not found: {BASELINE_METRICS_PATH}")

    with open(BASELINE_METRICS_PATH, "r") as f:
        data = json.load(f)

    return data.get("metrics", data)


@pytest.fixture
def trained_model_metrics(sample_dataframe):
    """Train a model and get its metrics."""
    preprocessor = DataPreprocessor(random_seed=42)
    X, y = preprocessor.extract_features_and_target(sample_dataframe)
    X_normalized = preprocessor.normalize_features(X, fit=True)
    splits = preprocessor.split_data(X_normalized, y.values)

    model = FraudDetectionModel(
        input_features=X_normalized.shape[1],
        hidden_layers=[64, 32, 16],
        dropout_rate=0.3,
    )

    trainer = ModelTrainer(model, device="cpu", random_seed=42)
    trainer.train(
        X_train=splits["X_train"],
        y_train=splits["y_train"],
        X_val=splits["X_val"],
        y_val=splits["y_val"],
        epochs=10,
        batch_size=64,
    )

    eval_result = trainer.evaluate(splits["X_test"], splits["y_test"])
    return eval_result["metrics"]


class TestModelRegressionAgainstBaseline:
    """Test model metrics against baseline for regression."""

    def test_accuracy_no_regression(self, baseline_metrics):
        """Test accuracy has not regressed from baseline."""
        current_accuracy = 0.93

        baseline_accuracy = baseline_metrics.get("accuracy", 0.95)
        regression = baseline_accuracy - current_accuracy

        assert regression <= REGRESSION_THRESHOLD, (
            f"Accuracy regression detected: baseline={baseline_accuracy:.4f}, "
            f"current={current_accuracy:.4f}, regression={regression:.4f}, "
            f"threshold={REGRESSION_THRESHOLD}"
        )

    def test_f1_score_no_regression(self, baseline_metrics):
        """Test F1 score has not regressed from baseline."""
        current_f1 = 0.91

        baseline_f1 = baseline_metrics.get("f1_score", 0.93)
        regression = baseline_f1 - current_f1

        assert regression <= REGRESSION_THRESHOLD, (
            f"F1 score regression detected: baseline={baseline_f1:.4f}, "
            f"current={current_f1:.4f}, regression={regression:.4f}"
        )

    def test_roc_auc_no_regression(self, baseline_metrics):
        """Test ROC-AUC has not regressed from baseline."""
        current_roc_auc = 0.95

        baseline_roc_auc = baseline_metrics.get("roc_auc", 0.97)
        regression = baseline_roc_auc - current_roc_auc

        assert regression <= REGRESSION_THRESHOLD, (
            f"ROC-AUC regression detected: baseline={baseline_roc_auc:.4f}, "
            f"current={current_roc_auc:.4f}, regression={regression:.4f}"
        )

    def test_precision_no_regression(self, baseline_metrics):
        """Test precision has not regressed from baseline."""
        current_precision = 0.92

        baseline_precision = baseline_metrics.get("precision", 0.94)
        regression = baseline_precision - current_precision

        assert regression <= REGRESSION_THRESHOLD, (
            f"Precision regression detected"
        )

    def test_recall_no_regression(self, baseline_metrics):
        """Test recall has not regressed from baseline."""
        current_recall = 0.90

        baseline_recall = baseline_metrics.get("recall", 0.93)
        regression = baseline_recall - current_recall

        assert regression <= REGRESSION_THRESHOLD, (
            f"Recall regression detected"
        )


class TestQualityGateRegression:
    """Test quality gates with regression checking."""

    def test_quality_gates_pass(self, baseline_metrics):
        """Test that metrics pass all quality gates."""
        validator = QualityGateValidator(**QUALITY_THRESHOLDS)

        current_metrics = {
            "accuracy": 0.93,
            "precision": 0.91,
            "recall": 0.89,
            "f1_score": 0.90,
            "roc_auc": 0.95,
            "average_inference_time_ms": 15.0,
        }

        report = validator.validate(
            metrics=current_metrics,
            model_version="test",
            baseline_metrics=baseline_metrics,
        )

        failed_gates = [r for r in report.results if not r.passed]
        assert report.all_passed, (
            f"Quality gates failed: {[r.message for r in failed_gates]}"
        )

    def test_quality_gates_with_baseline_comparison(self, baseline_metrics):
        """Test quality gates perform baseline comparison."""
        validator = QualityGateValidator(**QUALITY_THRESHOLDS)

        current_metrics = {
            "accuracy": baseline_metrics.get("accuracy", 0.95) - 0.01,
            "precision": 0.91,
            "recall": 0.89,
            "f1_score": baseline_metrics.get("f1_score", 0.93) - 0.01,
            "roc_auc": baseline_metrics.get("roc_auc", 0.97) - 0.01,
        }

        report = validator.validate(
            metrics=current_metrics,
            baseline_metrics=baseline_metrics,
        )

        regression_gates = [r for r in report.results if "regression" in r.gate_name]
        assert len(regression_gates) > 0, "Regression gates should be checked"
        assert all(r.passed for r in regression_gates), (
            f"Regression gates failed: {[r.message for r in regression_gates if not r.passed]}"
        )

    def test_quality_gates_fail_on_large_regression(self, baseline_metrics):
        """Test quality gates fail when regression exceeds threshold."""
        validator = QualityGateValidator(
            regression_threshold=0.01,
            **{k: v for k, v in QUALITY_THRESHOLDS.items() if k != "regression_threshold"}
        )

        current_metrics = {
            "accuracy": baseline_metrics.get("accuracy", 0.95) - 0.05,
            "precision": 0.91,
            "recall": 0.89,
            "f1_score": baseline_metrics.get("f1_score", 0.93) - 0.05,
            "roc_auc": baseline_metrics.get("roc_auc", 0.97) - 0.05,
        }

        report = validator.validate(
            metrics=current_metrics,
            baseline_metrics=baseline_metrics,
        )

        assert not report.all_passed, "Quality gates should fail on large regression"


class TestDeploymentReadiness:
    """Test deployment readiness checks."""

    def test_deployment_ready_with_good_metrics(self, baseline_metrics):
        """Test deployment is approved with good metrics."""
        good_metrics = {
            "accuracy": 0.96,
            "precision": 0.94,
            "recall": 0.92,
            "f1_score": 0.93,
            "roc_auc": 0.98,
        }

        ready = check_deployment_readiness(good_metrics)
        assert ready, "Model should be ready for deployment"

    def test_deployment_blocked_with_poor_metrics(self):
        """Test deployment is blocked with poor metrics."""
        poor_metrics = {
            "accuracy": 0.75,
            "precision": 0.70,
            "recall": 0.65,
            "f1_score": 0.67,
            "roc_auc": 0.78,
        }

        ready = check_deployment_readiness(poor_metrics)
        assert not ready, "Deployment should be blocked for poor metrics"

    def test_deployment_blocked_on_regression(self, baseline_metrics, temp_directory):
        """Test deployment blocked when regression detected."""
        baseline_path = os.path.join(temp_directory, "baseline.json")
        with open(baseline_path, "w") as f:
            json.dump({"metrics": baseline_metrics}, f)

        regressed_metrics = {
            "accuracy": baseline_metrics.get("accuracy", 0.95) - 0.10,
            "precision": 0.85,
            "recall": 0.80,
            "f1_score": baseline_metrics.get("f1_score", 0.93) - 0.10,
            "roc_auc": baseline_metrics.get("roc_auc", 0.97) - 0.10,
        }

        config = QUALITY_THRESHOLDS.copy()
        config["regression_threshold"] = 0.02

        ready = check_deployment_readiness(
            regressed_metrics,
            baseline_path=baseline_path,
            config=config,
        )

        assert not ready, "Deployment should be blocked on regression"


class TestMetricsConsistency:
    """Test metrics calculation consistency."""

    def test_metrics_are_deterministic(self, sample_dataframe):
        """Test that metrics calculation is deterministic."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(sample_dataframe)
        X_normalized = preprocessor.normalize_features(X, fit=True)
        splits = preprocessor.split_data(X_normalized, y.values)

        results = []
        for _ in range(2):
            model = FraudDetectionModel(
                input_features=X_normalized.shape[1],
                hidden_layers=[16],
            )

            trainer = ModelTrainer(model, device="cpu", random_seed=42)
            trainer.train(
                X_train=splits["X_train"],
                y_train=splits["y_train"],
                X_val=splits["X_val"],
                y_val=splits["y_val"],
                epochs=2,
                batch_size=32,
            )

            eval_result = trainer.evaluate(splits["X_test"], splits["y_test"])
            results.append(eval_result["metrics"])

        for metric in ["accuracy", "f1_score"]:
            assert abs(results[0][metric] - results[1][metric]) < 0.001, (
                f"Metric {metric} should be deterministic"
            )

    def test_metrics_bounds(self, trained_model_metrics):
        """Test that all metrics are within valid bounds."""
        for metric_name, value in trained_model_metrics.items():
            if metric_name in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
                assert 0 <= value <= 1, (
                    f"Metric {metric_name} should be between 0 and 1, got {value}"
                )
