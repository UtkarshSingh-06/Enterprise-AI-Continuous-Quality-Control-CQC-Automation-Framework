"""
Unit tests for quality gates module.

Tests cover:
- Minimum threshold checks
- Regression detection
- Baseline comparison
- Quality gate reporting
"""

import json
import os
import pytest
import tempfile

from validation.quality_gates import (
    QualityGateValidator,
    QualityGateResult,
    QualityGateReport,
    check_deployment_readiness,
)


class TestQualityGateResult:
    """Test suite for QualityGateResult class."""

    def test_passed_result(self):
        """Test passed quality gate result."""
        result = QualityGateResult(
            passed=True,
            gate_name="test_gate",
            actual_value=0.95,
            threshold=0.90,
            message="Test passed",
        )

        assert result.passed
        assert result.gate_name == "test_gate"

    def test_to_dict(self):
        """Test conversion to dictionary."""
        result = QualityGateResult(
            passed=False,
            gate_name="test_gate",
            actual_value=0.85,
            threshold=0.90,
            message="Below threshold",
        )

        d = result.to_dict()

        assert d["passed"] is False
        assert d["gate_name"] == "test_gate"
        assert d["actual_value"] == 0.85
        assert d["threshold"] == 0.90


class TestQualityGateReport:
    """Test suite for QualityGateReport class."""

    def test_initialization(self):
        """Test report initialization."""
        report = QualityGateReport(
            all_passed=True,
            timestamp="2024-01-01T00:00:00",
            model_version="1.0.0",
        )

        assert report.all_passed
        assert report.results == []

    def test_add_result_updates_status(self):
        """Test adding failed result updates all_passed."""
        report = QualityGateReport(
            all_passed=True,
            timestamp="2024-01-01T00:00:00",
            model_version="1.0.0",
        )

        failed_result = QualityGateResult(
            passed=False,
            gate_name="test",
            actual_value=0.8,
            threshold=0.9,
            message="Failed",
        )

        report.add_result(failed_result)

        assert not report.all_passed

    def test_to_dict(self):
        """Test conversion to dictionary."""
        report = QualityGateReport(
            all_passed=True,
            timestamp="2024-01-01T00:00:00",
            model_version="1.0.0",
        )

        d = report.to_dict()

        assert "all_passed" in d
        assert "total_gates" in d
        assert "passed_gates" in d
        assert "failed_gates" in d


class TestQualityGateValidator:
    """Test suite for QualityGateValidator class."""

    def test_initialization_default(self):
        """Test validator initialization with defaults."""
        validator = QualityGateValidator()

        assert validator.thresholds["accuracy"] == 0.90
        assert validator.thresholds["f1_score"] == 0.85

    def test_initialization_custom(self):
        """Test validator initialization with custom thresholds."""
        validator = QualityGateValidator(
            minimum_accuracy=0.95,
            minimum_f1_score=0.90,
        )

        assert validator.thresholds["accuracy"] == 0.95
        assert validator.thresholds["f1_score"] == 0.90

    def test_validate_all_pass(self, baseline_metrics):
        """Test validation when all metrics pass."""
        validator = QualityGateValidator(
            minimum_accuracy=0.90,
            minimum_f1_score=0.85,
            minimum_roc_auc=0.90,
        )

        report = validator.validate(baseline_metrics)

        assert report.all_passed

    def test_validate_accuracy_fail(self):
        """Test validation when accuracy fails."""
        metrics = {
            "accuracy": 0.85,
            "f1_score": 0.90,
            "roc_auc": 0.95,
        }

        validator = QualityGateValidator(minimum_accuracy=0.90)
        report = validator.validate(metrics)

        assert not report.all_passed
        assert any(not r.passed for r in report.results if "accuracy" in r.gate_name)

    def test_validate_missing_metric(self):
        """Test validation with missing metric."""
        metrics = {"accuracy": 0.95}

        validator = QualityGateValidator()
        report = validator.validate(metrics)

        assert not report.all_passed
        assert any("not found" in r.message for r in report.results)

    def test_validate_inference_time_pass(self):
        """Test inference time validation - pass."""
        metrics = {
            "accuracy": 0.95,
            "precision": 0.90,
            "recall": 0.85,
            "f1_score": 0.90,
            "roc_auc": 0.95,
            "average_inference_time_ms": 50.0,
        }

        validator = QualityGateValidator(maximum_inference_time_ms=100.0)
        report = validator.validate(metrics)

        time_gate = [r for r in report.results if "inference_time" in r.gate_name]
        assert len(time_gate) == 1
        assert time_gate[0].passed

    def test_validate_inference_time_fail(self):
        """Test inference time validation - fail."""
        metrics = {
            "accuracy": 0.95,
            "precision": 0.90,
            "recall": 0.85,
            "f1_score": 0.90,
            "roc_auc": 0.95,
            "average_inference_time_ms": 150.0,
        }

        validator = QualityGateValidator(maximum_inference_time_ms=100.0)
        report = validator.validate(metrics)

        assert not report.all_passed

    def test_regression_check_pass(self, baseline_metrics):
        """Test regression check passes within threshold."""
        current_metrics = {
            "accuracy": baseline_metrics["accuracy"] - 0.01,
            "f1_score": baseline_metrics["f1_score"] - 0.01,
            "roc_auc": baseline_metrics["roc_auc"] - 0.01,
            "precision": 0.90,
            "recall": 0.85,
        }

        validator = QualityGateValidator(regression_threshold=0.02)
        report = validator.validate(current_metrics, baseline_metrics=baseline_metrics)

        regression_gates = [r for r in report.results if "regression" in r.gate_name]
        assert all(r.passed for r in regression_gates)

    def test_regression_check_fail(self, baseline_metrics):
        """Test regression check fails when exceeding threshold."""
        current_metrics = {
            "accuracy": baseline_metrics["accuracy"] - 0.05,
            "f1_score": baseline_metrics["f1_score"],
            "roc_auc": baseline_metrics["roc_auc"],
            "precision": 0.90,
            "recall": 0.85,
        }

        validator = QualityGateValidator(regression_threshold=0.02)
        report = validator.validate(current_metrics, baseline_metrics=baseline_metrics)

        regression_gates = [r for r in report.results if "regression" in r.gate_name]
        assert any(not r.passed for r in regression_gates)

    def test_load_baseline_metrics(self, temp_directory):
        """Test loading baseline metrics from file."""
        baseline = {"accuracy": 0.95, "f1_score": 0.90}
        filepath = os.path.join(temp_directory, "baseline.json")

        with open(filepath, "w") as f:
            json.dump({"metrics": baseline}, f)

        validator = QualityGateValidator()
        loaded = validator.load_baseline_metrics(filepath)

        assert loaded == baseline

    def test_load_baseline_not_found(self):
        """Test loading non-existent baseline raises error."""
        validator = QualityGateValidator()

        with pytest.raises(FileNotFoundError):
            validator.load_baseline_metrics("nonexistent.json")

    def test_save_as_baseline(self, temp_directory, baseline_metrics):
        """Test saving metrics as baseline."""
        filepath = os.path.join(temp_directory, "new_baseline.json")

        validator = QualityGateValidator()
        validator.save_as_baseline(
            metrics=baseline_metrics,
            filepath=filepath,
            model_version="1.0.0",
        )

        assert os.path.exists(filepath)

        with open(filepath, "r") as f:
            saved = json.load(f)

        assert saved["model_version"] == "1.0.0"
        assert saved["metrics"] == baseline_metrics

    def test_model_version_in_report(self, baseline_metrics):
        """Test model version is included in report."""
        validator = QualityGateValidator()
        report = validator.validate(baseline_metrics, model_version="2.0.0")

        assert report.model_version == "2.0.0"


class TestCheckDeploymentReadiness:
    """Test suite for convenience function."""

    def test_ready_for_deployment(self, baseline_metrics):
        """Test deployment readiness check - pass."""
        ready = check_deployment_readiness(baseline_metrics)

        assert ready

    def test_not_ready_for_deployment(self):
        """Test deployment readiness check - fail."""
        poor_metrics = {
            "accuracy": 0.70,
            "f1_score": 0.60,
            "roc_auc": 0.75,
            "precision": 0.65,
            "recall": 0.55,
        }

        ready = check_deployment_readiness(poor_metrics)

        assert not ready

    def test_with_baseline(self, baseline_metrics, temp_directory):
        """Test deployment readiness with baseline comparison."""
        filepath = os.path.join(temp_directory, "baseline.json")

        with open(filepath, "w") as f:
            json.dump({"metrics": baseline_metrics}, f)

        current_metrics = {
            "accuracy": baseline_metrics["accuracy"] - 0.01,
            "f1_score": baseline_metrics["f1_score"] - 0.01,
            "roc_auc": baseline_metrics["roc_auc"] - 0.01,
            "precision": 0.90,
            "recall": 0.85,
        }

        ready = check_deployment_readiness(current_metrics, baseline_path=filepath)

        assert ready

    def test_with_custom_config(self, baseline_metrics):
        """Test deployment readiness with custom config."""
        config = {
            "minimum_accuracy": 0.99,
            "minimum_f1_score": 0.99,
        }

        ready = check_deployment_readiness(baseline_metrics, config=config)

        assert not ready
