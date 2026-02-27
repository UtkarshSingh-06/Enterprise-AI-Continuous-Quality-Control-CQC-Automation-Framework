"""
Quality gates module for model deployment control.

Implements strict quality checks that must pass before a model
can be deployed to production.
"""

import json
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class QualityGateResult:
    """Result of quality gate evaluation."""

    passed: bool
    gate_name: str
    actual_value: float
    threshold: float
    message: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "passed": self.passed,
            "gate_name": self.gate_name,
            "actual_value": self.actual_value,
            "threshold": self.threshold,
            "message": self.message,
        }


@dataclass
class QualityGateReport:
    """Comprehensive quality gate report."""

    all_passed: bool
    timestamp: str
    model_version: str
    results: List[QualityGateResult] = field(default_factory=list)
    summary: Dict[str, Any] = field(default_factory=dict)

    def add_result(self, result: QualityGateResult) -> None:
        """Add a gate result."""
        self.results.append(result)
        if not result.passed:
            self.all_passed = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "all_passed": self.all_passed,
            "timestamp": self.timestamp,
            "model_version": self.model_version,
            "total_gates": len(self.results),
            "passed_gates": sum(1 for r in self.results if r.passed),
            "failed_gates": sum(1 for r in self.results if not r.passed),
            "results": [r.to_dict() for r in self.results],
            "summary": self.summary,
        }


class QualityGateValidator:
    """
    Validates model metrics against quality gates.

    Ensures models meet minimum quality standards before deployment.
    """

    def __init__(
        self,
        minimum_accuracy: float = 0.90,
        minimum_precision: float = 0.85,
        minimum_recall: float = 0.80,
        minimum_f1_score: float = 0.85,
        minimum_roc_auc: float = 0.92,
        maximum_inference_time_ms: float = 100.0,
        regression_threshold: float = 0.02,
    ):
        """
        Initialize quality gate validator.

        Args:
            minimum_accuracy: Minimum required accuracy
            minimum_precision: Minimum required precision
            minimum_recall: Minimum required recall
            minimum_f1_score: Minimum required F1 score
            minimum_roc_auc: Minimum required ROC-AUC
            maximum_inference_time_ms: Maximum allowed inference time
            regression_threshold: Maximum allowed regression from baseline
        """
        self.thresholds = {
            "accuracy": minimum_accuracy,
            "precision": minimum_precision,
            "recall": minimum_recall,
            "f1_score": minimum_f1_score,
            "roc_auc": minimum_roc_auc,
        }
        self.maximum_inference_time_ms = maximum_inference_time_ms
        self.regression_threshold = regression_threshold

    def validate(
        self,
        metrics: Dict[str, float],
        model_version: str = "unknown",
        baseline_metrics: Optional[Dict[str, float]] = None,
    ) -> QualityGateReport:
        """
        Validate model metrics against all quality gates.

        Args:
            metrics: Dictionary of metric names to values
            model_version: Version of the model being validated
            baseline_metrics: Optional baseline for regression testing

        Returns:
            QualityGateReport with all results
        """
        report = QualityGateReport(
            all_passed=True,
            timestamp=datetime.utcnow().isoformat(),
            model_version=model_version,
        )

        for metric_name, threshold in self.thresholds.items():
            if metric_name in metrics:
                result = self._check_minimum_threshold(
                    metric_name, metrics[metric_name], threshold
                )
                report.add_result(result)
            else:
                report.add_result(QualityGateResult(
                    passed=False,
                    gate_name=f"minimum_{metric_name}",
                    actual_value=0.0,
                    threshold=threshold,
                    message=f"Metric '{metric_name}' not found in results",
                ))

        if "average_inference_time_ms" in metrics:
            result = self._check_inference_time(
                metrics["average_inference_time_ms"],
                self.maximum_inference_time_ms,
            )
            report.add_result(result)

        if baseline_metrics:
            regression_results = self._check_regression(metrics, baseline_metrics)
            for result in regression_results:
                report.add_result(result)

        report.summary = {
            "metrics_evaluated": list(metrics.keys()),
            "baseline_comparison": baseline_metrics is not None,
        }

        log_func = logger.info if report.all_passed else logger.error
        log_func(
            f"Quality gates {'PASSED' if report.all_passed else 'FAILED'}: "
            f"{sum(1 for r in report.results if r.passed)}/{len(report.results)} gates passed"
        )

        return report

    def _check_minimum_threshold(
        self, metric_name: str, actual: float, threshold: float
    ) -> QualityGateResult:
        """
        Check if metric meets minimum threshold.

        Args:
            metric_name: Name of the metric
            actual: Actual value
            threshold: Minimum threshold

        Returns:
            QualityGateResult
        """
        passed = actual >= threshold

        return QualityGateResult(
            passed=passed,
            gate_name=f"minimum_{metric_name}",
            actual_value=actual,
            threshold=threshold,
            message=(
                f"{metric_name} ({actual:.4f}) meets threshold ({threshold:.4f})"
                if passed
                else f"{metric_name} ({actual:.4f}) below threshold ({threshold:.4f})"
            ),
        )

    def _check_inference_time(
        self, actual_time: float, max_time: float
    ) -> QualityGateResult:
        """
        Check if inference time is acceptable.

        Args:
            actual_time: Actual inference time in ms
            max_time: Maximum allowed time in ms

        Returns:
            QualityGateResult
        """
        passed = actual_time <= max_time

        return QualityGateResult(
            passed=passed,
            gate_name="maximum_inference_time",
            actual_value=actual_time,
            threshold=max_time,
            message=(
                f"Inference time ({actual_time:.2f}ms) within limit ({max_time:.2f}ms)"
                if passed
                else f"Inference time ({actual_time:.2f}ms) exceeds limit ({max_time:.2f}ms)"
            ),
        )

    def _check_regression(
        self, current_metrics: Dict[str, float], baseline_metrics: Dict[str, float]
    ) -> List[QualityGateResult]:
        """
        Check for metric regression against baseline.

        Args:
            current_metrics: Current model metrics
            baseline_metrics: Baseline metrics for comparison

        Returns:
            List of QualityGateResults for regression checks
        """
        results = []

        for metric_name in ["accuracy", "f1_score", "roc_auc"]:
            if metric_name in current_metrics and metric_name in baseline_metrics:
                current = current_metrics[metric_name]
                baseline = baseline_metrics[metric_name]
                regression = baseline - current

                passed = regression <= self.regression_threshold

                results.append(QualityGateResult(
                    passed=passed,
                    gate_name=f"regression_{metric_name}",
                    actual_value=regression,
                    threshold=self.regression_threshold,
                    message=(
                        f"{metric_name} regression ({regression:.4f}) within threshold"
                        if passed
                        else f"{metric_name} regression ({regression:.4f}) exceeds threshold ({self.regression_threshold:.4f})"
                    ),
                ))

        return results

    def load_baseline_metrics(self, filepath: str) -> Dict[str, float]:
        """
        Load baseline metrics from JSON file.

        Args:
            filepath: Path to baseline metrics JSON

        Returns:
            Dictionary of baseline metrics
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Baseline metrics file not found: {filepath}")

        with open(path, "r") as f:
            data = json.load(f)

        return data.get("metrics", data)

    def save_as_baseline(
        self,
        metrics: Dict[str, float],
        filepath: str,
        model_version: str,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save current metrics as new baseline.

        Args:
            metrics: Metrics to save as baseline
            filepath: Path to save baseline
            model_version: Model version
            additional_info: Optional additional information
        """
        baseline_data = {
            "model_version": model_version,
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": metrics,
        }

        if additional_info:
            baseline_data.update(additional_info)

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(baseline_data, f, indent=2)

        logger.info(f"Baseline metrics saved to {filepath}")


def check_deployment_readiness(
    metrics: Dict[str, float],
    baseline_path: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Convenience function to check if model is ready for deployment.

    Args:
        metrics: Current model metrics
        baseline_path: Optional path to baseline metrics
        config: Optional configuration overrides

    Returns:
        True if model passes all quality gates
    """
    if config:
        validator = QualityGateValidator(**config)
    else:
        validator = QualityGateValidator()

    baseline_metrics = None
    if baseline_path:
        try:
            baseline_metrics = validator.load_baseline_metrics(baseline_path)
        except FileNotFoundError:
            logger.warning(f"Baseline not found at {baseline_path}, skipping regression check")

    report = validator.validate(
        metrics=metrics,
        baseline_metrics=baseline_metrics,
    )

    return report.all_passed
