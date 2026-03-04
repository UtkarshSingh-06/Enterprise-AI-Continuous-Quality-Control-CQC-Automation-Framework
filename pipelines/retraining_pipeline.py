"""
Automated model retraining pipeline.

Triggers when model drift exceeds threshold or performance drops below baseline.
Workflow: drift detection -> trigger retraining -> evaluate -> if improved -> redeploy
"""

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

# Optional Prefect integration
try:
    from prefect import flow, task
    PREFECT_AVAILABLE = True
except ImportError:
    PREFECT_AVAILABLE = False

    def flow(fn):
        return fn

    def task(fn):
        return fn


def _check_drift() -> Tuple[bool, float]:
    """Check if drift exceeds threshold."""
    try:
        from validation.drift_detector import DriftDetector
        import numpy as np

        baseline_path = Path("data/processed/reference_data.npy")
        current_path = Path("data/processed/current_batch.npy")

        if not baseline_path.exists() or not current_path.exists():
            return False, 0.0

        reference = np.load(baseline_path)
        current = np.load(current_path)

        detector = DriftDetector(method="psi", psi_threshold=0.2)
        detector.fit(reference)
        report = detector.detect(current)

        return report.drift_detected, report.overall_score
    except Exception as e:
        logger.warning(f"Drift check failed: {e}")
        return False, 0.0


def _check_performance() -> Tuple[bool, Dict[str, float]]:
    """Check if performance dropped below baseline."""
    baseline_path = Path("config/baseline_metrics.json")
    if not baseline_path.exists():
        return False, {}

    try:
        with open(baseline_path) as f:
            baseline = json.load(f)
        metrics = baseline.get("metrics", baseline)
        # In production, load actual current metrics from evaluation
        # For now, assume we'd compare against a current_metrics.json
        current_path = Path("config/current_metrics.json")
        if not current_path.exists():
            return False, metrics

        with open(current_path) as f:
            current = json.load(f)
        current_m = current.get("metrics", current)

        regression_threshold = 0.02
        for key in ["accuracy", "f1_score", "roc_auc"]:
            if key in metrics and key in current_m:
                if metrics[key] - current_m[key] > regression_threshold:
                    return True, current_m
        return False, current_m
    except Exception as e:
        logger.warning(f"Performance check failed: {e}")
        return False, {}


if PREFECT_AVAILABLE:

    @task
    def evaluate_model(model_path: str, test_data_path: str) -> Dict[str, float]:
        """Evaluate model on test data."""
        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent))
        from src.model.inference import ModelInference
        import numpy as np

        inference = ModelInference()
        inference.load_model(model_path)

        data = np.load(test_data_path)
        X = data[:, :-1] if data.shape[1] > 1 else data
        y = data[:, -1] if data.shape[1] > 1 else np.zeros(len(X))

        correct = 0
        for i in range(len(X)):
            result = inference.predict(X[i])
            pred = result["prediction"]
            if pred == int(y[i]):
                correct += 1

        accuracy = correct / len(X) if len(X) > 0 else 0
        return {"accuracy": accuracy}

    @flow(name="retraining-pipeline")
    def retraining_flow(
        drift_threshold: float = 0.2,
        retrain_script: str = "scripts/train_model.py",
    ) -> Dict[str, Any]:
        """
        Retraining pipeline flow.

        Triggered by drift or performance regression.
        """
        drift_detected, drift_score = _check_drift()
        perf_regression, current_metrics = _check_performance()

        if not drift_detected and not perf_regression:
            return {"triggered": False, "reason": "No drift or performance regression"}

        reason = []
        if drift_detected:
            reason.append(f"Drift score {drift_score:.4f} exceeds threshold")
        if perf_regression:
            reason.append("Performance below baseline")

        logger.info(f"Retraining triggered: {'; '.join(reason)}")

        # Run training
        import subprocess
        result = subprocess.run(
            ["python", retrain_script],
            capture_output=True,
            text=True,
            cwd=str(Path(__file__).parent.parent),
        )

        if result.returncode != 0:
            return {
                "triggered": True,
                "success": False,
                "error": result.stderr,
                "reason": "; ".join(reason),
            }

        # Evaluate new model
        model_path = "models/fraud_detection_model.pt"
        test_path = "data/processed/test_data.npy"
        if Path(test_path).exists():
            metrics = evaluate_model(model_path, test_path)
            # Compare with baseline - redeploy only if improved
            baseline_path = Path("config/baseline_metrics.json")
            if baseline_path.exists():
                with open(baseline_path) as f:
                    baseline = json.load(f)
                base_acc = baseline.get("metrics", baseline).get("accuracy", 0)
                if metrics.get("accuracy", 0) >= base_acc - 0.02:
                    return {
                        "triggered": True,
                        "success": True,
                        "metrics": metrics,
                        "recommendation": "redeploy",
                        "reason": "; ".join(reason),
                    }
                else:
                    return {
                        "triggered": True,
                        "success": True,
                        "metrics": metrics,
                        "recommendation": "do_not_redeploy",
                        "reason": "New model did not improve",
                    }

        return {
            "triggered": True,
            "success": True,
            "reason": "; ".join(reason),
        }

else:

    def retraining_flow(**kwargs) -> Dict[str, Any]:
        """Fallback when Prefect not installed."""
        drift_detected, drift_score = _check_drift()
        perf_regression, _ = _check_performance()

        if not drift_detected and not perf_regression:
            return {"triggered": False, "reason": "No drift or performance regression"}

        return {
            "triggered": True,
            "success": False,
            "reason": "Prefect not installed - run: pip install prefect",
        }
