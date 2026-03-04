"""
Canary deployment for models.

Traffic split: 90% old model, 10% new model.
Evaluate prediction consistency, error rate, latency.
Promote new model only if metrics are stable.
"""

import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class CanaryMetrics:
    """Metrics collected during canary deployment."""

    new_model_predictions: int = 0
    new_model_errors: int = 0
    new_model_total_latency_ms: float = 0
    old_model_predictions: int = 0
    old_model_errors: int = 0
    old_model_total_latency_ms: float = 0
    prediction_discrepancies: int = 0
    total_pairs: int = 0

    @property
    def new_model_error_rate(self) -> float:
        if self.new_model_predictions == 0:
            return 0.0
        return self.new_model_errors / self.new_model_predictions

    @property
    def new_model_avg_latency_ms(self) -> float:
        if self.new_model_predictions == 0:
            return 0.0
        return self.new_model_total_latency_ms / self.new_model_predictions

    @property
    def discrepancy_rate(self) -> float:
        if self.total_pairs == 0:
            return 0.0
        return self.prediction_discrepancies / self.total_pairs


class CanaryDeployment:
    """
    Canary deployment controller.

    Routes 10% of traffic to new model, 90% to old model.
    Tracks metrics for promotion decision.
    """

    def __init__(
        self,
        traffic_split_new: float = 0.1,
        max_error_rate: float = 0.05,
        max_latency_ratio: float = 1.5,
        max_discrepancy_rate: float = 0.1,
        min_samples: int = 100,
    ):
        """
        Initialize canary deployment.

        Args:
            traffic_split_new: Fraction of traffic to new model (0-1)
            max_error_rate: Max allowed error rate for new model
            max_latency_ratio: Max ratio of new/old model latency
            max_discrepancy_rate: Max prediction discrepancy rate
            min_samples: Minimum samples before promotion evaluation
        """
        self.traffic_split_new = traffic_split_new
        self.max_error_rate = max_error_rate
        self.max_latency_ratio = max_latency_ratio
        self.max_discrepancy_rate = max_discrepancy_rate
        self.min_samples = min_samples
        self._metrics = CanaryMetrics()

    def should_use_new_model(self, request_id: Optional[str] = None) -> bool:
        """
        Determine if request should use new model (canary).

        Uses consistent hashing for request_id to ensure same
        request always goes to same model during canary.
        """
        if request_id is None:
            import uuid
            request_id = str(uuid.uuid4())

        hash_val = int(hashlib.md5(request_id.encode()).hexdigest(), 16)
        bucket = (hash_val % 100) / 100.0
        return bucket < self.traffic_split_new

    def record_prediction(
        self,
        used_new_model: bool,
        success: bool,
        latency_ms: float,
        request_id: Optional[str] = None,
    ) -> None:
        """Record a prediction for metrics."""
        if used_new_model:
            self._metrics.new_model_predictions += 1
            if not success:
                self._metrics.new_model_errors += 1
            self._metrics.new_model_total_latency_ms += latency_ms
        else:
            self._metrics.old_model_predictions += 1
            if not success:
                self._metrics.old_model_errors += 1
            self._metrics.old_model_total_latency_ms += latency_ms

    def record_pair_comparison(
        self,
        old_prediction: Any,
        new_prediction: Any,
    ) -> None:
        """Record comparison when both models ran (shadow mode)."""
        self._metrics.total_pairs += 1
        if old_prediction != new_prediction:
            self._metrics.prediction_discrepancies += 1

    def should_promote(self) -> tuple:
        """
        Evaluate if new model should be promoted to 100%.

        Returns:
            (should_promote, reason)
        """
        m = self._metrics

        if m.new_model_predictions < self.min_samples:
            return False, f"Need {self.min_samples} samples, have {m.new_model_predictions}"

        if m.new_model_error_rate > self.max_error_rate:
            return False, f"Error rate {m.new_model_error_rate:.2%} exceeds {self.max_error_rate:.2%}"

        old_avg = m.old_model_total_latency_ms / m.old_model_predictions if m.old_model_predictions else 1
        if m.new_model_avg_latency_ms / old_avg > self.max_latency_ratio:
            return False, f"Latency ratio {m.new_model_avg_latency_ms/old_avg:.2f} exceeds {self.max_latency_ratio}"

        if m.total_pairs >= self.min_samples and m.discrepancy_rate > self.max_discrepancy_rate:
            return False, f"Discrepancy rate {m.discrepancy_rate:.2%} exceeds {self.max_discrepancy_rate:.2%}"

        return True, "All metrics within acceptable range"

    def get_metrics(self) -> Dict[str, Any]:
        """Get current canary metrics."""
        m = self._metrics
        promote, reason = self.should_promote()
        return {
            "new_model_predictions": m.new_model_predictions,
            "new_model_errors": m.new_model_errors,
            "new_model_error_rate": m.new_model_error_rate,
            "new_model_avg_latency_ms": m.new_model_avg_latency_ms,
            "old_model_predictions": m.old_model_predictions,
            "prediction_discrepancies": m.prediction_discrepancies,
            "total_pairs": m.total_pairs,
            "discrepancy_rate": m.discrepancy_rate,
            "should_promote": promote,
            "promotion_reason": reason,
        }

    def reset_metrics(self) -> None:
        """Reset metrics for new canary run."""
        self._metrics = CanaryMetrics()
