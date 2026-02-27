"""
Data drift detection module.

Implements statistical methods (PSI, KL divergence) to detect
when incoming data distributions deviate from training data.
"""

import logging
from typing import Dict, Any, Optional, List, Tuple
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class DriftResult:
    """Result of drift detection for a single feature."""

    feature_name: str
    drift_detected: bool
    score: float
    threshold: float
    method: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature_name": self.feature_name,
            "drift_detected": self.drift_detected,
            "score": self.score,
            "threshold": self.threshold,
            "method": self.method,
        }


@dataclass
class DriftReport:
    """Comprehensive drift detection report."""

    drift_detected: bool
    overall_score: float
    timestamp: str
    method: str
    threshold: float
    feature_results: List[DriftResult] = field(default_factory=list)
    drifted_features: List[str] = field(default_factory=list)

    def add_result(self, result: DriftResult) -> None:
        """Add a feature result."""
        self.feature_results.append(result)
        if result.drift_detected:
            self.drifted_features.append(result.feature_name)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "drift_detected": self.drift_detected,
            "overall_score": self.overall_score,
            "timestamp": self.timestamp,
            "method": self.method,
            "threshold": self.threshold,
            "total_features": len(self.feature_results),
            "drifted_features_count": len(self.drifted_features),
            "drifted_features": self.drifted_features,
            "feature_results": [r.to_dict() for r in self.feature_results],
        }


class DriftDetector:
    """
    Detects data drift using statistical methods.

    Supports Population Stability Index (PSI) and KL divergence.
    """

    def __init__(
        self,
        method: str = "psi",
        psi_threshold: float = 0.2,
        kl_threshold: float = 0.1,
        n_bins: int = 10,
    ):
        """
        Initialize drift detector.

        Args:
            method: Detection method ('psi' or 'kl_divergence')
            psi_threshold: Threshold for PSI (>0.2 indicates significant drift)
            kl_threshold: Threshold for KL divergence
            n_bins: Number of bins for distribution comparison
        """
        if method not in ("psi", "kl_divergence"):
            raise ValueError(f"Unknown method: {method}. Use 'psi' or 'kl_divergence'")

        self.method = method
        self.psi_threshold = psi_threshold
        self.kl_threshold = kl_threshold
        self.n_bins = n_bins

        self._reference_distributions: Dict[str, np.ndarray] = {}
        self._reference_bins: Dict[str, np.ndarray] = {}
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        """Check if detector is fitted with reference data."""
        return self._fitted

    def fit(
        self, reference_data: np.ndarray, feature_names: Optional[List[str]] = None
    ) -> "DriftDetector":
        """
        Fit detector with reference (training) data.

        Args:
            reference_data: Reference data array (n_samples, n_features)
            feature_names: Optional feature names

        Returns:
            Self for method chaining
        """
        if len(reference_data.shape) == 1:
            reference_data = reference_data.reshape(-1, 1)

        n_features = reference_data.shape[1]

        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(n_features)]

        for i, name in enumerate(feature_names):
            feature_data = reference_data[:, i]

            hist, bins = np.histogram(feature_data, bins=self.n_bins)
            hist = hist / len(feature_data)
            hist = np.clip(hist, 1e-10, 1)

            self._reference_distributions[name] = hist
            self._reference_bins[name] = bins

        self._fitted = True
        logger.info(f"Drift detector fitted on {n_features} features")

        return self

    def detect(
        self, current_data: np.ndarray, feature_names: Optional[List[str]] = None
    ) -> DriftReport:
        """
        Detect drift in current data compared to reference.

        Args:
            current_data: Current data array (n_samples, n_features)
            feature_names: Optional feature names

        Returns:
            DriftReport with all results
        """
        if not self._fitted:
            raise ValueError("Detector not fitted. Call fit() first.")

        if len(current_data.shape) == 1:
            current_data = current_data.reshape(-1, 1)

        if feature_names is None:
            feature_names = list(self._reference_distributions.keys())

        threshold = self.psi_threshold if self.method == "psi" else self.kl_threshold

        report = DriftReport(
            drift_detected=False,
            overall_score=0.0,
            timestamp=datetime.utcnow().isoformat(),
            method=self.method,
            threshold=threshold,
        )

        scores = []

        for i, name in enumerate(feature_names):
            if name not in self._reference_distributions:
                logger.warning(f"Feature '{name}' not in reference, skipping")
                continue

            feature_data = current_data[:, i]
            reference_dist = self._reference_distributions[name]
            bins = self._reference_bins[name]

            current_hist, _ = np.histogram(feature_data, bins=bins)
            current_hist = current_hist / len(feature_data)
            current_hist = np.clip(current_hist, 1e-10, 1)

            if self.method == "psi":
                score = self._calculate_psi(reference_dist, current_hist)
            else:
                score = self._calculate_kl_divergence(reference_dist, current_hist)

            scores.append(score)
            drift_detected = score > threshold

            result = DriftResult(
                feature_name=name,
                drift_detected=drift_detected,
                score=score,
                threshold=threshold,
                method=self.method,
            )
            report.add_result(result)

        report.overall_score = np.mean(scores) if scores else 0.0
        report.drift_detected = len(report.drifted_features) > 0

        log_func = logger.warning if report.drift_detected else logger.info
        log_func(
            f"Drift detection: {'DRIFT DETECTED' if report.drift_detected else 'No drift'}, "
            f"overall score: {report.overall_score:.4f}, "
            f"features with drift: {len(report.drifted_features)}/{len(feature_names)}"
        )

        return report

    def _calculate_psi(
        self, reference: np.ndarray, current: np.ndarray
    ) -> float:
        """
        Calculate Population Stability Index.

        PSI = sum((current_pct - reference_pct) * ln(current_pct / reference_pct))

        Interpretation:
        - PSI < 0.1: No significant shift
        - 0.1 <= PSI < 0.2: Moderate shift
        - PSI >= 0.2: Significant shift

        Args:
            reference: Reference distribution
            current: Current distribution

        Returns:
            PSI value
        """
        psi = np.sum((current - reference) * np.log(current / reference))
        return float(psi)

    def _calculate_kl_divergence(
        self, reference: np.ndarray, current: np.ndarray
    ) -> float:
        """
        Calculate KL divergence.

        Args:
            reference: Reference distribution
            current: Current distribution

        Returns:
            KL divergence value
        """
        return float(stats.entropy(reference, current))

    def get_feature_importance_for_drift(self) -> Dict[str, float]:
        """
        Get relative drift contribution by feature.

        Returns:
            Dictionary of feature names to drift contribution
        """
        if not self._fitted:
            return {}

        return {
            name: float(np.std(dist))
            for name, dist in self._reference_distributions.items()
        }

    def monitor_batch(
        self,
        batch_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
        alert_callback: Optional[callable] = None,
    ) -> DriftReport:
        """
        Monitor a batch of data for drift and optionally trigger alerts.

        Args:
            batch_data: Batch of data to monitor
            feature_names: Optional feature names
            alert_callback: Optional callback for drift alerts

        Returns:
            DriftReport
        """
        report = self.detect(batch_data, feature_names)

        if report.drift_detected and alert_callback:
            alert_callback(report)

        return report


class RealTimeDriftMonitor:
    """
    Real-time drift monitoring with sliding window.

    Accumulates predictions and periodically checks for drift.
    """

    def __init__(
        self,
        detector: DriftDetector,
        window_size: int = 1000,
        check_interval: int = 100,
    ):
        """
        Initialize real-time monitor.

        Args:
            detector: Fitted DriftDetector
            window_size: Size of sliding window
            check_interval: How often to check for drift
        """
        self.detector = detector
        self.window_size = window_size
        self.check_interval = check_interval

        self._buffer: List[np.ndarray] = []
        self._sample_count = 0
        self._feature_names: Optional[List[str]] = None
        self._last_report: Optional[DriftReport] = None

    def add_sample(
        self, sample: np.ndarray, feature_names: Optional[List[str]] = None
    ) -> Optional[DriftReport]:
        """
        Add a sample to the monitoring buffer.

        Args:
            sample: Single sample array
            feature_names: Optional feature names

        Returns:
            DriftReport if check was triggered, None otherwise
        """
        self._buffer.append(sample)
        self._sample_count += 1

        if feature_names:
            self._feature_names = feature_names

        if len(self._buffer) > self.window_size:
            self._buffer = self._buffer[-self.window_size:]

        if self._sample_count % self.check_interval == 0:
            return self.check_drift()

        return None

    def check_drift(self) -> DriftReport:
        """
        Check for drift using current buffer.

        Returns:
            DriftReport
        """
        if len(self._buffer) < 10:
            return DriftReport(
                drift_detected=False,
                overall_score=0.0,
                timestamp=datetime.utcnow().isoformat(),
                method=self.detector.method,
                threshold=self.detector.psi_threshold,
            )

        data = np.vstack(self._buffer)
        self._last_report = self.detector.detect(data, self._feature_names)

        return self._last_report

    def get_status(self) -> Dict[str, Any]:
        """
        Get current monitoring status.

        Returns:
            Status dictionary
        """
        return {
            "samples_processed": self._sample_count,
            "buffer_size": len(self._buffer),
            "window_size": self.window_size,
            "last_drift_detected": (
                self._last_report.drift_detected if self._last_report else None
            ),
            "last_overall_score": (
                self._last_report.overall_score if self._last_report else None
            ),
        }
