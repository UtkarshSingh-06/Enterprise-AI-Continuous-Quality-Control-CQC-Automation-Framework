"""
Alert management for CQC Framework.

Handles alerts for drift detection, quality gate failures,
and system health issues.
"""

import logging
from typing import Dict, Any, Optional, List, Callable
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


class AlertSeverity(Enum):
    """Alert severity levels."""

    INFO = "info"
    WARNING = "warning"
    ERROR = "error"
    CRITICAL = "critical"


class AlertType(Enum):
    """Types of alerts."""

    DRIFT_DETECTED = "drift_detected"
    QUALITY_GATE_FAILED = "quality_gate_failed"
    PERFORMANCE_DEGRADATION = "performance_degradation"
    HIGH_LATENCY = "high_latency"
    ERROR_RATE_HIGH = "error_rate_high"
    MODEL_ACCURACY_DROP = "model_accuracy_drop"
    SYSTEM_HEALTH = "system_health"


@dataclass
class Alert:
    """Represents an alert event."""

    alert_type: AlertType
    severity: AlertSeverity
    title: str
    description: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)
    acknowledged: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "alert_type": self.alert_type.value,
            "severity": self.severity.value,
            "title": self.title,
            "description": self.description,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
            "acknowledged": self.acknowledged,
        }


class AlertManager:
    """
    Manages alerts for the CQC system.

    Tracks alerts, triggers notifications, and maintains alert history.
    """

    def __init__(self, max_history: int = 1000):
        """
        Initialize the alert manager.

        Args:
            max_history: Maximum number of alerts to keep in history
        """
        self.max_history = max_history
        self._alerts: List[Alert] = []
        self._handlers: Dict[AlertType, List[Callable[[Alert], None]]] = {}

        for alert_type in AlertType:
            self._handlers[alert_type] = []

    def register_handler(
        self, alert_type: AlertType, handler: Callable[[Alert], None]
    ) -> None:
        """
        Register a handler for an alert type.

        Args:
            alert_type: Type of alert to handle
            handler: Callback function to handle the alert
        """
        self._handlers[alert_type].append(handler)
        logger.info(f"Registered handler for {alert_type.value}")

    def raise_alert(
        self,
        alert_type: AlertType,
        severity: AlertSeverity,
        title: str,
        description: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Alert:
        """
        Raise a new alert.

        Args:
            alert_type: Type of the alert
            severity: Severity level
            title: Alert title
            description: Detailed description
            metadata: Additional metadata

        Returns:
            The created Alert object
        """
        alert = Alert(
            alert_type=alert_type,
            severity=severity,
            title=title,
            description=description,
            metadata=metadata or {},
        )

        self._alerts.append(alert)

        if len(self._alerts) > self.max_history:
            self._alerts = self._alerts[-self.max_history:]

        for handler in self._handlers[alert_type]:
            try:
                handler(alert)
            except Exception as e:
                logger.error(f"Alert handler failed: {e}")

        log_func = {
            AlertSeverity.INFO: logger.info,
            AlertSeverity.WARNING: logger.warning,
            AlertSeverity.ERROR: logger.error,
            AlertSeverity.CRITICAL: logger.critical,
        }.get(severity, logger.warning)

        log_func(f"Alert raised: [{alert_type.value}] {title} - {description}")

        return alert

    def raise_drift_alert(
        self,
        drift_score: float,
        affected_features: List[str],
        threshold: float,
    ) -> Alert:
        """
        Raise a data drift alert.

        Args:
            drift_score: Overall drift score
            affected_features: List of features with drift
            threshold: Drift threshold that was exceeded

        Returns:
            The created Alert
        """
        severity = (
            AlertSeverity.CRITICAL
            if drift_score > threshold * 2
            else AlertSeverity.WARNING
        )

        return self.raise_alert(
            alert_type=AlertType.DRIFT_DETECTED,
            severity=severity,
            title="Data Drift Detected",
            description=(
                f"Data drift detected with score {drift_score:.4f} "
                f"(threshold: {threshold}). Affected features: {affected_features}"
            ),
            metadata={
                "drift_score": drift_score,
                "threshold": threshold,
                "affected_features": affected_features,
                "feature_count": len(affected_features),
            },
        )

    def raise_quality_gate_alert(
        self,
        failed_gates: List[str],
        metrics: Dict[str, float],
    ) -> Alert:
        """
        Raise a quality gate failure alert.

        Args:
            failed_gates: List of failed quality gates
            metrics: Current metrics values

        Returns:
            The created Alert
        """
        return self.raise_alert(
            alert_type=AlertType.QUALITY_GATE_FAILED,
            severity=AlertSeverity.ERROR,
            title="Quality Gates Failed",
            description=(
                f"Model failed quality gates: {failed_gates}. "
                f"Deployment blocked."
            ),
            metadata={
                "failed_gates": failed_gates,
                "metrics": metrics,
            },
        )

    def raise_latency_alert(
        self,
        current_latency_ms: float,
        threshold_ms: float,
    ) -> Alert:
        """
        Raise a high latency alert.

        Args:
            current_latency_ms: Current latency
            threshold_ms: Latency threshold

        Returns:
            The created Alert
        """
        return self.raise_alert(
            alert_type=AlertType.HIGH_LATENCY,
            severity=AlertSeverity.WARNING,
            title="High Inference Latency",
            description=(
                f"Inference latency {current_latency_ms:.2f}ms "
                f"exceeds threshold {threshold_ms:.2f}ms"
            ),
            metadata={
                "current_latency_ms": current_latency_ms,
                "threshold_ms": threshold_ms,
            },
        )

    def raise_accuracy_alert(
        self,
        current_accuracy: float,
        baseline_accuracy: float,
        degradation: float,
    ) -> Alert:
        """
        Raise a model accuracy degradation alert.

        Args:
            current_accuracy: Current accuracy
            baseline_accuracy: Baseline accuracy
            degradation: Amount of degradation

        Returns:
            The created Alert
        """
        severity = (
            AlertSeverity.CRITICAL if degradation > 0.1 else AlertSeverity.ERROR
        )

        return self.raise_alert(
            alert_type=AlertType.MODEL_ACCURACY_DROP,
            severity=severity,
            title="Model Accuracy Degradation",
            description=(
                f"Model accuracy dropped from {baseline_accuracy:.4f} "
                f"to {current_accuracy:.4f} (degradation: {degradation:.4f})"
            ),
            metadata={
                "current_accuracy": current_accuracy,
                "baseline_accuracy": baseline_accuracy,
                "degradation": degradation,
            },
        )

    def get_alerts(
        self,
        alert_type: Optional[AlertType] = None,
        severity: Optional[AlertSeverity] = None,
        unacknowledged_only: bool = False,
        limit: int = 100,
    ) -> List[Alert]:
        """
        Get alerts with optional filtering.

        Args:
            alert_type: Filter by alert type
            severity: Filter by severity
            unacknowledged_only: Only return unacknowledged alerts
            limit: Maximum number of alerts to return

        Returns:
            List of matching alerts
        """
        alerts = self._alerts.copy()

        if alert_type:
            alerts = [a for a in alerts if a.alert_type == alert_type]

        if severity:
            alerts = [a for a in alerts if a.severity == severity]

        if unacknowledged_only:
            alerts = [a for a in alerts if not a.acknowledged]

        return alerts[-limit:]

    def acknowledge_alert(self, index: int) -> bool:
        """
        Acknowledge an alert.

        Args:
            index: Index of the alert to acknowledge

        Returns:
            True if acknowledged successfully
        """
        if 0 <= index < len(self._alerts):
            self._alerts[index].acknowledged = True
            return True
        return False

    def get_summary(self) -> Dict[str, Any]:
        """
        Get alert summary statistics.

        Returns:
            Summary dictionary
        """
        unacknowledged = [a for a in self._alerts if not a.acknowledged]

        return {
            "total_alerts": len(self._alerts),
            "unacknowledged": len(unacknowledged),
            "by_severity": {
                s.value: len([a for a in self._alerts if a.severity == s])
                for s in AlertSeverity
            },
            "by_type": {
                t.value: len([a for a in self._alerts if a.alert_type == t])
                for t in AlertType
            },
        }

    def clear_history(self) -> None:
        """Clear all alert history."""
        self._alerts = []
        logger.info("Alert history cleared")
