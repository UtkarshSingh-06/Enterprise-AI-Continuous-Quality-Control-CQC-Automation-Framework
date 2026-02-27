"""
Structured logging configuration for production deployment.

Supports both console and CloudWatch logging with JSON formatting
for easy parsing and analysis.
"""

import logging
import os
import sys
from typing import Optional
from datetime import datetime

import structlog


def setup_logging(
    log_level: Optional[str] = None,
    json_format: bool = True,
) -> None:
    """
    Configure structured logging for the application.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        json_format: Whether to use JSON formatting
    """
    if log_level is None:
        log_level = os.getenv("LOG_LEVEL", "INFO")

    level = getattr(logging, log_level.upper(), logging.INFO)

    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    shared_processors = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.stdlib.add_logger_name,
    ]

    if json_format:
        processors = shared_processors + [
            structlog.processors.JSONRenderer()
        ]
    else:
        processors = shared_processors + [
            structlog.dev.ConsoleRenderer()
        ]

    structlog.configure(
        processors=processors,
        wrapper_class=structlog.stdlib.BoundLogger,
        context_class=dict,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_structured_logger(name: str) -> structlog.BoundLogger:
    """
    Get a structured logger instance.

    Args:
        name: Logger name (typically __name__)

    Returns:
        Structured logger instance
    """
    return structlog.get_logger(name)


class PredictionLogger:
    """Specialized logger for prediction events with drift monitoring."""

    def __init__(self, logger_name: str = "predictions"):
        """
        Initialize prediction logger.

        Args:
            logger_name: Name for the logger
        """
        self.logger = get_structured_logger(logger_name)
        self._prediction_count = 0

    def log_prediction(
        self,
        prediction: int,
        probability: float,
        inference_time_ms: float,
        features_summary: Optional[dict] = None,
    ) -> None:
        """
        Log a prediction event.

        Args:
            prediction: Binary prediction result
            probability: Fraud probability
            inference_time_ms: Inference time
            features_summary: Optional feature statistics
        """
        self._prediction_count += 1

        self.logger.info(
            "prediction",
            prediction_id=self._prediction_count,
            prediction=prediction,
            probability=round(probability, 6),
            is_fraud=bool(prediction == 1),
            inference_time_ms=round(inference_time_ms, 3),
            features_summary=features_summary,
            timestamp=datetime.utcnow().isoformat(),
        )

    def log_batch_prediction(
        self,
        batch_size: int,
        fraud_count: int,
        inference_time_ms: float,
        probabilities_summary: Optional[dict] = None,
    ) -> None:
        """
        Log a batch prediction event.

        Args:
            batch_size: Number of samples
            fraud_count: Number of fraud detections
            inference_time_ms: Total inference time
            probabilities_summary: Optional probability statistics
        """
        self._prediction_count += batch_size

        self.logger.info(
            "batch_prediction",
            batch_size=batch_size,
            fraud_count=fraud_count,
            fraud_rate=round(fraud_count / batch_size, 4) if batch_size > 0 else 0,
            total_inference_time_ms=round(inference_time_ms, 3),
            avg_time_per_sample_ms=round(inference_time_ms / batch_size, 3)
            if batch_size > 0
            else 0,
            probabilities_summary=probabilities_summary,
            timestamp=datetime.utcnow().isoformat(),
        )

    def log_confidence_distribution(
        self,
        distribution: dict,
        window_size: int,
    ) -> None:
        """
        Log confidence distribution for drift monitoring.

        Args:
            distribution: Distribution statistics
            window_size: Number of samples in window
        """
        self.logger.info(
            "confidence_distribution",
            window_size=window_size,
            distribution=distribution,
            timestamp=datetime.utcnow().isoformat(),
        )


class DriftLogger:
    """Logger for data drift events."""

    def __init__(self, logger_name: str = "drift"):
        """
        Initialize drift logger.

        Args:
            logger_name: Name for the logger
        """
        self.logger = get_structured_logger(logger_name)

    def log_drift_check(
        self,
        drift_detected: bool,
        drift_score: float,
        feature_scores: dict,
        threshold: float,
        method: str,
    ) -> None:
        """
        Log a drift detection event.

        Args:
            drift_detected: Whether drift was detected
            drift_score: Overall drift score
            feature_scores: Per-feature drift scores
            threshold: Detection threshold
            method: Detection method used
        """
        log_func = self.logger.warning if drift_detected else self.logger.info

        log_func(
            "drift_check",
            drift_detected=drift_detected,
            drift_score=round(drift_score, 6),
            feature_scores={k: round(v, 6) for k, v in feature_scores.items()},
            threshold=threshold,
            method=method,
            timestamp=datetime.utcnow().isoformat(),
        )

    def log_drift_alert(
        self,
        drift_score: float,
        affected_features: list,
        severity: str,
    ) -> None:
        """
        Log a drift alert.

        Args:
            drift_score: Drift score
            affected_features: List of affected features
            severity: Alert severity
        """
        self.logger.error(
            "drift_alert",
            severity=severity,
            drift_score=round(drift_score, 6),
            affected_features=affected_features,
            recommended_action="Review model performance and consider retraining",
            timestamp=datetime.utcnow().isoformat(),
        )
