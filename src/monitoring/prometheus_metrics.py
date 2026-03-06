"""
Prometheus metrics for ML system monitoring.

Exposes metrics for model accuracy, prediction distribution,
drift, API latency, error rates, and system health.
"""

import logging
from typing import Optional

try:
    from prometheus_client import (
        Counter,
        Histogram,
        Gauge,
        Summary,
        generate_latest,
        CONTENT_TYPE_LATEST,
        REGISTRY,
    )
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

logger = logging.getLogger(__name__)

# Lazy init - create metrics on first use
_metrics: dict = {}


def _get_counter(name: str, description: str, labels: list = None) -> "Counter":
    """Get or create a Counter metric."""
    if not PROMETHEUS_AVAILABLE:
        return None
    key = f"counter_{name}"
    if key not in _metrics:
        _metrics[key] = Counter(
            f"cqc_{name}",
            description,
            labelnames=labels or [],
        )
    return _metrics[key]


def _get_histogram(name: str, description: str, buckets: list = None) -> "Histogram":
    """Get or create a Histogram metric."""
    if not PROMETHEUS_AVAILABLE:
        return None
    key = f"histogram_{name}"
    if key not in _metrics:
        _metrics[key] = Histogram(
            f"cqc_{name}",
            description,
            buckets=buckets or (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
        )
    return _metrics[key]


def _get_gauge(name: str, description: str, labels: list = None) -> "Gauge":
    """Get or create a Gauge metric."""
    if not PROMETHEUS_AVAILABLE:
        return None
    key = f"gauge_{name}"
    if key not in _metrics:
        _metrics[key] = Gauge(
            f"cqc_{name}",
            description,
            labelnames=labels or [],
        )
    return _metrics[key]


def increment_prediction_total(label: str = "legitimate") -> None:
    """Increment prediction counter by class."""
    c = _get_counter("predictions_total", "Total predictions", ["prediction_class"])
    if c:
        c.labels(prediction_class=label).inc()


def observe_inference_latency(latency_seconds: float) -> None:
    """Record inference latency."""
    h = _get_histogram("inference_latency_seconds", "Inference latency in seconds")
    if h:
        h.observe(latency_seconds)


def observe_request_latency(path: str, method: str, latency_seconds: float) -> None:
    """Record API request latency."""
    if not PROMETHEUS_AVAILABLE:
        return
    key = "request_latency_seconds"
    if key not in _metrics:
        _metrics[key] = Histogram(
            "cqc_request_latency_seconds",
            "API request latency",
            ["method", "path"],
            buckets=(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
        )
    _metrics[key].labels(method=method, path=path).observe(latency_seconds)


def increment_errors_total(error_type: str = "unknown") -> None:
    """Increment error counter."""
    c = _get_counter("errors_total", "Total errors", ["type"])
    if c:
        c.labels(type=error_type).inc()


def set_drift_score(score: float) -> None:
    """Set current drift score gauge."""
    g = _get_gauge("drift_score", "Current data drift score")
    if g:
        g.set(score)


def set_model_accuracy(accuracy: float) -> None:
    """Set model accuracy gauge."""
    g = _get_gauge("model_accuracy", "Model accuracy")
    if g:
        g.set(accuracy)


def set_prediction_confidence(confidence: float) -> None:
    """Observe prediction confidence (use histogram for distribution)."""
    if not PROMETHEUS_AVAILABLE:
        return
    key = "prediction_confidence"
    if key not in _metrics:
        _metrics[key] = Histogram(
            "cqc_prediction_confidence",
            "Prediction confidence distribution",
            buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
        )
    _metrics[key].observe(confidence)


def set_health_status(healthy: int) -> None:
    """Set system health status (1=healthy, 0=unhealthy)."""
    g = _get_gauge("health_status", "Service health (1=healthy, 0=unhealthy)")
    if g:
        g.set(healthy)


def set_active_requests(value: int) -> None:
    """Set number of active requests."""
    g = _get_gauge("active_requests", "Number of in-flight requests")
    if g:
        g.set(value)


def generate_metrics() -> tuple:
    """
    Generate Prometheus exposition format.

    Returns:
        Tuple of (metrics_bytes, content_type)
    """
    if not PROMETHEUS_AVAILABLE:
        return b"# Prometheus client not installed\n", "text/plain"
    return generate_latest(REGISTRY), CONTENT_TYPE_LATEST


def is_available() -> bool:
    """Check if Prometheus client is available."""
    return PROMETHEUS_AVAILABLE
