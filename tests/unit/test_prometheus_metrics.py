"""Unit tests for Prometheus metrics."""

import pytest

from src.monitoring.prometheus_metrics import (
    is_available,
    increment_prediction_total,
    increment_errors_total,
    generate_metrics,
)


def test_metrics_available_or_graceful():
    """Metrics should be available or gracefully degrade."""
    result = is_available()
    assert isinstance(result, bool)


def test_increment_prediction_no_error():
    """Increment should not raise when Prometheus unavailable."""
    increment_prediction_total("fraud")
    increment_prediction_total("legitimate")


def test_increment_errors_no_error():
    """Error increment should not raise."""
    increment_errors_total("test")


def test_generate_metrics_returns_tuple():
    """Generate metrics returns (bytes, content_type)."""
    metrics_bytes, content_type = generate_metrics()
    assert isinstance(metrics_bytes, bytes)
    assert isinstance(content_type, str)
    assert "text" in content_type or "prometheus" in content_type.lower()
