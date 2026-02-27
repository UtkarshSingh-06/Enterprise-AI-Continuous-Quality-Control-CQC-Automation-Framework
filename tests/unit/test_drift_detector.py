"""
Unit tests for drift detection module.

Tests cover:
- PSI calculation
- KL divergence calculation
- Drift detection
- Real-time monitoring
"""

import numpy as np
import pytest

from validation.drift_detector import DriftDetector, DriftReport, RealTimeDriftMonitor


class TestDriftDetector:
    """Test suite for DriftDetector class."""

    def test_initialization_psi(self):
        """Test initialization with PSI method."""
        detector = DriftDetector(method="psi", psi_threshold=0.2)

        assert detector.method == "psi"
        assert detector.psi_threshold == 0.2
        assert not detector.is_fitted

    def test_initialization_kl(self):
        """Test initialization with KL divergence method."""
        detector = DriftDetector(method="kl_divergence", kl_threshold=0.1)

        assert detector.method == "kl_divergence"
        assert detector.kl_threshold == 0.1

    def test_initialization_invalid_method(self):
        """Test initialization with invalid method raises error."""
        with pytest.raises(ValueError, match="Unknown method"):
            DriftDetector(method="invalid")

    def test_fit(self, sample_features):
        """Test fitting drift detector."""
        detector = DriftDetector()
        feature_names = [f"V{i}" for i in range(sample_features.shape[1])]

        detector.fit(sample_features, feature_names)

        assert detector.is_fitted
        assert len(detector._reference_distributions) == sample_features.shape[1]

    def test_fit_auto_feature_names(self, sample_features):
        """Test fit with automatic feature names."""
        detector = DriftDetector()

        detector.fit(sample_features)

        assert detector.is_fitted
        assert f"feature_0" in detector._reference_distributions

    def test_detect_not_fitted(self, sample_features):
        """Test detect fails when not fitted."""
        detector = DriftDetector()

        with pytest.raises(ValueError, match="not fitted"):
            detector.detect(sample_features)

    def test_detect_no_drift(self, sample_features):
        """Test detection with similar data (no drift)."""
        detector = DriftDetector(psi_threshold=0.2)

        detector.fit(sample_features)
        report = detector.detect(sample_features)

        assert not report.drift_detected
        assert report.overall_score < 0.2

    def test_detect_with_drift(self):
        """Test detection with shifted data (drift)."""
        np.random.seed(42)
        reference = np.random.normal(0, 1, (1000, 5))
        current = np.random.normal(2, 1, (1000, 5))

        detector = DriftDetector(psi_threshold=0.2)
        detector.fit(reference)

        report = detector.detect(current)

        assert report.drift_detected
        assert len(report.drifted_features) > 0

    def test_psi_calculation(self):
        """Test PSI calculation directly."""
        reference = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
        current = np.array([0.1, 0.2, 0.3, 0.2, 0.2])

        detector = DriftDetector()
        psi = detector._calculate_psi(reference, current)

        assert psi == pytest.approx(0, abs=0.001)

    def test_psi_detects_shift(self):
        """Test PSI detects distribution shift."""
        reference = np.array([0.1, 0.2, 0.3, 0.3, 0.1])
        current = np.array([0.3, 0.3, 0.2, 0.1, 0.1])

        detector = DriftDetector()
        psi = detector._calculate_psi(reference, current)

        assert psi > 0

    def test_kl_divergence_calculation(self):
        """Test KL divergence calculation."""
        reference = np.array([0.25, 0.25, 0.25, 0.25])
        current = np.array([0.25, 0.25, 0.25, 0.25])

        detector = DriftDetector(method="kl_divergence")
        kl = detector._calculate_kl_divergence(reference, current)

        assert kl == pytest.approx(0, abs=0.001)

    def test_report_structure(self, sample_features):
        """Test drift report structure."""
        detector = DriftDetector()
        detector.fit(sample_features)

        report = detector.detect(sample_features)

        assert isinstance(report, DriftReport)
        assert "drift_detected" in report.to_dict()
        assert "overall_score" in report.to_dict()
        assert "feature_results" in report.to_dict()

    def test_feature_names_in_report(self, sample_features):
        """Test feature names are in report."""
        feature_names = [f"V{i}" for i in range(sample_features.shape[1])]
        detector = DriftDetector()

        detector.fit(sample_features, feature_names)
        report = detector.detect(sample_features)

        for result in report.feature_results:
            assert result.feature_name in feature_names

    def test_single_feature(self):
        """Test drift detection with single feature."""
        reference = np.random.normal(0, 1, 100)
        current = np.random.normal(0, 1, 100)

        detector = DriftDetector()
        detector.fit(reference)

        report = detector.detect(current)

        assert len(report.feature_results) == 1

    def test_monitor_batch_no_callback(self, sample_features):
        """Test batch monitoring without callback."""
        detector = DriftDetector()
        detector.fit(sample_features)

        report = detector.monitor_batch(sample_features)

        assert isinstance(report, DriftReport)

    def test_monitor_batch_with_callback(self, sample_features):
        """Test batch monitoring with callback."""
        alerts = []

        def alert_callback(report):
            alerts.append(report)

        detector = DriftDetector(psi_threshold=0.0001)
        detector.fit(sample_features)

        shifted_data = sample_features + 5
        detector.monitor_batch(shifted_data, alert_callback=alert_callback)

        assert len(alerts) > 0

    def test_feature_importance_for_drift(self, sample_features):
        """Test feature importance calculation."""
        feature_names = [f"V{i}" for i in range(sample_features.shape[1])]
        detector = DriftDetector()

        detector.fit(sample_features, feature_names)
        importance = detector.get_feature_importance_for_drift()

        assert len(importance) == sample_features.shape[1]


class TestRealTimeDriftMonitor:
    """Test suite for RealTimeDriftMonitor class."""

    def test_initialization(self, sample_features):
        """Test monitor initialization."""
        detector = DriftDetector()
        detector.fit(sample_features)

        monitor = RealTimeDriftMonitor(detector, window_size=100, check_interval=10)

        assert monitor.window_size == 100
        assert monitor.check_interval == 10

    def test_add_sample(self, sample_features):
        """Test adding samples to monitor."""
        detector = DriftDetector()
        detector.fit(sample_features)

        monitor = RealTimeDriftMonitor(detector, window_size=100, check_interval=10)

        for i in range(5):
            result = monitor.add_sample(sample_features[i])

        status = monitor.get_status()
        assert status["samples_processed"] == 5

    def test_check_triggers_at_interval(self, sample_features):
        """Test drift check triggers at specified interval."""
        detector = DriftDetector()
        detector.fit(sample_features)

        monitor = RealTimeDriftMonitor(detector, window_size=100, check_interval=10)

        reports = []
        for i in range(15):
            result = monitor.add_sample(sample_features[i % len(sample_features)])
            if result is not None:
                reports.append(result)

        assert len(reports) == 1

    def test_buffer_size_limited(self, sample_features):
        """Test buffer doesn't exceed window size."""
        detector = DriftDetector()
        detector.fit(sample_features)

        monitor = RealTimeDriftMonitor(detector, window_size=50, check_interval=100)

        for i in range(100):
            monitor.add_sample(sample_features[i % len(sample_features)])

        assert len(monitor._buffer) <= 50

    def test_get_status(self, sample_features):
        """Test status reporting."""
        detector = DriftDetector()
        detector.fit(sample_features)

        monitor = RealTimeDriftMonitor(detector, window_size=100, check_interval=10)

        status = monitor.get_status()

        assert "samples_processed" in status
        assert "buffer_size" in status
        assert "window_size" in status

    def test_check_drift_manually(self, sample_features):
        """Test manual drift check."""
        detector = DriftDetector()
        detector.fit(sample_features)

        monitor = RealTimeDriftMonitor(detector, window_size=100, check_interval=1000)

        for i in range(20):
            monitor.add_sample(sample_features[i])

        report = monitor.check_drift()

        assert isinstance(report, DriftReport)
