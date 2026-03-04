"""
Security and input validation for ML API.

Includes malformed input detection, adversarial input detection,
rate limiting, and request size validation.
"""

import hashlib
import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Try optional rate limiting
try:
    from limits import parse, storage
    from limits.strategies import MovingWindowRateLimiter
    LIMITS_AVAILABLE = True
except ImportError:
    LIMITS_AVAILABLE = False


@dataclass
class SecurityCheckResult:
    """Result of a security check."""

    passed: bool
    check_name: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)
    suspicious: bool = False


class InputValidator:
    """
    Security-focused input validation.

    Detects malformed, adversarial, and anomalous inputs.
    """

    def __init__(
        self,
        max_feature_value: float = 1e6,
        max_request_size_bytes: int = 1024 * 1024,  # 1MB
        nan_check: bool = True,
        inf_check: bool = True,
        outlier_sigma: float = 10.0,
    ):
        self.max_feature_value = max_feature_value
        self.max_request_size_bytes = max_request_size_bytes
        self.nan_check = nan_check
        self.inf_check = inf_check
        self.outlier_sigma = outlier_sigma
        self._reference_stats: Optional[Dict[str, Tuple[float, float]]] = None

    def set_reference_stats(self, means: Dict[str, float], stds: Dict[str, float]) -> None:
        """Set reference statistics for outlier detection."""
        self._reference_stats = {k: (means[k], stds[k]) for k in means if k in stds}

    def validate(
        self,
        features: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> List[SecurityCheckResult]:
        """
        Run all security checks on input features.

        Returns list of check results.
        """
        results = []

        # Shape check
        if features.size == 0:
            results.append(SecurityCheckResult(
                passed=False,
                check_name="shape",
                message="Empty input",
                suspicious=True,
            ))
            return results

        flat = np.asarray(features).flatten()

        # NaN check
        if self.nan_check and np.any(np.isnan(flat)):
            results.append(SecurityCheckResult(
                passed=False,
                check_name="nan",
                message="NaN values detected",
                details={"count": int(np.sum(np.isnan(flat)))},
                suspicious=True,
            ))

        # Inf check
        if self.inf_check and np.any(np.isinf(flat)):
            results.append(SecurityCheckResult(
                passed=False,
                check_name="inf",
                message="Infinite values detected",
                suspicious=True,
            ))

        # Range check
        if np.any(np.abs(flat) > self.max_feature_value):
            results.append(SecurityCheckResult(
                passed=False,
                check_name="range",
                message=f"Values exceed max {self.max_feature_value}",
                suspicious=True,
            ))

        # Potential adversarial: extreme values
        if self._reference_stats and feature_names:
            for i, name in enumerate(feature_names):
                if i >= len(flat):
                    break
                if name in self._reference_stats:
                    mean, std = self._reference_stats[name]
                    val = flat[i]
                    if std > 0 and abs(val - mean) > self.outlier_sigma * std:
                        results.append(SecurityCheckResult(
                            passed=True,  # Don't block, but flag
                            check_name="outlier",
                            message=f"Extreme value in {name}",
                            details={"value": float(val), "mean": mean, "std": std},
                            suspicious=True,
                        ))

        if not results:
            results.append(SecurityCheckResult(
                passed=True,
                check_name="all",
                message="All checks passed",
            ))

        return results

    def is_safe(self, features: np.ndarray) -> Tuple[bool, List[str]]:
        """
        Quick check if input is safe.

        Returns (is_safe, list of failure reasons).
        """
        results = self.validate(features)
        failures = [r.message for r in results if not r.passed]
        return len(failures) == 0, failures


class RateLimiter:
    """
    Simple in-memory rate limiter.

    Falls back to basic implementation if limits package not available.
    """

    def __init__(
        self,
        requests_per_minute: int = 60,
        requests_per_hour: int = 1000,
    ):
        self.rpm = requests_per_minute
        self.rph = requests_per_hour
        self._minute_counts: Dict[str, List[datetime]] = defaultdict(list)
        self._hour_counts: Dict[str, List[datetime]] = defaultdict(list)
        self._lock = __import__("threading").Lock()

    def is_allowed(self, client_id: str) -> bool:
        """Check if request is allowed for client."""
        now = datetime.utcnow()
        with self._lock:
            # Prune old entries
            cutoff_min = now - timedelta(minutes=1)
            cutoff_hour = now - timedelta(hours=1)
            self._minute_counts[client_id] = [
                t for t in self._minute_counts[client_id] if t > cutoff_min
            ]
            self._hour_counts[client_id] = [
                t for t in self._hour_counts[client_id] if t > cutoff_hour
            ]

            if len(self._minute_counts[client_id]) >= self.rpm:
                return False
            if len(self._hour_counts[client_id]) >= self.rph:
                return False

            self._minute_counts[client_id].append(now)
            self._hour_counts[client_id].append(now)
            return True


def get_client_id(request: Any) -> str:
    """Extract client identifier from request."""
    forwarded = getattr(request, "headers", {})
    if hasattr(forwarded, "get"):
        xff = forwarded.get("x-forwarded-for") or forwarded.get("X-Forwarded-For")
        if xff:
            return xff.split(",")[0].strip()
        remote = getattr(request, "client", None)
        if remote:
            return str(remote.host) if hasattr(remote, "host") else str(remote)
    return "unknown"
