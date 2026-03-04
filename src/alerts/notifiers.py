"""
Alert notifiers for Slack, Email, and Webhooks.

Triggers on: drift, performance regression, API failure rate, CI pipeline failure.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any, Dict, Optional

import urllib.request
import urllib.error

logger = logging.getLogger(__name__)


class BaseNotifier:
    """Base notifier interface."""

    def send(self, title: str, message: str, severity: str, metadata: Optional[Dict] = None) -> bool:
        raise NotImplementedError


class SlackNotifier(BaseNotifier):
    """Send alerts to Slack webhook."""

    def __init__(self, webhook_url: Optional[str] = None):
        self.webhook_url = webhook_url or os.getenv("SLACK_WEBHOOK_URL")

    def send(
        self,
        title: str,
        message: str,
        severity: str = "warning",
        metadata: Optional[Dict] = None,
    ) -> bool:
        if not self.webhook_url:
            logger.warning("Slack webhook URL not configured")
            return False

        color = {"critical": "#ff0000", "error": "#ff6600", "warning": "#ffcc00", "info": "#36a64f"}.get(
            severity, "#808080"
        )
        payload = {
            "attachments": [
                {
                    "color": color,
                    "title": title,
                    "text": message,
                    "footer": "CQC ML Platform",
                    "ts": int(datetime.utcnow().timestamp()),
                    "fields": [{"title": k, "value": str(v), "short": True} for k, v in (metadata or {}).items()],
                }
            ]
        }

        try:
            req = urllib.request.Request(
                self.webhook_url,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status == 200
        except Exception as e:
            logger.error(f"Slack notification failed: {e}")
            return False


class WebhookNotifier(BaseNotifier):
    """Send alerts to generic webhook."""

    def __init__(self, webhook_url: Optional[str] = None):
        self.webhook_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL")

    def send(
        self,
        title: str,
        message: str,
        severity: str = "warning",
        metadata: Optional[Dict] = None,
    ) -> bool:
        if not self.webhook_url:
            return False

        payload = {
            "title": title,
            "message": message,
            "severity": severity,
            "timestamp": datetime.utcnow().isoformat(),
            "metadata": metadata or {},
        }

        try:
            req = urllib.request.Request(
                self.webhook_url,
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status in (200, 201, 202, 204)
        except Exception as e:
            logger.error(f"Webhook notification failed: {e}")
            return False


class AlertDispatcher:
    """Dispatch alerts to configured channels."""

    def __init__(self):
        self._notifiers: list = []
        if os.getenv("SLACK_WEBHOOK_URL"):
            self._notifiers.append(SlackNotifier())
        if os.getenv("ALERT_WEBHOOK_URL"):
            self._notifiers.append(WebhookNotifier())

    def add_notifier(self, notifier: BaseNotifier) -> None:
        self._notifiers.append(notifier)

    def dispatch(
        self,
        title: str,
        message: str,
        severity: str = "warning",
        metadata: Optional[Dict] = None,
    ) -> int:
        """Dispatch to all notifiers. Returns count of successful sends."""
        sent = 0
        for n in self._notifiers:
            if n.send(title, message, severity, metadata):
                sent += 1
        return sent

    def alert_drift(self, drift_score: float, features: list) -> int:
        return self.dispatch(
            "Model Drift Detected",
            f"Data drift score {drift_score:.4f}. Affected features: {features}",
            "critical",
            {"drift_score": drift_score, "features": features},
        )

    def alert_performance_regression(self, metric: str, before: float, after: float) -> int:
        return self.dispatch(
            "Performance Regression",
            f"{metric} dropped from {before:.4f} to {after:.4f}",
            "error",
            {"metric": metric, "before": before, "after": after},
        )

    def alert_api_failure(self, error_rate: float, threshold: float) -> int:
        return self.dispatch(
            "API Failure Rate High",
            f"Error rate {error_rate:.2%} exceeds threshold {threshold:.2%}",
            "critical",
            {"error_rate": error_rate, "threshold": threshold},
        )

    def alert_ci_failure(self, workflow: str, reason: str) -> int:
        return self.dispatch(
            "CI Pipeline Failed",
            f"Workflow {workflow} failed: {reason}",
            "error",
            {"workflow": workflow},
        )
