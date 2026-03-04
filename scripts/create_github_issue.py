"""
Automatically create GitHub issues on model regression or pipeline failure.

Used by CI/CD to report failures with metrics comparison and recommended actions.
"""

import json
import logging
import os
import sys
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


def create_issue(
    title: str,
    body: str,
    repo: Optional[str] = None,
    token: Optional[str] = None,
    labels: Optional[list] = None,
) -> Optional[str]:
    """
    Create a GitHub issue via API.

    Returns:
        Issue URL or None
    """
    token = token or os.getenv("GITHUB_TOKEN")
    repo = repo or os.getenv("GITHUB_REPOSITORY")

    if not token or not repo:
        logger.warning("GITHUB_TOKEN and GITHUB_REPOSITORY required")
        return None

    url = f"https://api.github.com/repos/{repo}/issues"
    headers = {
        "Authorization": f"token {token}",
        "Accept": "application/vnd.github.v3+json",
        "Content-Type": "application/json",
    }
    payload = {
        "title": title,
        "body": body,
        "labels": labels or ["automated", "ml-reliability"],
    }

    try:
        import urllib.request
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode())
            return data.get("html_url")
    except Exception as e:
        logger.error(f"Failed to create GitHub issue: {e}")
        return None


def format_regression_issue(
    failure_reason: str,
    metrics_before: Dict[str, float],
    metrics_after: Dict[str, float],
    recommended_actions: list,
) -> str:
    """Format issue body for model regression."""
    before_table = "\n".join(f"| {k} | {v:.4f} |" for k, v in metrics_before.items())
    after_table = "\n".join(f"| {k} | {v:.4f} |" for k, v in metrics_after.items())
    actions_list = "\n".join(f"- {a}" for a in recommended_actions)

    return f"""## Model Regression Detected

### Failure Reason
{failure_reason}

### Metrics Comparison

| Metric | Before |
{before_table}

| Metric | After |
{after_table}

### Recommended Actions
{actions_list}

---
*This issue was automatically created by the CQC ML Platform.*"""


def format_pipeline_failure_issue(
    workflow: str,
    job: str,
    error_message: str,
    recommended_actions: list,
) -> str:
    """Format issue body for CI pipeline failure."""
    actions_list = "\n".join(f"- {a}" for a in recommended_actions)
    return f"""## CI Pipeline Failure

### Workflow
{workflow}

### Failed Job
{job}

### Error
```
{error_message}
```

### Recommended Actions
{actions_list}

---
*This issue was automatically created by the CQC ML Platform.*"""


def main():
    """CLI entry point for issue creation."""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--type", choices=["regression", "pipeline"], required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--reason", default="")
    parser.add_argument("--metrics-before", type=str, default="{}")
    parser.add_argument("--metrics-after", type=str, default="{}")
    parser.add_argument("--workflow", default="")
    parser.add_argument("--job", default="")
    parser.add_argument("--error", default="")
    args = parser.parse_args()

    if args.type == "regression":
        body = format_regression_issue(
            args.reason,
            json.loads(args.metrics_before),
            json.loads(args.metrics_after),
            [
                "Review model training data for drift",
                "Check for data pipeline issues",
                "Consider retraining with recent data",
            ],
        )
    else:
        body = format_pipeline_failure_issue(
            args.workflow,
            args.job,
            args.error,
            [
                "Check the failed job logs in GitHub Actions",
                "Verify dependencies and environment",
                "Re-run the workflow after fixes",
            ],
        )

    url = create_issue(args.title, body)
    if url:
        print(f"Created issue: {url}")
        sys.exit(0)
    sys.exit(1)


if __name__ == "__main__":
    main()
