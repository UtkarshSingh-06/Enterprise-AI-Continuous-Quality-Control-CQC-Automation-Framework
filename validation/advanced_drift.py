"""
Advanced drift detection with PSI, KL Divergence, Wasserstein distance.

Generates automated drift reports (HTML/JSON) and integrates with monitoring.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


@dataclass
class FeatureDriftResult:
    """Drift result for a single feature."""

    feature_name: str
    psi: float
    kl_divergence: float
    wasserstein: float
    psi_drift: bool
    kl_drift: bool
    wasserstein_drift: bool


@dataclass
class AdvancedDriftReport:
    """Comprehensive drift report with multiple metrics."""

    timestamp: str
    overall_psi: float
    overall_kl: float
    overall_wasserstein: float
    drift_detected: bool
    feature_results: List[FeatureDriftResult] = field(default_factory=list)
    drifted_features: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "timestamp": self.timestamp,
            "overall_psi": self.overall_psi,
            "overall_kl": self.overall_kl,
            "overall_wasserstein": self.overall_wasserstein,
            "drift_detected": self.drift_detected,
            "drifted_features": self.drifted_features,
            "feature_results": [
                {
                    "feature_name": r.feature_name,
                    "psi": r.psi,
                    "kl_divergence": r.kl_divergence,
                    "wasserstein": r.wasserstein,
                    "psi_drift": r.psi_drift,
                    "kl_drift": r.kl_drift,
                    "wasserstein_drift": r.wasserstein_drift,
                }
                for r in self.feature_results
            ],
            "metadata": self.metadata,
        }


class AdvancedDriftDetector:
    """
    Advanced drift detection with PSI, KL, Wasserstein.

    Generates HTML and JSON reports for monitoring dashboards.
    """

    def __init__(
        self,
        psi_threshold: float = 0.2,
        kl_threshold: float = 0.1,
        wasserstein_percentile: float = 95,
        n_bins: int = 10,
    ):
        """
        Initialize detector.

        Args:
            psi_threshold: PSI threshold for drift
            kl_threshold: KL divergence threshold
            wasserstein_percentile: Percentile of reference for Wasserstein threshold
            n_bins: Bins for histogram-based metrics
        """
        self.psi_threshold = psi_threshold
        self.kl_threshold = kl_threshold
        self.wasserstein_percentile = wasserstein_percentile
        self.n_bins = n_bins
        self._reference_data: Optional[np.ndarray] = None
        self._reference_stats: Dict[int, Dict] = {}
        self._feature_names: Optional[List[str]] = None

    def fit(
        self,
        reference_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> "AdvancedDriftDetector":
        """Fit on reference (training) data."""
        if len(reference_data.shape) == 1:
            reference_data = reference_data.reshape(-1, 1)

        self._reference_data = reference_data
        n_features = reference_data.shape[1]
        self._feature_names = feature_names or [f"feature_{i}" for i in range(n_features)]

        for i in range(n_features):
            col = reference_data[:, i]
            hist, bins = np.histogram(col, bins=self.n_bins)
            hist = hist / len(col)
            hist = np.clip(hist, 1e-10, 1)
            w_ref = np.percentile(np.abs(col - np.median(col)), self.wasserstein_percentile)
            self._reference_stats[i] = {
                "hist": hist,
                "bins": bins,
                "wasserstein_ref": float(w_ref) if w_ref > 0 else 1e-6,
            }

        return self

    def detect(
        self,
        current_data: np.ndarray,
        feature_names: Optional[List[str]] = None,
    ) -> AdvancedDriftReport:
        """Detect drift in current data."""
        if self._reference_data is None:
            raise ValueError("Call fit() first")

        if len(current_data.shape) == 1:
            current_data = current_data.reshape(-1, 1)

        names = feature_names or self._feature_names or []
        psi_scores = []
        kl_scores = []
        wasserstein_scores = []
        feature_results = []
        drifted = []

        for i in range(current_data.shape[1]):
            col = current_data[:, i]
            ref = self._reference_stats.get(i, {})
            hist_ref = ref.get("hist")
            bins = ref.get("bins")
            w_ref = ref.get("wasserstein_ref", 1e-6)

            if hist_ref is None or bins is None:
                continue

            curr_hist, _ = np.histogram(col, bins=bins)
            curr_hist = curr_hist / len(col)
            curr_hist = np.clip(curr_hist, 1e-10, 1)

            psi = float(np.sum((curr_hist - hist_ref) * np.log(curr_hist / hist_ref)))
            kl = float(stats.entropy(hist_ref, curr_hist))
            w_dist = float(stats.wasserstein_distance(
                self._reference_data[:, i], col
            ))

            psi_drift = psi > self.psi_threshold
            kl_drift = kl > self.kl_threshold
            wasserstein_drift = w_dist > w_ref * 1.5

            psi_scores.append(psi)
            kl_scores.append(kl)
            wasserstein_scores.append(w_dist)

            name = names[i] if i < len(names) else f"feature_{i}"
            res = FeatureDriftResult(
                feature_name=name,
                psi=psi,
                kl_divergence=kl,
                wasserstein=w_dist,
                psi_drift=psi_drift,
                kl_drift=kl_drift,
                wasserstein_drift=wasserstein_drift,
            )
            feature_results.append(res)

            if psi_drift or kl_drift or wasserstein_drift:
                drifted.append(name)

        report = AdvancedDriftReport(
            timestamp=datetime.utcnow().isoformat(),
            overall_psi=float(np.mean(psi_scores)) if psi_scores else 0,
            overall_kl=float(np.mean(kl_scores)) if kl_scores else 0,
            overall_wasserstein=float(np.mean(wasserstein_scores)) if wasserstein_scores else 0,
            drift_detected=len(drifted) > 0,
            feature_results=feature_results,
            drifted_features=drifted,
        )

        return report

    def save_report(
        self,
        report: AdvancedDriftReport,
        output_dir: str = "reports/drift",
        formats: Optional[List[str]] = None,
    ) -> List[Path]:
        """
        Save drift report in specified formats.

        Args:
            report: Drift report
            output_dir: Output directory
            formats: List of 'json', 'html'

        Returns:
            List of saved file paths
        """
        formats = formats or ["json", "html"]
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        saved = []

        if "json" in formats:
            json_path = output_path / f"drift_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
            with open(json_path, "w") as f:
                json.dump(report.to_dict(), f, indent=2)
            saved.append(json_path)

        if "html" in formats:
            html_path = output_path / f"drift_report_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.html"
            html_content = self._generate_html(report)
            with open(html_path, "w") as f:
                f.write(html_content)
            saved.append(html_path)

        return saved

    def _generate_html(self, report: AdvancedDriftReport) -> str:
        """Generate HTML report."""
        status = "DRIFT DETECTED" if report.drift_detected else "No significant drift"
        status_class = "error" if report.drift_detected else "success"

        rows = ""
        for r in report.feature_results:
            rows += f"""
            <tr>
                <td>{r.feature_name}</td>
                <td>{r.psi:.4f}</td>
                <td>{r.kl_divergence:.4f}</td>
                <td>{r.wasserstein:.4f}</td>
                <td class="{'drift' if r.psi_drift else ''}">{'Yes' if r.psi_drift else 'No'}</td>
                <td class="{'drift' if r.kl_drift else ''}">{'Yes' if r.kl_drift else 'No'}</td>
                <td class="{'drift' if r.wasserstein_drift else ''}">{'Yes' if r.wasserstein_drift else 'No'}</td>
            </tr>"""

        return f"""<!DOCTYPE html>
<html>
<head><title>Drift Report</title>
<style>
body {{ font-family: Arial; margin: 20px; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ddd; padding: 8px; }}
th {{ background: #333; color: white; }}
.drift {{ color: red; font-weight: bold; }}
.success {{ color: green; }}
.error {{ color: red; }}
.summary {{ padding: 15px; margin: 10px 0; border-radius: 5px; }}
</style>
</head>
<body>
<h1>CQC Drift Detection Report</h1>
<p>Generated: {report.timestamp}</p>
<div class="summary {status_class}">
    <h2>Status: {status}</h2>
    <p>Overall PSI: {report.overall_psi:.4f} | KL: {report.overall_kl:.4f} | Wasserstein: {report.overall_wasserstein:.4f}</p>
    <p>Drifted features: {', '.join(report.drifted_features) or 'None'}</p>
</div>
<table>
    <tr>
        <th>Feature</th><th>PSI</th><th>KL Divergence</th><th>Wasserstein</th>
        <th>PSI Drift</th><th>KL Drift</th><th>Wasserstein Drift</th>
    </tr>
    {rows}
</table>
</body>
</html>"""
