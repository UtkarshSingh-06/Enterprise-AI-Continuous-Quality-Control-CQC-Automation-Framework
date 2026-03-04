"""
Model explainability layer using SHAP and LIME.

Generates explanation reports for predictions and saves as artifacts.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

SHAP_AVAILABLE = False
LIME_AVAILABLE = False

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    pass

try:
    import lime
    import lime.lime_tabular
    LIME_AVAILABLE = True
except ImportError:
    pass


@dataclass
class ExplanationReport:
    """Explanation report for a prediction."""

    prediction: int
    probability: float
    feature_importances: Dict[str, float]
    method: str
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "prediction": self.prediction,
            "probability": self.probability,
            "feature_importances": self.feature_importances,
            "method": self.method,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


class ModelExplainer:
    """
    Explains model predictions using SHAP and/or LIME.

    Saves explanation reports as JSON artifacts.
    """

    def __init__(
        self,
        model: Any,
        feature_names: Optional[List[str]] = None,
        output_dir: str = "reports/explanations",
    ):
        """
        Initialize explainer.

        Args:
            model: Trained model with predict/predict_proba
            feature_names: Feature names for interpretation
            output_dir: Directory for saving reports
        """
        self.model = model
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        n_features = 30  # Fraud detection default
        self.feature_names = feature_names or [f"V{i}" for i in range(1, 29)] + ["Amount", "Time"]
        if len(self.feature_names) < n_features:
            self.feature_names = [f"f{i}" for i in range(n_features)]
        self._explainer = None
        self._background: Optional[np.ndarray] = None

    def _wrap_model(self, X: np.ndarray) -> np.ndarray:
        """Wrap PyTorch model for SHAP."""
        import torch
        if hasattr(self.model, "eval"):
            self.model.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X)
            out = self.model(X_t)
            if hasattr(out, "cpu"):
                return out.cpu().numpy()
            return np.array(out)

    def explain_shap(
        self,
        instance: np.ndarray,
        background: Optional[np.ndarray] = None,
    ) -> Optional[ExplanationReport]:
        """
        Generate SHAP explanation.

        Args:
            instance: Single instance to explain
            background: Background dataset (optional)

        Returns:
            ExplanationReport or None if SHAP not available
        """
        if not SHAP_AVAILABLE:
            logger.warning("SHAP not installed")
            return None

        instance = np.array(instance).reshape(1, -1)

        try:
            if background is None:
                background = np.zeros((1, instance.shape[1]))
            if self._explainer is None:
                self._explainer = shap.KernelExplainer(
                    self._wrap_model,
                    background,
                )
            shap_values = self._explainer.shap_values(instance, nsamples=100)

            if isinstance(shap_values, list):
                shap_values = shap_values[0]
            if len(shap_values.shape) > 1:
                shap_values = shap_values[0]

            importances = {
                (self.feature_names[i] if i < len(self.feature_names) else f"f{i}"): float(v)
                for i, v in enumerate(shap_values)
            }

            pred = self._wrap_model(instance)[0]
            prob = float(pred[0]) if pred.size > 1 else float(pred)

            return ExplanationReport(
                prediction=1 if prob >= 0.5 else 0,
                probability=prob,
                feature_importances=importances,
                method="SHAP",
            )
        except Exception as e:
            logger.error(f"SHAP explanation failed: {e}")
            return None

    def explain_lime(
        self,
        instance: np.ndarray,
        background: Optional[np.ndarray] = None,
    ) -> Optional[ExplanationReport]:
        """
        Generate LIME explanation.

        Args:
            instance: Single instance
            background: Background dataset

        Returns:
            ExplanationReport or None
        """
        if not LIME_AVAILABLE:
            logger.warning("LIME not installed")
            return None

        instance = np.array(instance).flatten()
        if background is None:
            background = np.random.randn(100, len(instance)) * 0.1 + instance

        try:
            explainer = lime.lime_tabular.LimeTabularExplainer(
                background,
                feature_names=self.feature_names[:instance.shape[0]],
                mode="classification",
            )

            def predict_fn(X: np.ndarray) -> np.ndarray:
                return self._wrap_model(X)

            exp = explainer.explain_instance(
                instance,
                predict_fn,
                num_features=min(10, len(instance)),
            )

            importances = dict(exp.as_list())

            # Get prediction from model
            pred_out = self._wrap_model(instance.reshape(1, -1))[0]
            prob = float(pred_out[0]) if pred_out.size > 1 else float(pred_out)

            return ExplanationReport(
                prediction=1 if prob >= 0.5 else 0,
                probability=prob,
                feature_importances=importances,
                method="LIME",
            )
        except Exception as e:
            logger.error(f"LIME explanation failed: {e}")
            return None

    def explain(
        self,
        instance: np.ndarray,
        method: str = "shap",
        save: bool = True,
    ) -> Optional[ExplanationReport]:
        """
        Generate explanation using specified method.

        Args:
            instance: Instance to explain
            method: 'shap' or 'lime'
            save: Whether to save report to disk

        Returns:
            ExplanationReport
        """
        if method.lower() == "shap":
            report = self.explain_shap(instance)
        else:
            report = self.explain_lime(instance)

        if report and save:
            path = self.output_dir / f"explanation_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json"
            with open(path, "w") as f:
                json.dump(report.to_dict(), f, indent=2)
            logger.info(f"Explanation saved to {path}")

        return report
