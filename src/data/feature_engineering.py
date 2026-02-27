"""
Feature engineering module for fraud detection.

Provides additional feature transformations and engineering capabilities
to enhance model performance.
"""

import logging
from typing import List, Optional, Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Handles feature engineering operations for the fraud detection pipeline."""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the feature engineer.

        Args:
            config: Optional configuration dictionary
        """
        self.config = config or {}
        self._fitted = False
        self._feature_stats: Dict[str, Dict[str, float]] = {}

    @property
    def is_fitted(self) -> bool:
        """Check if the feature engineer has been fitted."""
        return self._fitted

    def fit(self, X: pd.DataFrame) -> "FeatureEngineer":
        """
        Fit the feature engineer on training data.

        Args:
            X: Training features DataFrame

        Returns:
            Self for method chaining
        """
        for col in X.columns:
            self._feature_stats[col] = {
                "mean": float(X[col].mean()),
                "std": float(X[col].std()),
                "min": float(X[col].min()),
                "max": float(X[col].max()),
            }

        self._fitted = True
        logger.info(f"Feature engineer fitted on {len(X.columns)} features")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature engineering transformations.

        Args:
            X: Features DataFrame

        Returns:
            Transformed DataFrame
        """
        if not self._fitted:
            raise ValueError("FeatureEngineer not fitted. Call fit() first.")

        X_transformed = X.copy()

        X_transformed = self._add_interaction_features(X_transformed)
        X_transformed = self._add_statistical_features(X_transformed)
        X_transformed = self._clip_outliers(X_transformed)

        logger.info(f"Transformed features: {len(X.columns)} -> {len(X_transformed.columns)}")
        return X_transformed

    def fit_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Fit and transform in one step.

        Args:
            X: Features DataFrame

        Returns:
            Transformed DataFrame
        """
        return self.fit(X).transform(X)

    def _add_interaction_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add interaction features between important variables.

        Args:
            X: Features DataFrame

        Returns:
            DataFrame with interaction features
        """
        if "Amount" in X.columns:
            if "V1" in X.columns:
                X["Amount_V1_interaction"] = X["Amount"] * X["V1"]
            if "V2" in X.columns:
                X["Amount_V2_interaction"] = X["Amount"] * X["V2"]

        if "V1" in X.columns and "V2" in X.columns:
            X["V1_V2_ratio"] = X["V1"] / (X["V2"] + 1e-8)

        return X

    def _add_statistical_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Add statistical aggregation features.

        Args:
            X: Features DataFrame

        Returns:
            DataFrame with statistical features
        """
        v_columns = [col for col in X.columns if col.startswith("V") and col[1:].isdigit()]

        if len(v_columns) >= 5:
            v_data = X[v_columns]
            X["V_mean"] = v_data.mean(axis=1)
            X["V_std"] = v_data.std(axis=1)
            X["V_min"] = v_data.min(axis=1)
            X["V_max"] = v_data.max(axis=1)
            X["V_range"] = X["V_max"] - X["V_min"]

        return X

    def _clip_outliers(
        self, X: pd.DataFrame, n_std: float = 5.0
    ) -> pd.DataFrame:
        """
        Clip extreme outliers based on standard deviation.

        Args:
            X: Features DataFrame
            n_std: Number of standard deviations for clipping threshold

        Returns:
            DataFrame with clipped outliers
        """
        for col in X.columns:
            if col in self._feature_stats:
                mean = self._feature_stats[col]["mean"]
                std = self._feature_stats[col]["std"]
                lower = mean - n_std * std
                upper = mean + n_std * std
                X[col] = X[col].clip(lower=lower, upper=upper)

        return X

    def validate_features(
        self, X: pd.DataFrame, required_features: List[str]
    ) -> Dict[str, Any]:
        """
        Validate that all required features are present and valid.

        Args:
            X: Features DataFrame
            required_features: List of required feature names

        Returns:
            Validation result dictionary
        """
        result = {
            "valid": True,
            "missing_features": [],
            "invalid_features": [],
            "warnings": [],
        }

        for feature in required_features:
            if feature not in X.columns:
                result["valid"] = False
                result["missing_features"].append(feature)

        for col in X.columns:
            if X[col].isna().any():
                result["invalid_features"].append(f"{col}: contains NaN values")
                result["valid"] = False

            if np.isinf(X[col]).any():
                result["invalid_features"].append(f"{col}: contains infinite values")
                result["valid"] = False

        if not result["valid"]:
            logger.warning(f"Feature validation failed: {result}")
        else:
            logger.info("Feature validation passed")

        return result

    def get_feature_importance_proxy(self, X: pd.DataFrame) -> Dict[str, float]:
        """
        Calculate a proxy for feature importance based on variance.

        Args:
            X: Features DataFrame

        Returns:
            Dictionary of feature names to importance scores
        """
        variances = X.var()
        total_variance = variances.sum()

        if total_variance == 0:
            return {col: 1.0 / len(X.columns) for col in X.columns}

        importance = (variances / total_variance).to_dict()
        return {k: float(v) for k, v in importance.items()}
