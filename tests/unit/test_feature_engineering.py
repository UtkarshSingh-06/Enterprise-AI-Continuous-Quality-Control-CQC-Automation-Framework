"""
Unit tests for feature engineering module.

Tests cover:
- Feature transformations
- Interaction features
- Statistical features
- Outlier handling
- Feature validation
"""

import numpy as np
import pandas as pd
import pytest

from src.data.feature_engineering import FeatureEngineer


class TestFeatureEngineer:
    """Test suite for FeatureEngineer class."""

    def test_initialization(self):
        """Test feature engineer initialization."""
        engineer = FeatureEngineer()

        assert not engineer.is_fitted
        assert engineer.config == {}

    def test_initialization_with_config(self):
        """Test initialization with custom config."""
        config = {"option1": True, "option2": 0.5}
        engineer = FeatureEngineer(config=config)

        assert engineer.config == config

    def test_fit(self, sample_dataframe):
        """Test fitting feature engineer."""
        engineer = FeatureEngineer()
        X, _ = sample_dataframe.drop(columns=["Class"]), sample_dataframe["Class"]

        result = engineer.fit(X)

        assert engineer.is_fitted
        assert result is engineer

    def test_transform_not_fitted(self, sample_dataframe):
        """Test transform fails when not fitted."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])

        with pytest.raises(ValueError, match="not fitted"):
            engineer.transform(X)

    def test_fit_transform(self, sample_dataframe):
        """Test fit_transform method."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])

        X_transformed = engineer.fit_transform(X)

        assert engineer.is_fitted
        assert len(X_transformed) == len(X)

    def test_interaction_features_created(self, sample_dataframe):
        """Test that interaction features are created."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])

        X_transformed = engineer.fit_transform(X)

        assert "Amount_V1_interaction" in X_transformed.columns
        assert "Amount_V2_interaction" in X_transformed.columns

    def test_statistical_features_created(self, sample_dataframe):
        """Test that statistical features are created."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])

        X_transformed = engineer.fit_transform(X)

        assert "V_mean" in X_transformed.columns
        assert "V_std" in X_transformed.columns
        assert "V_min" in X_transformed.columns
        assert "V_max" in X_transformed.columns
        assert "V_range" in X_transformed.columns

    def test_v_ratio_feature(self, sample_dataframe):
        """Test V1/V2 ratio feature creation."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])

        X_transformed = engineer.fit_transform(X)

        assert "V1_V2_ratio" in X_transformed.columns
        assert not np.isinf(X_transformed["V1_V2_ratio"]).any()

    def test_feature_count_increases(self, sample_dataframe):
        """Test that transformation adds features."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])
        original_cols = len(X.columns)

        X_transformed = engineer.fit_transform(X)

        assert len(X_transformed.columns) > original_cols

    def test_outlier_clipping(self):
        """Test that extreme outliers are clipped."""
        data = pd.DataFrame({
            "V1": [0, 0, 0, 0, 100],
            "V2": [0, 0, 0, 0, -100],
        })

        engineer = FeatureEngineer()
        X_transformed = engineer.fit_transform(data)

        assert X_transformed["V1"].max() < 100
        assert X_transformed["V2"].min() > -100

    def test_validate_features_success(self, sample_dataframe):
        """Test successful feature validation."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])
        engineer.fit(X)

        required_features = ["V1", "V2", "V3", "Amount"]
        result = engineer.validate_features(X, required_features)

        assert result["valid"]
        assert len(result["missing_features"]) == 0

    def test_validate_features_missing(self, sample_dataframe):
        """Test validation with missing features."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class", "V1"])
        engineer.fit(X)

        required_features = ["V1", "V2", "Amount"]
        result = engineer.validate_features(X, required_features)

        assert not result["valid"]
        assert "V1" in result["missing_features"]

    def test_validate_features_nan(self):
        """Test validation detects NaN values."""
        data = pd.DataFrame({
            "V1": [1, 2, np.nan, 4],
            "V2": [1, 2, 3, 4],
        })

        engineer = FeatureEngineer()
        engineer.fit(data)

        result = engineer.validate_features(data, ["V1", "V2"])

        assert not result["valid"]
        assert any("NaN" in issue for issue in result["invalid_features"])

    def test_validate_features_infinite(self):
        """Test validation detects infinite values."""
        data = pd.DataFrame({
            "V1": [1, 2, np.inf, 4],
            "V2": [1, 2, 3, 4],
        })

        engineer = FeatureEngineer()
        engineer.fit(data)

        result = engineer.validate_features(data, ["V1", "V2"])

        assert not result["valid"]
        assert any("infinite" in issue for issue in result["invalid_features"])

    def test_feature_importance_proxy(self, sample_dataframe):
        """Test feature importance proxy calculation."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])

        importance = engineer.get_feature_importance_proxy(X)

        assert len(importance) == len(X.columns)
        assert all(v >= 0 for v in importance.values())
        assert abs(sum(importance.values()) - 1.0) < 0.01

    def test_feature_importance_zero_variance(self):
        """Test importance with zero variance column."""
        data = pd.DataFrame({
            "constant": [1, 1, 1, 1],
            "variable": [1, 2, 3, 4],
        })

        engineer = FeatureEngineer()
        importance = engineer.get_feature_importance_proxy(data)

        assert importance["constant"] == 0.0
        assert importance["variable"] > 0

    def test_transform_preserves_index(self, sample_dataframe):
        """Test that transformation preserves DataFrame index."""
        engineer = FeatureEngineer()
        X = sample_dataframe.drop(columns=["Class"])
        X.index = range(100, 100 + len(X))

        X_transformed = engineer.fit_transform(X)

        assert list(X_transformed.index) == list(X.index)

    def test_transform_handles_single_row(self):
        """Test transformation with single row."""
        data = pd.DataFrame({
            f"V{i}": [np.random.randn()] for i in range(1, 29)
        })
        data["Amount"] = [100.0]

        engineer = FeatureEngineer()
        engineer.fit(data)

        X_transformed = engineer.transform(data)

        assert len(X_transformed) == 1
