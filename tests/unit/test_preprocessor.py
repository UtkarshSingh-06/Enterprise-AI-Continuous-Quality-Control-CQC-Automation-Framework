"""
Unit tests for data preprocessing module.

Tests cover:
- Data loading
- Data cleaning
- Feature extraction
- Normalization
- Train/test splitting
- Inference preprocessing
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import os

from src.data.preprocessor import DataPreprocessor


class TestDataPreprocessor:
    """Test suite for DataPreprocessor class."""

    def test_initialization(self, random_seed):
        """Test preprocessor initialization."""
        preprocessor = DataPreprocessor(random_seed=random_seed)

        assert preprocessor.random_seed == random_seed
        assert not preprocessor.is_fitted
        assert preprocessor.feature_names == []

    def test_load_data_success(self, sample_dataframe, temp_directory):
        """Test successful data loading."""
        filepath = os.path.join(temp_directory, "test_data.csv")
        sample_dataframe.to_csv(filepath, index=False)

        preprocessor = DataPreprocessor()
        df = preprocessor.load_data(filepath)

        assert len(df) == len(sample_dataframe)
        assert list(df.columns) == list(sample_dataframe.columns)

    def test_load_data_file_not_found(self):
        """Test data loading with missing file."""
        preprocessor = DataPreprocessor()

        with pytest.raises(FileNotFoundError):
            preprocessor.load_data("nonexistent_file.csv")

    def test_load_data_empty_file(self, temp_directory):
        """Test data loading with empty file."""
        filepath = os.path.join(temp_directory, "empty.csv")
        pd.DataFrame().to_csv(filepath, index=False)

        preprocessor = DataPreprocessor()

        with pytest.raises(ValueError, match="empty"):
            preprocessor.load_data(filepath)

    def test_clean_data_removes_na(self, sample_dataframe_with_issues):
        """Test that clean_data removes rows with missing values."""
        preprocessor = DataPreprocessor()
        initial_count = len(sample_dataframe_with_issues)

        cleaned = preprocessor.clean_data(sample_dataframe_with_issues)

        assert len(cleaned) < initial_count
        assert cleaned.isna().sum().sum() == 0

    def test_clean_data_removes_duplicates(self):
        """Test that clean_data removes duplicates."""
        data = pd.DataFrame({
            "A": [1, 1, 2, 2, 3],
            "B": [1, 1, 2, 2, 3],
        })

        preprocessor = DataPreprocessor()
        cleaned = preprocessor.clean_data(data)

        assert len(cleaned) == 3
        assert not cleaned.duplicated().any()

    def test_extract_features_and_target(self, sample_dataframe):
        """Test feature and target extraction."""
        preprocessor = DataPreprocessor()
        X, y = preprocessor.extract_features_and_target(sample_dataframe)

        assert "Class" not in X.columns
        assert len(X.columns) == len(sample_dataframe.columns) - 1
        assert len(y) == len(sample_dataframe)
        assert preprocessor.feature_names == list(X.columns)

    def test_extract_features_excludes_time(self):
        """Test that Time column is excluded from features."""
        data = pd.DataFrame({
            "Time": [1, 2, 3],
            "V1": [0.1, 0.2, 0.3],
            "Amount": [100, 200, 300],
            "Class": [0, 0, 1],
        })

        preprocessor = DataPreprocessor()
        X, y = preprocessor.extract_features_and_target(data)

        assert "Time" not in X.columns
        assert "V1" in X.columns
        assert "Amount" in X.columns

    def test_extract_features_missing_target(self, sample_dataframe):
        """Test extraction with missing target column."""
        df = sample_dataframe.drop(columns=["Class"])
        preprocessor = DataPreprocessor()

        with pytest.raises(ValueError, match="Target column"):
            preprocessor.extract_features_and_target(df)

    def test_normalize_features_fit(self, sample_dataframe):
        """Test feature normalization with fitting."""
        preprocessor = DataPreprocessor()
        X, _ = preprocessor.extract_features_and_target(sample_dataframe)

        X_normalized = preprocessor.normalize_features(X, fit=True)

        assert preprocessor.is_fitted
        assert X_normalized.shape == X.shape
        assert abs(X_normalized.mean()) < 0.1
        assert abs(X_normalized.std() - 1.0) < 0.1

    def test_normalize_features_transform_only(self, fitted_preprocessor, sample_dataframe):
        """Test feature normalization without fitting."""
        X, _ = fitted_preprocessor.extract_features_and_target(sample_dataframe)

        X_normalized = fitted_preprocessor.normalize_features(X, fit=False)

        assert X_normalized.shape == X.shape

    def test_normalize_features_not_fitted(self, sample_dataframe):
        """Test normalization fails when not fitted."""
        preprocessor = DataPreprocessor()
        X, _ = preprocessor.extract_features_and_target(sample_dataframe)

        with pytest.raises(ValueError, match="not fitted"):
            preprocessor.normalize_features(X, fit=False)

    def test_split_data(self, sample_features, sample_targets):
        """Test data splitting."""
        preprocessor = DataPreprocessor()
        splits = preprocessor.split_data(
            sample_features,
            sample_targets,
            test_size=0.2,
            validation_size=0.1,
        )

        assert "X_train" in splits
        assert "X_val" in splits
        assert "X_test" in splits
        assert "y_train" in splits
        assert "y_val" in splits
        assert "y_test" in splits

        total = len(splits["X_train"]) + len(splits["X_val"]) + len(splits["X_test"])
        assert total == len(sample_features)

    def test_split_data_stratification(self, sample_features, sample_targets):
        """Test that splitting maintains class distribution."""
        preprocessor = DataPreprocessor()
        splits = preprocessor.split_data(sample_features, sample_targets)

        original_ratio = np.mean(sample_targets)

        for split_name in ["y_train", "y_val", "y_test"]:
            split_ratio = np.mean(splits[split_name])
            assert abs(split_ratio - original_ratio) < 0.1

    def test_preprocess_for_inference(self, fitted_preprocessor, sample_prediction_input):
        """Test preprocessing for inference."""
        X = fitted_preprocessor.preprocess_for_inference(sample_prediction_input)

        assert X.shape == (1, len(fitted_preprocessor.feature_names))

    def test_preprocess_for_inference_missing_feature(self, fitted_preprocessor):
        """Test inference preprocessing with missing feature."""
        incomplete_input = {"V1": 0.5, "V2": -0.3}

        with pytest.raises(ValueError, match="Missing required feature"):
            fitted_preprocessor.preprocess_for_inference(incomplete_input)

    def test_save_and_load_scaler(self, fitted_preprocessor, temp_directory):
        """Test scaler persistence."""
        scaler_path = os.path.join(temp_directory, "scaler.pkl")

        fitted_preprocessor.save_scaler(scaler_path)

        new_preprocessor = DataPreprocessor()
        new_preprocessor.load_scaler(scaler_path)

        assert new_preprocessor.is_fitted
        assert new_preprocessor.feature_names == fitted_preprocessor.feature_names

    def test_get_statistics(self, fitted_preprocessor, sample_features):
        """Test statistics calculation."""
        stats = fitted_preprocessor.get_statistics(sample_features)

        for feature_name in fitted_preprocessor.feature_names:
            assert feature_name in stats
            assert "mean" in stats[feature_name]
            assert "std" in stats[feature_name]
            assert "min" in stats[feature_name]
            assert "max" in stats[feature_name]
            assert "median" in stats[feature_name]

    def test_reproducibility(self, sample_dataframe):
        """Test that preprocessing is reproducible with same seed."""
        preprocessor1 = DataPreprocessor(random_seed=42)
        preprocessor2 = DataPreprocessor(random_seed=42)

        X, y = preprocessor1.extract_features_and_target(sample_dataframe)

        splits1 = preprocessor1.split_data(X.values, y.values)
        splits2 = preprocessor2.split_data(X.values, y.values)

        np.testing.assert_array_equal(splits1["X_train"], splits2["X_train"])
        np.testing.assert_array_equal(splits1["y_test"], splits2["y_test"])
