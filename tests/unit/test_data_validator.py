"""
Unit tests for data validation module.

Tests cover:
- Schema validation
- Missing value detection
- Data type validation
- Value range validation
- Duplicate detection
- Inference input validation
"""

import numpy as np
import pandas as pd
import pytest

from validation.data_validator import DataValidator, ValidationResult


class TestValidationResult:
    """Test suite for ValidationResult class."""

    def test_initialization(self):
        """Test ValidationResult initialization."""
        result = ValidationResult(is_valid=True)

        assert result.is_valid
        assert result.errors == []
        assert result.warnings == []

    def test_add_error(self):
        """Test adding error invalidates result."""
        result = ValidationResult(is_valid=True)

        result.add_error("Test error")

        assert not result.is_valid
        assert len(result.errors) == 1

    def test_add_warning(self):
        """Test adding warning keeps result valid."""
        result = ValidationResult(is_valid=True)

        result.add_warning("Test warning")

        assert result.is_valid
        assert len(result.warnings) == 1

    def test_to_dict(self):
        """Test conversion to dictionary."""
        result = ValidationResult(is_valid=True)
        result.add_warning("Warning")
        result.statistics["test"] = 123

        d = result.to_dict()

        assert "is_valid" in d
        assert "errors" in d
        assert "warnings" in d
        assert "statistics" in d
        assert d["warning_count"] == 1


class TestDataValidator:
    """Test suite for DataValidator class."""

    def test_initialization_default(self):
        """Test validator initialization with defaults."""
        validator = DataValidator()

        assert len(validator.expected_features) > 0
        assert validator.missing_value_threshold == 0.05
        assert validator.duplicate_threshold == 0.01

    def test_initialization_custom(self):
        """Test validator initialization with custom features."""
        features = ["A", "B", "C"]
        validator = DataValidator(expected_features=features)

        assert validator.expected_features == features

    def test_validate_clean_data(self, sample_dataframe):
        """Test validation of clean data."""
        validator = DataValidator()

        result = validator.validate(sample_dataframe)

        assert result.is_valid
        assert len(result.errors) == 0

    def test_validate_missing_columns(self, sample_dataframe):
        """Test validation detects missing columns."""
        df = sample_dataframe.drop(columns=["V1", "V2"])
        validator = DataValidator()

        result = validator.validate(df)

        assert not result.is_valid
        assert any("Missing required columns" in e for e in result.errors)

    def test_validate_extra_columns(self, sample_dataframe):
        """Test validation warns about extra columns."""
        df = sample_dataframe.copy()
        df["ExtraColumn"] = 0
        validator = DataValidator()

        result = validator.validate(df)

        assert any("Unexpected columns" in w for w in result.warnings)

    def test_validate_missing_values(self, sample_dataframe_with_issues):
        """Test validation detects missing values."""
        validator = DataValidator(missing_value_threshold=0.01)

        result = validator.validate(sample_dataframe_with_issues)

        assert "missing_values" in result.statistics
        assert result.statistics["missing_values"]["total"] > 0

    def test_validate_missing_values_threshold(self):
        """Test missing value threshold enforcement."""
        data = pd.DataFrame({
            "V1": [1, np.nan, np.nan, np.nan, np.nan] + [1] * 95,
            "V2": [1] * 100,
            "Class": [0] * 100,
        })

        validator = DataValidator(
            expected_features=["V1", "V2", "Class"],
            missing_value_threshold=0.02,
        )

        result = validator.validate(data)

        assert not result.is_valid
        assert any("missing values" in e.lower() for e in result.errors)

    def test_validate_negative_amount(self, sample_dataframe):
        """Test validation detects negative amounts."""
        df = sample_dataframe.copy()
        df.loc[0, "Amount"] = -100

        validator = DataValidator()
        result = validator.validate(df)

        assert not result.is_valid
        assert any("below minimum" in e for e in result.errors)

    def test_validate_invalid_class(self, sample_dataframe):
        """Test validation detects invalid class values."""
        df = sample_dataframe.copy()
        df.loc[0, "Class"] = 5

        validator = DataValidator()
        result = validator.validate(df)

        assert not result.is_valid

    def test_validate_infinite_values(self, sample_dataframe):
        """Test validation detects infinite values."""
        df = sample_dataframe.copy()
        df.loc[0, "V1"] = np.inf

        validator = DataValidator()
        result = validator.validate(df)

        assert not result.is_valid
        assert any("infinite" in e for e in result.errors)

    def test_validate_duplicates(self):
        """Test validation detects duplicates."""
        data = pd.DataFrame({
            "V1": [1, 1, 1, 2, 3],
            "V2": [1, 1, 1, 2, 3],
            "Class": [0, 0, 0, 0, 1],
        })

        validator = DataValidator(
            expected_features=["V1", "V2", "Class"],
            duplicate_threshold=0.1,
        )

        result = validator.validate(data)

        assert "duplicates" in result.statistics
        assert result.statistics["duplicates"]["count"] > 0

    def test_validate_inference_input_valid(self):
        """Test inference input validation - valid input."""
        validator = DataValidator()
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = 100.0

        result = validator.validate_inference_input(features)

        assert result.is_valid

    def test_validate_inference_input_missing_feature(self):
        """Test inference input validation - missing feature."""
        validator = DataValidator()
        features = {"V1": 1.0, "Amount": 100.0}

        result = validator.validate_inference_input(features)

        assert not result.is_valid
        assert any("Missing required features" in e for e in result.errors)

    def test_validate_inference_input_invalid_type(self):
        """Test inference input validation - invalid type."""
        validator = DataValidator()
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = "not_a_number"

        result = validator.validate_inference_input(features)

        assert not result.is_valid

    def test_validate_inference_input_nan(self):
        """Test inference input validation - NaN value."""
        validator = DataValidator()
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = np.nan

        result = validator.validate_inference_input(features)

        assert not result.is_valid

    def test_validate_inference_input_negative_amount(self):
        """Test inference input validation - negative amount."""
        validator = DataValidator()
        features = {f"V{i}": np.random.randn() for i in range(1, 29)}
        features["Amount"] = -50.0

        result = validator.validate_inference_input(features)

        assert not result.is_valid
        assert any("negative" in e.lower() for e in result.errors)

    def test_get_data_summary(self, sample_dataframe):
        """Test data summary generation."""
        validator = DataValidator()

        summary = validator.get_data_summary(sample_dataframe)

        assert "rows" in summary
        assert "columns" in summary
        assert "class_distribution" in summary
        assert "fraud_ratio" in summary
        assert summary["rows"] == len(sample_dataframe)

    def test_statistics_includes_dtype_info(self, sample_dataframe):
        """Test validation statistics include dtype info."""
        validator = DataValidator()

        result = validator.validate(sample_dataframe)

        assert "data_type_issues" in result.statistics
