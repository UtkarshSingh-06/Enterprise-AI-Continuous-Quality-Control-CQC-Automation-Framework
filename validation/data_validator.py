"""
Data validation module for input quality assurance.

Performs comprehensive data validation including schema checks,
missing values, data types, value ranges, and duplicate detection.
"""

import logging
from typing import Dict, Any, List, Optional, Set
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """Container for validation results."""

    is_valid: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    statistics: Dict[str, Any] = field(default_factory=dict)

    def add_error(self, message: str) -> None:
        """Add an error message."""
        self.errors.append(message)
        self.is_valid = False

    def add_warning(self, message: str) -> None:
        """Add a warning message."""
        self.warnings.append(message)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "statistics": self.statistics,
            "error_count": len(self.errors),
            "warning_count": len(self.warnings),
        }


class DataValidator:
    """
    Comprehensive data validator for fraud detection pipeline.

    Validates data quality including schema, missing values,
    data types, value ranges, and duplicates.
    """

    def __init__(
        self,
        expected_features: Optional[List[str]] = None,
        missing_value_threshold: float = 0.05,
        duplicate_threshold: float = 0.01,
    ):
        """
        Initialize the data validator.

        Args:
            expected_features: List of expected feature names
            missing_value_threshold: Maximum allowed missing value ratio
            duplicate_threshold: Maximum allowed duplicate ratio
        """
        if expected_features is None:
            self.expected_features = [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
        else:
            self.expected_features = expected_features

        self.missing_value_threshold = missing_value_threshold
        self.duplicate_threshold = duplicate_threshold

        self._expected_dtypes = {
            "Class": (np.int64, np.int32, np.float64),
            "Amount": (np.float64, np.float32),
        }
        for i in range(1, 29):
            self._expected_dtypes[f"V{i}"] = (np.float64, np.float32)

        self._value_ranges = {
            "Amount": (0, float("inf")),
            "Class": (0, 1),
        }

    def validate(self, df: pd.DataFrame) -> ValidationResult:
        """
        Perform comprehensive data validation.

        Args:
            df: DataFrame to validate

        Returns:
            ValidationResult with all findings
        """
        result = ValidationResult(is_valid=True)

        self._validate_schema(df, result)
        self._validate_missing_values(df, result)
        self._validate_data_types(df, result)
        self._validate_value_ranges(df, result)
        self._validate_duplicates(df, result)

        result.statistics["total_rows"] = len(df)
        result.statistics["total_columns"] = len(df.columns)

        log_func = logger.info if result.is_valid else logger.warning
        log_func(
            f"Validation {'passed' if result.is_valid else 'failed'}: "
            f"{len(result.errors)} errors, {len(result.warnings)} warnings"
        )

        return result

    def _validate_schema(self, df: pd.DataFrame, result: ValidationResult) -> None:
        """
        Validate that all expected columns are present.

        Args:
            df: DataFrame to validate
            result: ValidationResult to update
        """
        actual_columns = set(df.columns)
        expected_columns = set(self.expected_features)

        missing_columns = expected_columns - actual_columns
        extra_columns = actual_columns - expected_columns

        if missing_columns:
            result.add_error(f"Missing required columns: {sorted(missing_columns)}")

        if extra_columns:
            result.add_warning(f"Unexpected columns found: {sorted(extra_columns)}")

        result.statistics["missing_columns"] = list(missing_columns)
        result.statistics["extra_columns"] = list(extra_columns)

    def _validate_missing_values(self, df: pd.DataFrame, result: ValidationResult) -> None:
        """
        Check for missing values.

        Args:
            df: DataFrame to validate
            result: ValidationResult to update
        """
        missing_stats = {}

        for col in df.columns:
            missing_count = df[col].isna().sum()
            missing_ratio = missing_count / len(df)
            missing_stats[col] = {
                "count": int(missing_count),
                "ratio": float(missing_ratio),
            }

            if missing_ratio > self.missing_value_threshold:
                result.add_error(
                    f"Column '{col}' has {missing_ratio:.2%} missing values "
                    f"(threshold: {self.missing_value_threshold:.2%})"
                )
            elif missing_count > 0:
                result.add_warning(
                    f"Column '{col}' has {missing_count} missing values ({missing_ratio:.2%})"
                )

        total_missing = df.isna().sum().sum()
        result.statistics["missing_values"] = {
            "total": int(total_missing),
            "by_column": missing_stats,
        }

    def _validate_data_types(self, df: pd.DataFrame, result: ValidationResult) -> None:
        """
        Validate column data types.

        Args:
            df: DataFrame to validate
            result: ValidationResult to update
        """
        dtype_issues = []

        for col, expected_types in self._expected_dtypes.items():
            if col in df.columns:
                actual_dtype = df[col].dtype

                if not any(np.issubdtype(actual_dtype, t) for t in expected_types):
                    dtype_issues.append({
                        "column": col,
                        "expected": str(expected_types),
                        "actual": str(actual_dtype),
                    })
                    result.add_warning(
                        f"Column '{col}' has type {actual_dtype}, expected one of {expected_types}"
                    )

        result.statistics["data_type_issues"] = dtype_issues

    def _validate_value_ranges(self, df: pd.DataFrame, result: ValidationResult) -> None:
        """
        Validate that values are within expected ranges.

        Args:
            df: DataFrame to validate
            result: ValidationResult to update
        """
        range_issues = []

        for col, (min_val, max_val) in self._value_ranges.items():
            if col in df.columns:
                below_min = (df[col] < min_val).sum()
                above_max = (df[col] > max_val).sum() if max_val != float("inf") else 0

                if below_min > 0:
                    range_issues.append({
                        "column": col,
                        "issue": "below_minimum",
                        "count": int(below_min),
                        "threshold": min_val,
                    })
                    result.add_error(
                        f"Column '{col}' has {below_min} values below minimum ({min_val})"
                    )

                if above_max > 0:
                    range_issues.append({
                        "column": col,
                        "issue": "above_maximum",
                        "count": int(above_max),
                        "threshold": max_val,
                    })
                    result.add_error(
                        f"Column '{col}' has {above_max} values above maximum ({max_val})"
                    )

        for col in df.columns:
            if np.issubdtype(df[col].dtype, np.floating):
                inf_count = np.isinf(df[col]).sum()
                if inf_count > 0:
                    range_issues.append({
                        "column": col,
                        "issue": "infinite_values",
                        "count": int(inf_count),
                    })
                    result.add_error(f"Column '{col}' has {inf_count} infinite values")

        result.statistics["range_issues"] = range_issues

    def _validate_duplicates(self, df: pd.DataFrame, result: ValidationResult) -> None:
        """
        Check for duplicate rows.

        Args:
            df: DataFrame to validate
            result: ValidationResult to update
        """
        duplicate_count = df.duplicated().sum()
        duplicate_ratio = duplicate_count / len(df) if len(df) > 0 else 0

        result.statistics["duplicates"] = {
            "count": int(duplicate_count),
            "ratio": float(duplicate_ratio),
        }

        if duplicate_ratio > self.duplicate_threshold:
            result.add_error(
                f"Dataset has {duplicate_ratio:.2%} duplicate rows "
                f"(threshold: {self.duplicate_threshold:.2%})"
            )
        elif duplicate_count > 0:
            result.add_warning(f"Dataset has {duplicate_count} duplicate rows ({duplicate_ratio:.2%})")

    def validate_inference_input(
        self, features: Dict[str, float], required_features: Optional[List[str]] = None
    ) -> ValidationResult:
        """
        Validate a single inference input.

        Args:
            features: Dictionary of feature name to value
            required_features: Optional list of required features

        Returns:
            ValidationResult
        """
        result = ValidationResult(is_valid=True)

        if required_features is None:
            required_features = [f"V{i}" for i in range(1, 29)] + ["Amount"]

        actual_features = set(features.keys())
        required_set = set(required_features)

        missing = required_set - actual_features
        if missing:
            result.add_error(f"Missing required features: {sorted(missing)}")

        for name, value in features.items():
            if not isinstance(value, (int, float)):
                result.add_error(f"Feature '{name}' has invalid type: {type(value)}")
            elif np.isnan(value):
                result.add_error(f"Feature '{name}' is NaN")
            elif np.isinf(value):
                result.add_error(f"Feature '{name}' is infinite")

        if "Amount" in features and features["Amount"] < 0:
            result.add_error("Amount cannot be negative")

        return result

    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate a summary of the dataset.

        Args:
            df: DataFrame to summarize

        Returns:
            Summary dictionary
        """
        summary = {
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": list(df.columns),
            "dtypes": {col: str(df[col].dtype) for col in df.columns},
            "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
        }

        if "Class" in df.columns:
            class_dist = df["Class"].value_counts().to_dict()
            summary["class_distribution"] = {int(k): int(v) for k, v in class_dist.items()}
            summary["fraud_ratio"] = float(df["Class"].mean())

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        summary["numeric_stats"] = {}
        for col in numeric_cols:
            summary["numeric_stats"][col] = {
                "mean": float(df[col].mean()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
            }

        return summary
