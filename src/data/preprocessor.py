"""
Data preprocessing module for fraud detection pipeline.

Handles data loading, cleaning, normalization, and train/test splitting
with reproducibility controls.
"""

import logging
from typing import Tuple, Optional, Dict, Any, List
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """Handles all data preprocessing operations with reproducibility controls."""

    def __init__(self, random_seed: int = 42):
        """
        Initialize the preprocessor.

        Args:
            random_seed: Seed for reproducibility
        """
        self.random_seed = random_seed
        self.scaler = StandardScaler()
        self._fitted = False
        self._feature_names: List[str] = []
        self._target_column: str = "Class"

        np.random.seed(random_seed)

    @property
    def feature_names(self) -> List[str]:
        """Return the list of feature names."""
        return self._feature_names

    @property
    def is_fitted(self) -> bool:
        """Check if the preprocessor has been fitted."""
        return self._fitted

    def load_data(self, filepath: str) -> pd.DataFrame:
        """
        Load data from CSV file.

        Args:
            filepath: Path to the CSV file

        Returns:
            Loaded DataFrame

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file is empty or invalid
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Data file not found: {filepath}")

        logger.info(f"Loading data from {filepath}")
        df = pd.read_csv(filepath)

        if df.empty:
            raise ValueError("Loaded data is empty")

        logger.info(f"Loaded {len(df)} rows with {len(df.columns)} columns")
        return df

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Clean the dataset by handling missing values and duplicates.

        Args:
            df: Input DataFrame

        Returns:
            Cleaned DataFrame
        """
        initial_rows = len(df)

        df = df.dropna()
        rows_after_na = len(df)
        if rows_after_na < initial_rows:
            logger.warning(f"Dropped {initial_rows - rows_after_na} rows with missing values")

        df = df.drop_duplicates()
        rows_after_dup = len(df)
        if rows_after_dup < rows_after_na:
            logger.warning(f"Dropped {rows_after_na - rows_after_dup} duplicate rows")

        logger.info(f"Data cleaned: {initial_rows} -> {len(df)} rows")
        return df.reset_index(drop=True)

    def extract_features_and_target(
        self, df: pd.DataFrame, target_column: str = "Class"
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Separate features and target variable.

        Args:
            df: Input DataFrame
            target_column: Name of the target column

        Returns:
            Tuple of (features DataFrame, target Series)

        Raises:
            ValueError: If target column not found
        """
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in data")

        self._target_column = target_column

        exclude_cols = [target_column]
        if "Time" in df.columns:
            exclude_cols.append("Time")

        feature_cols = [col for col in df.columns if col not in exclude_cols]
        self._feature_names = feature_cols

        X = df[feature_cols]
        y = df[target_column]

        logger.info(f"Extracted {len(feature_cols)} features, target: {target_column}")
        return X, y

    def normalize_features(
        self, X: pd.DataFrame, fit: bool = True
    ) -> np.ndarray:
        """
        Normalize features using StandardScaler.

        Args:
            X: Features DataFrame
            fit: Whether to fit the scaler (True for training, False for inference)

        Returns:
            Normalized features as numpy array
        """
        if fit:
            X_normalized = self.scaler.fit_transform(X)
            self._fitted = True
            logger.info("Fitted and transformed features")
        else:
            if not self._fitted:
                raise ValueError("Scaler not fitted. Call with fit=True first.")
            X_normalized = self.scaler.transform(X)
            logger.info("Transformed features using fitted scaler")

        return X_normalized

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        validation_size: float = 0.1,
    ) -> Dict[str, np.ndarray]:
        """
        Split data into train, validation, and test sets.

        Args:
            X: Feature array
            y: Target array
            test_size: Proportion for test set
            validation_size: Proportion for validation set (from training data)

        Returns:
            Dictionary with train/val/test splits
        """
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=self.random_seed, stratify=y
        )

        val_ratio = validation_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=self.random_seed, stratify=y_temp
        )

        logger.info(
            f"Data split - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}"
        )

        return {
            "X_train": X_train,
            "X_val": X_val,
            "X_test": X_test,
            "y_train": y_train,
            "y_val": y_val,
            "y_test": y_test,
        }

    def preprocess_for_inference(self, data: Dict[str, Any]) -> np.ndarray:
        """
        Preprocess a single sample or batch for inference.

        Args:
            data: Dictionary with feature names as keys

        Returns:
            Preprocessed feature array ready for model input

        Raises:
            ValueError: If required features are missing or scaler not fitted
        """
        if not self._fitted:
            raise ValueError("Preprocessor not fitted. Load or train first.")

        features = []
        for feature_name in self._feature_names:
            if feature_name not in data:
                raise ValueError(f"Missing required feature: {feature_name}")
            features.append(data[feature_name])

        X = np.array(features).reshape(1, -1)
        X_normalized = self.scaler.transform(X)

        return X_normalized

    def save_scaler(self, filepath: str) -> None:
        """
        Save the fitted scaler to disk.

        Args:
            filepath: Path to save the scaler
        """
        if not self._fitted:
            raise ValueError("Scaler not fitted. Nothing to save.")

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "scaler": self.scaler,
                "feature_names": self._feature_names,
                "random_seed": self.random_seed,
            },
            filepath,
        )
        logger.info(f"Scaler saved to {filepath}")

    def load_scaler(self, filepath: str) -> None:
        """
        Load a fitted scaler from disk.

        Args:
            filepath: Path to the saved scaler
        """
        if not Path(filepath).exists():
            raise FileNotFoundError(f"Scaler file not found: {filepath}")

        data = joblib.load(filepath)
        self.scaler = data["scaler"]
        self._feature_names = data["feature_names"]
        self.random_seed = data["random_seed"]
        self._fitted = True
        logger.info(f"Scaler loaded from {filepath}")

    def get_statistics(self, X: np.ndarray) -> Dict[str, Dict[str, float]]:
        """
        Calculate statistics for each feature.

        Args:
            X: Feature array

        Returns:
            Dictionary of statistics per feature
        """
        stats = {}
        for i, feature_name in enumerate(self._feature_names):
            feature_data = X[:, i]
            stats[feature_name] = {
                "mean": float(np.mean(feature_data)),
                "std": float(np.std(feature_data)),
                "min": float(np.min(feature_data)),
                "max": float(np.max(feature_data)),
                "median": float(np.median(feature_data)),
            }
        return stats
