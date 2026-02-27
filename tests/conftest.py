"""
Pytest configuration and shared fixtures.

Provides common fixtures for testing across all test modules.
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model.fraud_detector import FraudDetectionModel
from src.data.preprocessor import DataPreprocessor


@pytest.fixture
def random_seed():
    """Fixed random seed for reproducibility."""
    return 42


@pytest.fixture(autouse=True)
def set_random_seed(random_seed):
    """Set random seeds for all tests."""
    np.random.seed(random_seed)
    torch.manual_seed(random_seed)


@pytest.fixture
def sample_features():
    """Generate sample feature data."""
    n_samples = 100
    n_features = 29

    X = np.random.randn(n_samples, n_features)
    return X


@pytest.fixture
def sample_targets():
    """Generate sample target data with class imbalance."""
    n_samples = 100
    y = np.zeros(n_samples)
    y[:5] = 1
    np.random.shuffle(y)
    return y


@pytest.fixture
def sample_dataframe():
    """Generate a sample DataFrame similar to credit card fraud data."""
    n_samples = 1000

    data = {f"V{i}": np.random.randn(n_samples) for i in range(1, 29)}
    data["Amount"] = np.abs(np.random.exponential(scale=100, size=n_samples))
    data["Class"] = np.random.choice([0, 1], size=n_samples, p=[0.998, 0.002])

    return pd.DataFrame(data)


@pytest.fixture
def sample_dataframe_with_issues():
    """Generate a DataFrame with data quality issues."""
    n_samples = 100

    data = {f"V{i}": np.random.randn(n_samples) for i in range(1, 29)}
    data["Amount"] = np.abs(np.random.exponential(scale=100, size=n_samples))
    data["Class"] = np.random.choice([0, 1], size=n_samples, p=[0.95, 0.05])

    df = pd.DataFrame(data)

    df.loc[0:4, "V1"] = np.nan
    df.loc[5:9, "Amount"] = -100
    df.loc[95:99] = df.loc[90:94].values

    return df


@pytest.fixture
def fraud_detection_model():
    """Create a fraud detection model instance."""
    model = FraudDetectionModel(
        input_features=29,
        hidden_layers=[32, 16],
        dropout_rate=0.2,
    )
    return model


@pytest.fixture
def trained_model(fraud_detection_model, sample_features, sample_targets):
    """Create a minimally trained model for testing."""
    from src.model.trainer import ModelTrainer

    trainer = ModelTrainer(fraud_detection_model, device="cpu")

    split_idx = int(len(sample_features) * 0.8)
    X_train, X_val = sample_features[:split_idx], sample_features[split_idx:]
    y_train, y_val = sample_targets[:split_idx], sample_targets[split_idx:]

    trainer.train(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=2,
        batch_size=32,
    )

    return fraud_detection_model


@pytest.fixture
def temp_model_path(trained_model):
    """Save model to temporary file and return path."""
    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        trained_model.save(f.name)
        yield f.name
    os.unlink(f.name)


@pytest.fixture
def preprocessor():
    """Create a DataPreprocessor instance."""
    return DataPreprocessor(random_seed=42)


@pytest.fixture
def fitted_preprocessor(preprocessor, sample_dataframe):
    """Create a fitted preprocessor."""
    X, y = preprocessor.extract_features_and_target(sample_dataframe)
    preprocessor.normalize_features(X, fit=True)
    return preprocessor


@pytest.fixture
def sample_prediction_input():
    """Generate a sample prediction input."""
    return {f"V{i}": np.random.randn() for i in range(1, 29)} | {"Amount": 150.0}


@pytest.fixture
def baseline_metrics():
    """Sample baseline metrics for testing."""
    return {
        "accuracy": 0.95,
        "precision": 0.92,
        "recall": 0.88,
        "f1_score": 0.90,
        "roc_auc": 0.96,
        "average_inference_time_ms": 10.0,
    }


@pytest.fixture
def quality_gate_config():
    """Quality gate configuration for testing."""
    return {
        "minimum_accuracy": 0.90,
        "minimum_precision": 0.85,
        "minimum_recall": 0.80,
        "minimum_f1_score": 0.85,
        "minimum_roc_auc": 0.92,
        "maximum_inference_time_ms": 100.0,
        "regression_threshold": 0.02,
    }


@pytest.fixture
def temp_directory():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def mock_config():
    """Mock configuration dictionary."""
    return {
        "model": {
            "name": "fraud_detection_model",
            "version": "1.0.0",
            "input_features": 29,
            "hidden_layers": [32, 16],
            "dropout_rate": 0.2,
            "random_seed": 42,
        },
        "training": {
            "batch_size": 32,
            "epochs": 10,
            "learning_rate": 0.001,
        },
        "quality_gates": {
            "minimum_accuracy": 0.90,
            "minimum_f1_score": 0.85,
            "minimum_roc_auc": 0.92,
        },
    }
