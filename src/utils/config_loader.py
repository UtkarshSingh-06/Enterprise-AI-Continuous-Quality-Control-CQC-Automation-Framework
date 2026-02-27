"""
Configuration loader utility.

Handles loading and validation of YAML configuration files
with environment variable override support.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file.

    Environment variables can override config values using the format:
    CQC_SECTION_KEY (e.g., CQC_MODEL_VERSION)

    Args:
        config_path: Path to configuration file

    Returns:
        Configuration dictionary

    Raises:
        FileNotFoundError: If config file doesn't exist
    """
    if config_path is None:
        config_path = os.getenv("CONFIG_PATH", "config/config.yaml")

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(path, "r") as f:
        config = yaml.safe_load(f)

    config = _apply_env_overrides(config)

    return config


def _apply_env_overrides(config: Dict[str, Any], prefix: str = "CQC") -> Dict[str, Any]:
    """
    Apply environment variable overrides to configuration.

    Args:
        config: Configuration dictionary
        prefix: Environment variable prefix

    Returns:
        Updated configuration
    """
    for key, value in config.items():
        if isinstance(value, dict):
            config[key] = _apply_env_overrides(value, f"{prefix}_{key.upper()}")
        else:
            env_key = f"{prefix}_{key.upper()}"
            env_value = os.getenv(env_key)

            if env_value is not None:
                config[key] = _convert_type(env_value, type(value))

    return config


def _convert_type(value: str, target_type: type) -> Any:
    """
    Convert string value to target type.

    Args:
        value: String value
        target_type: Target type

    Returns:
        Converted value
    """
    if target_type == bool:
        return value.lower() in ("true", "1", "yes")
    elif target_type == int:
        return int(value)
    elif target_type == float:
        return float(value)
    elif target_type == list:
        return value.split(",")
    else:
        return value


def get_quality_gates(config: Dict[str, Any]) -> Dict[str, float]:
    """
    Extract quality gate thresholds from configuration.

    Args:
        config: Full configuration dictionary

    Returns:
        Quality gate thresholds
    """
    return config.get("quality_gates", {
        "minimum_accuracy": 0.90,
        "minimum_f1_score": 0.85,
        "minimum_roc_auc": 0.92,
        "maximum_inference_time_ms": 100,
        "regression_threshold": 0.02,
    })


def get_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract model configuration.

    Args:
        config: Full configuration dictionary

    Returns:
        Model configuration
    """
    return config.get("model", {
        "name": "fraud_detection_model",
        "version": "1.0.0",
        "input_features": 30,
        "hidden_layers": [64, 32, 16],
        "dropout_rate": 0.3,
        "random_seed": 42,
    })


def get_training_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract training configuration.

    Args:
        config: Full configuration dictionary

    Returns:
        Training configuration
    """
    return config.get("training", {
        "batch_size": 64,
        "epochs": 50,
        "learning_rate": 0.001,
        "early_stopping_patience": 5,
        "validation_split": 0.2,
    })
