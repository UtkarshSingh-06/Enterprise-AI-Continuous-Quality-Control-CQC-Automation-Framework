"""Model module for CQC Framework."""

from src.model.fraud_detector import FraudDetectionModel
from src.model.trainer import ModelTrainer
from src.model.inference import ModelInference

__all__ = ["FraudDetectionModel", "ModelTrainer", "ModelInference"]
