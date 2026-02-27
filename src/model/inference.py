"""
Model inference module for production predictions.

Handles model loading, input validation, and prediction with
comprehensive logging and monitoring support.
"""

import logging
import time
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import json
from datetime import datetime

import numpy as np
import torch

from src.model.fraud_detector import FraudDetectionModel

logger = logging.getLogger(__name__)


class ModelInference:
    """Handles model inference with production-grade features."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        device: Optional[str] = None,
        threshold: float = 0.5,
    ):
        """
        Initialize the inference engine.

        Args:
            model_path: Path to the saved model
            device: Device for inference
            threshold: Classification threshold
        """
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.threshold = threshold
        self.model: Optional[FraudDetectionModel] = None
        self._model_loaded = False
        self._model_metadata: Dict[str, Any] = {}

        self._prediction_count = 0
        self._total_inference_time = 0.0
        self._confidence_history: List[float] = []

        if model_path:
            self.load_model(model_path)

    @property
    def is_ready(self) -> bool:
        """Check if the model is loaded and ready for inference."""
        return self._model_loaded and self.model is not None

    def load_model(self, model_path: str) -> None:
        """
        Load model from disk.

        Args:
            model_path: Path to the saved model

        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        self.model = FraudDetectionModel.load(model_path, device=str(self.device))
        self.model.eval()

        self._model_metadata = {
            "model_path": str(model_path),
            "loaded_at": datetime.utcnow().isoformat(),
            "device": str(self.device),
            "config": self.model.get_model_config(),
        }

        self._model_loaded = True
        logger.info(f"Model loaded successfully from {model_path}")

    def predict(
        self, features: Union[np.ndarray, List[float], Dict[str, float]]
    ) -> Dict[str, Any]:
        """
        Make a single prediction.

        Args:
            features: Input features as array, list, or dictionary

        Returns:
            Prediction result dictionary

        Raises:
            RuntimeError: If model not loaded
            ValueError: If input is invalid
        """
        if not self.is_ready:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        start_time = time.time()

        try:
            X = self._prepare_input(features)
            X_tensor = torch.FloatTensor(X).to(self.device)

            with torch.no_grad():
                probability = self.model(X_tensor).item()

            prediction = 1 if probability >= self.threshold else 0

            inference_time_ms = (time.time() - start_time) * 1000

            self._prediction_count += 1
            self._total_inference_time += inference_time_ms
            self._confidence_history.append(probability)

            if len(self._confidence_history) > 10000:
                self._confidence_history = self._confidence_history[-5000:]

            result = {
                "prediction": prediction,
                "probability": probability,
                "is_fraud": bool(prediction == 1),
                "confidence": probability if prediction == 1 else 1 - probability,
                "threshold": self.threshold,
                "inference_time_ms": inference_time_ms,
                "timestamp": datetime.utcnow().isoformat(),
            }

            logger.debug(
                f"Prediction: {prediction}, Probability: {probability:.4f}, "
                f"Time: {inference_time_ms:.2f}ms"
            )

            return result

        except Exception as e:
            logger.error(f"Prediction error: {str(e)}")
            raise

    def predict_batch(
        self, features_batch: Union[np.ndarray, List[List[float]]]
    ) -> Dict[str, Any]:
        """
        Make predictions for a batch of samples.

        Args:
            features_batch: Batch of input features

        Returns:
            Batch prediction results
        """
        if not self.is_ready:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        start_time = time.time()

        X = np.array(features_batch) if not isinstance(features_batch, np.ndarray) else features_batch

        if len(X.shape) == 1:
            X = X.reshape(1, -1)

        X_tensor = torch.FloatTensor(X).to(self.device)

        with torch.no_grad():
            probabilities = self.model(X_tensor).cpu().numpy().flatten()

        predictions = (probabilities >= self.threshold).astype(int)

        inference_time_ms = (time.time() - start_time) * 1000

        self._prediction_count += len(predictions)
        self._total_inference_time += inference_time_ms
        self._confidence_history.extend(probabilities.tolist())

        return {
            "predictions": predictions.tolist(),
            "probabilities": probabilities.tolist(),
            "fraud_count": int(predictions.sum()),
            "batch_size": len(predictions),
            "inference_time_ms": inference_time_ms,
            "average_time_per_sample_ms": inference_time_ms / len(predictions),
            "timestamp": datetime.utcnow().isoformat(),
        }

    def _prepare_input(
        self, features: Union[np.ndarray, List[float], Dict[str, float]]
    ) -> np.ndarray:
        """
        Prepare input features for prediction.

        Args:
            features: Input in various formats

        Returns:
            Numpy array ready for model input
        """
        if isinstance(features, dict):
            expected_features = self.model.input_features
            X = np.zeros(expected_features)

            for key, value in features.items():
                if key.startswith("V") and key[1:].isdigit():
                    idx = int(key[1:]) - 1
                    if 0 <= idx < expected_features:
                        X[idx] = value
                elif key == "Amount":
                    pass

            return X.reshape(1, -1)

        elif isinstance(features, list):
            return np.array(features).reshape(1, -1)

        elif isinstance(features, np.ndarray):
            if len(features.shape) == 1:
                return features.reshape(1, -1)
            return features

        else:
            raise ValueError(f"Unsupported input type: {type(features)}")

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get inference statistics.

        Returns:
            Statistics dictionary
        """
        if self._prediction_count == 0:
            return {
                "total_predictions": 0,
                "status": "no_predictions_yet",
            }

        confidence_array = np.array(self._confidence_history)

        return {
            "total_predictions": self._prediction_count,
            "total_inference_time_ms": self._total_inference_time,
            "average_inference_time_ms": self._total_inference_time / self._prediction_count,
            "confidence_statistics": {
                "mean": float(np.mean(confidence_array)),
                "std": float(np.std(confidence_array)),
                "min": float(np.min(confidence_array)),
                "max": float(np.max(confidence_array)),
                "median": float(np.median(confidence_array)),
            },
            "model_metadata": self._model_metadata,
        }

    def get_confidence_distribution(self, bins: int = 10) -> Dict[str, Any]:
        """
        Get distribution of prediction confidences.

        Args:
            bins: Number of histogram bins

        Returns:
            Distribution statistics
        """
        if not self._confidence_history:
            return {"status": "no_predictions_yet"}

        confidence_array = np.array(self._confidence_history)
        hist, bin_edges = np.histogram(confidence_array, bins=bins, range=(0, 1))

        return {
            "histogram": hist.tolist(),
            "bin_edges": bin_edges.tolist(),
            "total_samples": len(confidence_array),
            "high_confidence_ratio": float(
                np.mean((confidence_array >= 0.8) | (confidence_array <= 0.2))
            ),
        }

    def update_threshold(self, new_threshold: float) -> None:
        """
        Update the classification threshold.

        Args:
            new_threshold: New threshold value between 0 and 1
        """
        if not 0 <= new_threshold <= 1:
            raise ValueError("Threshold must be between 0 and 1")

        old_threshold = self.threshold
        self.threshold = new_threshold
        logger.info(f"Threshold updated: {old_threshold} -> {new_threshold}")

    def health_check(self) -> Dict[str, Any]:
        """
        Perform health check on the inference engine.

        Returns:
            Health check results
        """
        health = {
            "status": "healthy" if self.is_ready else "unhealthy",
            "model_loaded": self._model_loaded,
            "device": str(self.device),
            "threshold": self.threshold,
        }

        if self.is_ready:
            try:
                dummy_input = np.random.randn(1, self.model.input_features)
                start = time.time()
                _ = self.predict(dummy_input)
                health["inference_test_ms"] = (time.time() - start) * 1000
                health["inference_test"] = "passed"
            except Exception as e:
                health["inference_test"] = "failed"
                health["inference_error"] = str(e)
                health["status"] = "degraded"

        return health
