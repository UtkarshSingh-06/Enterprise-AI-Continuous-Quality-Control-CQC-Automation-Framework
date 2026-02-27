"""
Model training module with quality controls and reproducibility.

Implements training pipeline with early stopping, metrics tracking,
and validation against quality gates.
"""

import logging
import time
from typing import Dict, Any, Optional, Tuple, List
from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

from src.model.fraud_detector import FraudDetectionModel

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 5, min_delta: float = 0.001):
        """
        Initialize early stopping.

        Args:
            patience: Number of epochs to wait for improvement
            min_delta: Minimum change to qualify as improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.early_stop = False

    def __call__(self, val_loss: float) -> bool:
        """
        Check if training should stop.

        Args:
            val_loss: Current validation loss

        Returns:
            True if training should stop
        """
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop


class ModelTrainer:
    """Handles model training with comprehensive metrics tracking."""

    def __init__(
        self,
        model: FraudDetectionModel,
        device: Optional[str] = None,
        random_seed: int = 42,
    ):
        """
        Initialize the trainer.

        Args:
            model: FraudDetectionModel instance
            device: Device for training ('cpu' or 'cuda')
            random_seed: Seed for reproducibility
        """
        self.random_seed = random_seed
        self._set_seed()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model = model.to(self.device)
        self.training_history: List[Dict[str, float]] = []
        self.best_model_state: Optional[Dict] = None
        self.best_metrics: Optional[Dict[str, float]] = None

        logger.info(f"Trainer initialized on device: {self.device}")

    def _set_seed(self) -> None:
        """Set random seeds for reproducibility."""
        torch.manual_seed(self.random_seed)
        np.random.seed(self.random_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

    def _create_data_loader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        batch_size: int,
        shuffle: bool = True,
    ) -> DataLoader:
        """
        Create a DataLoader from numpy arrays.

        Args:
            X: Feature array
            y: Target array
            batch_size: Batch size
            shuffle: Whether to shuffle data

        Returns:
            PyTorch DataLoader
        """
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.FloatTensor(y).unsqueeze(1)

        dataset = TensorDataset(X_tensor, y_tensor)
        return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        epochs: int = 50,
        batch_size: int = 64,
        learning_rate: float = 0.001,
        early_stopping_patience: int = 5,
        class_weights: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training targets
            X_val: Validation features
            y_val: Validation targets
            epochs: Maximum training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            early_stopping_patience: Patience for early stopping
            class_weights: Optional weights for imbalanced classes

        Returns:
            Training result dictionary with metrics
        """
        train_loader = self._create_data_loader(X_train, y_train, batch_size, shuffle=True)
        val_loader = self._create_data_loader(X_val, y_val, batch_size, shuffle=False)

        if class_weights is not None:
            pos_weight = torch.tensor([class_weights[1] / class_weights[0]]).to(self.device)
            criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCELoss()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", patience=3, factor=0.5
        )

        early_stopping = EarlyStopping(patience=early_stopping_patience)

        logger.info(f"Starting training for {epochs} epochs")
        start_time = time.time()

        for epoch in range(epochs):
            train_loss = self._train_epoch(train_loader, criterion, optimizer)
            val_loss, val_metrics = self._validate_epoch(val_loader, criterion)

            scheduler.step(val_loss)

            epoch_data = {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
            }
            self.training_history.append(epoch_data)

            if self.best_metrics is None or val_metrics["f1_score"] > self.best_metrics.get(
                "f1_score", 0
            ):
                self.best_metrics = val_metrics
                self.best_model_state = self.model.state_dict().copy()

            if (epoch + 1) % 5 == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{epochs} - "
                    f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
                    f"Val F1: {val_metrics['f1_score']:.4f}"
                )

            if early_stopping(val_loss):
                logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                break

        training_time = time.time() - start_time

        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)

        return {
            "epochs_trained": epoch + 1,
            "training_time_seconds": training_time,
            "best_metrics": self.best_metrics,
            "final_train_loss": train_loss,
            "final_val_loss": val_loss,
            "early_stopped": early_stopping.early_stop,
        }

    def _train_epoch(
        self,
        train_loader: DataLoader,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """
        Train for one epoch.

        Args:
            train_loader: Training data loader
            criterion: Loss function
            optimizer: Optimizer

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0

        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        return total_loss / len(train_loader)

    def _validate_epoch(
        self, val_loader: DataLoader, criterion: nn.Module
    ) -> Tuple[float, Dict[str, float]]:
        """
        Validate for one epoch.

        Args:
            val_loader: Validation data loader
            criterion: Loss function

        Returns:
            Tuple of (average loss, metrics dictionary)
        """
        self.model.eval()
        total_loss = 0.0
        all_predictions = []
        all_probabilities = []
        all_targets = []

        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                outputs = self.model(X_batch)
                loss = criterion(outputs, y_batch)
                total_loss += loss.item()

                probabilities = outputs.cpu().numpy()
                predictions = (probabilities >= 0.5).astype(int)

                all_probabilities.extend(probabilities.flatten())
                all_predictions.extend(predictions.flatten())
                all_targets.extend(y_batch.cpu().numpy().flatten())

        avg_loss = total_loss / len(val_loader)
        metrics = self._calculate_metrics(
            np.array(all_targets), np.array(all_predictions), np.array(all_probabilities)
        )

        return avg_loss, metrics

    def _calculate_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate comprehensive metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities

        Returns:
            Dictionary of metrics
        """
        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred, zero_division=0),
            "recall": recall_score(y_true, y_pred, zero_division=0),
            "f1_score": f1_score(y_true, y_pred, zero_division=0),
        }

        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["roc_auc"] = 0.0

        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics["true_negatives"] = int(tn)
            metrics["false_positives"] = int(fp)
            metrics["false_negatives"] = int(fn)
            metrics["true_positives"] = int(tp)

        return metrics

    def evaluate(
        self, X_test: np.ndarray, y_test: np.ndarray, batch_size: int = 64
    ) -> Dict[str, Any]:
        """
        Evaluate model on test set.

        Args:
            X_test: Test features
            y_test: Test targets
            batch_size: Batch size

        Returns:
            Evaluation results dictionary
        """
        test_loader = self._create_data_loader(X_test, y_test, batch_size, shuffle=False)
        criterion = nn.BCELoss()

        test_loss, test_metrics = self._validate_epoch(test_loader, criterion)

        inference_times = []
        self.model.eval()

        with torch.no_grad():
            for X_batch, _ in test_loader:
                X_batch = X_batch.to(self.device)
                start = time.time()
                _ = self.model(X_batch)
                inference_times.append((time.time() - start) * 1000 / len(X_batch))

        avg_inference_time_ms = np.mean(inference_times)

        return {
            "test_loss": test_loss,
            "metrics": test_metrics,
            "average_inference_time_ms": avg_inference_time_ms,
            "samples_evaluated": len(y_test),
        }

    def save_training_results(self, filepath: str) -> None:
        """
        Save training results to JSON.

        Args:
            filepath: Path to save results
        """
        results = {
            "training_history": self.training_history,
            "best_metrics": self.best_metrics,
            "model_config": self.model.get_model_config(),
            "random_seed": self.random_seed,
        }

        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w") as f:
            json.dump(results, f, indent=2)

        logger.info(f"Training results saved to {filepath}")

    def get_training_summary(self) -> Dict[str, Any]:
        """
        Get a summary of training.

        Returns:
            Training summary dictionary
        """
        if not self.training_history:
            return {"status": "not_trained"}

        return {
            "total_epochs": len(self.training_history),
            "best_val_f1": max(h.get("val_f1_score", 0) for h in self.training_history),
            "final_train_loss": self.training_history[-1]["train_loss"],
            "final_val_loss": self.training_history[-1]["val_loss"],
            "best_metrics": self.best_metrics,
        }
