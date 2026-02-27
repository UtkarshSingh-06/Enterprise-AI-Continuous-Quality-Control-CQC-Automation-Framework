"""
PyTorch Fraud Detection Model.

A neural network architecture for binary classification of fraudulent transactions.
Implements best practices for reproducibility and model versioning.
"""

import logging
from typing import List, Optional, Dict, Any

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class FraudDetectionModel(nn.Module):
    """
    Neural network for fraud detection.

    Architecture: Fully connected layers with batch normalization,
    dropout for regularization, and sigmoid activation for binary classification.
    """

    def __init__(
        self,
        input_features: int = 30,
        hidden_layers: Optional[List[int]] = None,
        dropout_rate: float = 0.3,
    ):
        """
        Initialize the fraud detection model.

        Args:
            input_features: Number of input features
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout probability for regularization
        """
        super().__init__()

        if hidden_layers is None:
            hidden_layers = [64, 32, 16]

        self.input_features = input_features
        self.hidden_layers = hidden_layers
        self.dropout_rate = dropout_rate

        layers = []
        prev_size = input_features

        for i, hidden_size in enumerate(hidden_layers):
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

        self._initialize_weights()

        logger.info(
            f"FraudDetectionModel initialized: input={input_features}, "
            f"hidden={hidden_layers}, dropout={dropout_rate}"
        )

    def _initialize_weights(self) -> None:
        """Initialize weights using Xavier/Glorot initialization."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.

        Args:
            x: Input tensor of shape (batch_size, input_features)

        Returns:
            Output tensor of shape (batch_size, 1) with fraud probability
        """
        return self.network(x)

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """
        Make binary predictions.

        Args:
            x: Input tensor
            threshold: Classification threshold

        Returns:
            Binary predictions (0 or 1)
        """
        self.eval()
        with torch.no_grad():
            probabilities = self.forward(x)
            predictions = (probabilities >= threshold).float()
        return predictions

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get probability predictions.

        Args:
            x: Input tensor

        Returns:
            Fraud probabilities
        """
        self.eval()
        with torch.no_grad():
            return self.forward(x)

    def get_model_config(self) -> Dict[str, Any]:
        """
        Get model configuration for reproducibility.

        Returns:
            Dictionary with model configuration
        """
        return {
            "input_features": self.input_features,
            "hidden_layers": self.hidden_layers,
            "dropout_rate": self.dropout_rate,
            "architecture": str(self.network),
            "total_parameters": sum(p.numel() for p in self.parameters()),
            "trainable_parameters": sum(
                p.numel() for p in self.parameters() if p.requires_grad
            ),
        }

    def save(self, filepath: str, include_config: bool = True) -> None:
        """
        Save model to disk.

        Args:
            filepath: Path to save the model
            include_config: Whether to include model configuration
        """
        save_dict = {"state_dict": self.state_dict()}

        if include_config:
            save_dict["config"] = self.get_model_config()

        torch.save(save_dict, filepath)
        logger.info(f"Model saved to {filepath}")

    @classmethod
    def load(cls, filepath: str, device: Optional[str] = None) -> "FraudDetectionModel":
        """
        Load model from disk.

        Args:
            filepath: Path to the saved model
            device: Device to load model to ('cpu' or 'cuda')

        Returns:
            Loaded FraudDetectionModel instance
        """
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        checkpoint = torch.load(filepath, map_location=device)

        if "config" in checkpoint:
            config = checkpoint["config"]
            model = cls(
                input_features=config["input_features"],
                hidden_layers=config["hidden_layers"],
                dropout_rate=config["dropout_rate"],
            )
        else:
            model = cls()

        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)
        model.eval()

        logger.info(f"Model loaded from {filepath}")
        return model


class FraudDetectionModelWithAttention(FraudDetectionModel):
    """
    Enhanced fraud detection model with attention mechanism.

    Adds self-attention to capture feature interactions more effectively.
    """

    def __init__(
        self,
        input_features: int = 30,
        hidden_layers: Optional[List[int]] = None,
        dropout_rate: float = 0.3,
        attention_heads: int = 4,
    ):
        """
        Initialize model with attention.

        Args:
            input_features: Number of input features
            hidden_layers: List of hidden layer sizes
            dropout_rate: Dropout probability
            attention_heads: Number of attention heads
        """
        super().__init__(
            input_features=input_features,
            hidden_layers=hidden_layers,
            dropout_rate=dropout_rate,
        )

        self.attention_heads = attention_heads

        self.attention = nn.MultiheadAttention(
            embed_dim=input_features,
            num_heads=attention_heads,
            dropout=dropout_rate,
            batch_first=True,
        )

        self.attention_norm = nn.LayerNorm(input_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with attention mechanism.

        Args:
            x: Input tensor of shape (batch_size, input_features)

        Returns:
            Output tensor with fraud probability
        """
        x_reshaped = x.unsqueeze(1)

        attn_output, _ = self.attention(x_reshaped, x_reshaped, x_reshaped)
        attn_output = attn_output.squeeze(1)

        x_attended = self.attention_norm(x + attn_output)

        return self.network(x_attended)
