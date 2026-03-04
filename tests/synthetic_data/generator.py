"""
Synthetic test data generator for edge-case and robustness testing.

Generates datasets with:
- Missing values
- Extreme outliers
- Corrupted features
- Adversarial inputs
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class SyntheticDataGenerator:
    """
    Generates edge-case datasets for automated robustness testing.
    """

    def __init__(self, n_features: int = 30, seed: Optional[int] = 42):
        self.n_features = n_features
        self.rng = np.random.default_rng(seed)

    def generate_missing_values(
        self,
        n_samples: int = 100,
        missing_ratio: float = 0.1,
        strategy: str = "random",
    ) -> np.ndarray:
        """
        Generate data with missing values (represented as NaN).

        Args:
            n_samples: Number of samples
            missing_ratio: Fraction of values to make missing
            strategy: 'random' or 'column' (entire columns)
        """
        data = self.rng.standard_normal((n_samples, self.n_features))
        n_missing = int(n_samples * self.n_features * missing_ratio)

        if strategy == "random":
            flat = data.flatten()
            idx = self.rng.choice(len(flat), n_missing, replace=False)
            flat[idx] = np.nan
            data = flat.reshape(n_samples, self.n_features)
        else:
            cols = self.rng.choice(self.n_features, int(self.n_features * missing_ratio) or 1)
            for c in cols:
                data[:, c] = np.nan

        return data.astype(np.float64)

    def generate_outliers(
        self,
        n_samples: int = 100,
        outlier_ratio: float = 0.05,
        magnitude: float = 100.0,
    ) -> np.ndarray:
        """
        Generate data with extreme outliers.

        Args:
            n_samples: Number of samples
            outlier_ratio: Fraction of values to replace with outliers
            magnitude: Outlier scale (multiplier of std)
        """
        data = self.rng.standard_normal((n_samples, self.n_features))
        n_outliers = int(n_samples * self.n_features * outlier_ratio)
        flat = data.flatten()
        idx = self.rng.choice(len(flat), n_outliers, replace=False)
        flat[idx] = self.rng.choice([-1, 1], n_outliers) * magnitude * np.abs(self.rng.standard_normal(n_outliers))
        return flat.reshape(n_samples, self.n_features).astype(np.float64)

    def generate_corrupted(
        self,
        n_samples: int = 100,
        corrupt_ratio: float = 0.02,
        corrupt_type: str = "zero",
    ) -> np.ndarray:
        """
        Generate data with corrupted features.

        Args:
            corrupt_type: 'zero', 'inf', 'neg_inf', 'wrong_type'
        """
        data = self.rng.standard_normal((n_samples, self.n_features)).astype(np.float64)
        n_corrupt = int(n_samples * self.n_features * corrupt_ratio)
        idx = np.unravel_index(
            self.rng.choice(n_samples * self.n_features, n_corrupt, replace=False),
            (n_samples, self.n_features),
        )

        if corrupt_type == "zero":
            data[idx] = 0
        elif corrupt_type == "inf":
            data[idx] = np.inf
        elif corrupt_type == "neg_inf":
            data[idx] = -np.inf
        elif corrupt_type == "negate":
            data[idx] = -data[idx] * 100

        return data

    def generate_adversarial(
        self,
        base: np.ndarray,
        epsilon: float = 0.1,
        method: str = "fgsm",
    ) -> np.ndarray:
        """
        Generate adversarial perturbations (simplified).

        Args:
            base: Base instances
            epsilon: Perturbation magnitude
            method: 'random', 'sign' (FGSM-like)
        """
        data = np.array(base, dtype=np.float64)
        noise = self.rng.standard_normal(data.shape)

        if method == "sign":
            noise = np.sign(noise)
        noise = noise * epsilon
        return data + noise

    def generate_edge_cases(self, n_samples: int = 50) -> Dict[str, np.ndarray]:
        """
        Generate a suite of edge-case datasets.

        Returns:
            Dict of dataset_name -> array
        """
        return {
            "missing_low": self.generate_missing_values(n_samples, 0.05),
            "missing_high": self.generate_missing_values(n_samples, 0.2),
            "outliers": self.generate_outliers(n_samples, 0.05, 50),
            "outliers_extreme": self.generate_outliers(n_samples, 0.1, 1000),
            "corrupted_zeros": self.generate_corrupted(n_samples, 0.05, "zero"),
            "corrupted_inf": self.generate_corrupted(n_samples, 0.02, "inf"),
            "adversarial_small": self.generate_adversarial(
                self.rng.standard_normal((n_samples, self.n_features)),
                epsilon=0.01,
            ),
            "adversarial_large": self.generate_adversarial(
                self.rng.standard_normal((n_samples, self.n_features)),
                epsilon=0.5,
            ),
        }
