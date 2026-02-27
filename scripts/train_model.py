"""
Model training script for fraud detection.

Usage:
    python scripts/train_model.py --data data/creditcard.csv --output models/fraud_detection_model.pt
"""

import argparse
import json
import logging
import sys
from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.preprocessor import DataPreprocessor
from src.data.feature_engineering import FeatureEngineer
from src.model.fraud_detector import FraudDetectionModel
from src.model.trainer import ModelTrainer
from validation.data_validator import DataValidator
from validation.quality_gates import QualityGateValidator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train fraud detection model")
    parser.add_argument(
        "--data",
        type=str,
        default="data/creditcard.csv",
        help="Path to training data CSV",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/fraud_detection_model.pt",
        help="Path to save trained model",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Training batch size",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
        help="Learning rate",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--validate-quality",
        action="store_true",
        help="Validate quality gates after training",
    )
    parser.add_argument(
        "--save-baseline",
        action="store_true",
        help="Save metrics as new baseline",
    )
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()

    logger.info("=" * 60)
    logger.info("CQC Fraud Detection Model Training")
    logger.info("=" * 60)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    logger.info("Loading and validating data...")
    if not Path(args.data).exists():
        logger.info("Training data not found. Creating synthetic data for demonstration...")
        n_samples = 5000
        data = {f"V{i}": np.random.randn(n_samples) for i in range(1, 29)}
        data["Amount"] = np.abs(np.random.exponential(scale=100, size=n_samples))
        data["Class"] = np.random.choice([0, 1], size=n_samples, p=[0.998, 0.002])
        df = pd.DataFrame(data)
    else:
        df = pd.read_csv(args.data)

    validator = DataValidator()
    validation_result = validator.validate(df)

    if not validation_result.is_valid:
        logger.error(f"Data validation failed: {validation_result.errors}")
        sys.exit(1)

    logger.info(f"Data validation passed. {len(df)} samples loaded.")

    logger.info("Preprocessing data...")
    preprocessor = DataPreprocessor(random_seed=args.seed)
    df_cleaned = preprocessor.clean_data(df)
    X, y = preprocessor.extract_features_and_target(df_cleaned)
    X_normalized = preprocessor.normalize_features(X, fit=True)

    splits = preprocessor.split_data(X_normalized, y.values, test_size=0.2, validation_size=0.1)

    logger.info(f"Train: {len(splits['X_train'])}, Val: {len(splits['X_val'])}, Test: {len(splits['X_test'])}")

    logger.info("Initializing model...")
    model = FraudDetectionModel(
        input_features=X_normalized.shape[1],
        hidden_layers=[64, 32, 16],
        dropout_rate=0.3,
    )

    config = model.get_model_config()
    logger.info(f"Model parameters: {config['total_parameters']:,}")

    logger.info("Training model...")
    trainer = ModelTrainer(model, device="cpu", random_seed=args.seed)

    fraud_ratio = y.mean()
    class_weights = (1 - fraud_ratio, fraud_ratio)

    train_result = trainer.train(
        X_train=splits["X_train"],
        y_train=splits["y_train"],
        X_val=splits["X_val"],
        y_val=splits["y_val"],
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        early_stopping_patience=5,
        class_weights=class_weights,
    )

    logger.info(f"Training completed in {train_result['training_time_seconds']:.2f}s")
    logger.info(f"Epochs trained: {train_result['epochs_trained']}")

    logger.info("Evaluating model...")
    eval_result = trainer.evaluate(splits["X_test"], splits["y_test"])
    metrics = eval_result["metrics"]

    logger.info("\nTest Metrics:")
    logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
    logger.info(f"  Precision: {metrics['precision']:.4f}")
    logger.info(f"  Recall:    {metrics['recall']:.4f}")
    logger.info(f"  F1 Score:  {metrics['f1_score']:.4f}")
    logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
    logger.info(f"  Avg Inference Time: {eval_result['average_inference_time_ms']:.2f}ms")

    if args.validate_quality:
        logger.info("\nValidating quality gates...")
        qg_validator = QualityGateValidator(
            minimum_accuracy=0.90,
            minimum_f1_score=0.85,
            minimum_roc_auc=0.92,
        )

        all_metrics = {
            **metrics,
            "average_inference_time_ms": eval_result["average_inference_time_ms"],
        }

        qg_report = qg_validator.validate(all_metrics, model_version="training")

        logger.info(f"\nQuality Gates: {'PASSED' if qg_report.all_passed else 'FAILED'}")
        for result in qg_report.results:
            status = "✓" if result.passed else "✗"
            logger.info(f"  {status} {result.gate_name}: {result.message}")

        if not qg_report.all_passed:
            logger.error("Quality gates failed. Model not saved.")
            sys.exit(1)

    logger.info(f"\nSaving model to {args.output}...")
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(output_path))

    scaler_path = output_path.parent / "scaler.pkl"
    preprocessor.save_scaler(str(scaler_path))

    if args.save_baseline:
        baseline_path = Path("config/baseline_metrics.json")
        baseline_path.parent.mkdir(parents=True, exist_ok=True)

        baseline_data = {
            "model_version": "1.0.0",
            "timestamp": datetime.utcnow().isoformat(),
            "metrics": {
                **metrics,
                "average_inference_time_ms": eval_result["average_inference_time_ms"],
            },
            "dataset_info": {
                "training_samples": len(splits["X_train"]),
                "validation_samples": len(splits["X_val"]),
                "test_samples": len(splits["X_test"]),
                "fraud_ratio": float(fraud_ratio),
            },
            "quality_thresholds": {
                "minimum_accuracy": 0.90,
                "minimum_f1_score": 0.85,
                "minimum_roc_auc": 0.92,
                "regression_threshold": 0.02,
            },
        }

        with open(baseline_path, "w") as f:
            json.dump(baseline_data, f, indent=2)

        logger.info(f"Baseline metrics saved to {baseline_path}")

    logger.info("\n" + "=" * 60)
    logger.info("Training completed successfully!")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
