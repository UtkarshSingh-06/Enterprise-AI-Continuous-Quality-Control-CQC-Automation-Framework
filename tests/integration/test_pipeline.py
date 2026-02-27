"""
Integration tests for the complete ML pipeline.

Tests the full flow from data → preprocessing → model → prediction.
"""

import numpy as np
import pandas as pd
import pytest
import tempfile
import os

from src.data.preprocessor import DataPreprocessor
from src.data.feature_engineering import FeatureEngineer
from src.model.fraud_detector import FraudDetectionModel
from src.model.trainer import ModelTrainer
from src.model.inference import ModelInference
from validation.data_validator import DataValidator
from validation.quality_gates import QualityGateValidator
from validation.drift_detector import DriftDetector


class TestEndToEndPipeline:
    """Integration tests for the complete ML pipeline."""

    @pytest.fixture
    def synthetic_dataset(self):
        """Create a synthetic dataset for testing."""
        np.random.seed(42)
        n_samples = 500

        data = {f"V{i}": np.random.randn(n_samples) for i in range(1, 29)}
        data["Amount"] = np.abs(np.random.exponential(scale=100, size=n_samples))

        y = np.zeros(n_samples)
        fraud_indices = np.random.choice(n_samples, size=int(n_samples * 0.02), replace=False)
        y[fraud_indices] = 1
        data["Class"] = y

        return pd.DataFrame(data)

    def test_data_validation_to_preprocessing(self, synthetic_dataset):
        """Test data flows from validation to preprocessing."""
        validator = DataValidator()
        result = validator.validate(synthetic_dataset)

        assert result.is_valid, f"Validation failed: {result.errors}"

        preprocessor = DataPreprocessor(random_seed=42)
        cleaned = preprocessor.clean_data(synthetic_dataset)
        X, y = preprocessor.extract_features_and_target(cleaned)
        X_normalized = preprocessor.normalize_features(X, fit=True)

        assert X_normalized.shape[0] == len(y)
        assert not np.isnan(X_normalized).any()

    def test_preprocessing_to_training(self, synthetic_dataset):
        """Test data flows from preprocessing to training."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(synthetic_dataset)
        X_normalized = preprocessor.normalize_features(X, fit=True)

        splits = preprocessor.split_data(X_normalized, y.values)

        model = FraudDetectionModel(
            input_features=X_normalized.shape[1],
            hidden_layers=[32, 16],
            dropout_rate=0.2,
        )

        trainer = ModelTrainer(model, device="cpu", random_seed=42)
        result = trainer.train(
            X_train=splits["X_train"],
            y_train=splits["y_train"],
            X_val=splits["X_val"],
            y_val=splits["y_val"],
            epochs=3,
            batch_size=32,
        )

        assert result["epochs_trained"] > 0
        assert result["best_metrics"] is not None

    def test_training_to_evaluation(self, synthetic_dataset):
        """Test model evaluation after training."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(synthetic_dataset)
        X_normalized = preprocessor.normalize_features(X, fit=True)
        splits = preprocessor.split_data(X_normalized, y.values)

        model = FraudDetectionModel(
            input_features=X_normalized.shape[1],
            hidden_layers=[32, 16],
        )

        trainer = ModelTrainer(model, device="cpu")
        trainer.train(
            X_train=splits["X_train"],
            y_train=splits["y_train"],
            X_val=splits["X_val"],
            y_val=splits["y_val"],
            epochs=3,
            batch_size=32,
        )

        eval_result = trainer.evaluate(splits["X_test"], splits["y_test"])

        assert "metrics" in eval_result
        assert "accuracy" in eval_result["metrics"]
        assert 0 <= eval_result["metrics"]["accuracy"] <= 1

    def test_evaluation_to_quality_gates(self, synthetic_dataset):
        """Test quality gates validation after evaluation."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(synthetic_dataset)
        X_normalized = preprocessor.normalize_features(X, fit=True)
        splits = preprocessor.split_data(X_normalized, y.values)

        model = FraudDetectionModel(
            input_features=X_normalized.shape[1],
            hidden_layers=[32, 16],
        )

        trainer = ModelTrainer(model, device="cpu")
        trainer.train(
            X_train=splits["X_train"],
            y_train=splits["y_train"],
            X_val=splits["X_val"],
            y_val=splits["y_val"],
            epochs=5,
            batch_size=32,
        )

        eval_result = trainer.evaluate(splits["X_test"], splits["y_test"])

        validator = QualityGateValidator(
            minimum_accuracy=0.5,
            minimum_f1_score=0.1,
            minimum_roc_auc=0.5,
        )

        report = validator.validate(eval_result["metrics"])

        assert isinstance(report.all_passed, bool)
        assert len(report.results) > 0

    def test_model_save_load_inference(self, synthetic_dataset, temp_directory):
        """Test full cycle: train → save → load → inference."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(synthetic_dataset)
        X_normalized = preprocessor.normalize_features(X, fit=True)
        splits = preprocessor.split_data(X_normalized, y.values)

        model = FraudDetectionModel(
            input_features=X_normalized.shape[1],
            hidden_layers=[32, 16],
        )

        trainer = ModelTrainer(model, device="cpu")
        trainer.train(
            X_train=splits["X_train"],
            y_train=splits["y_train"],
            X_val=splits["X_val"],
            y_val=splits["y_val"],
            epochs=3,
            batch_size=32,
        )

        model_path = os.path.join(temp_directory, "model.pt")
        model.save(model_path)

        inference = ModelInference(model_path=model_path)

        sample = splits["X_test"][0]
        result = inference.predict(sample)

        assert "prediction" in result
        assert result["prediction"] in [0, 1]

    def test_feature_engineering_integration(self, synthetic_dataset):
        """Test feature engineering integrates with pipeline."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(synthetic_dataset)

        engineer = FeatureEngineer()
        X_engineered = engineer.fit_transform(X)

        assert len(X_engineered.columns) > len(X.columns)

        X_normalized = preprocessor.normalize_features(X_engineered, fit=True)

        assert X_normalized.shape[0] == len(y)

    def test_drift_detection_integration(self, synthetic_dataset):
        """Test drift detection integrates with pipeline."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(synthetic_dataset)
        X_normalized = preprocessor.normalize_features(X, fit=True)

        feature_names = list(X.columns)
        detector = DriftDetector(method="psi", psi_threshold=0.2)
        detector.fit(X_normalized, feature_names)

        report = detector.detect(X_normalized)

        assert not report.drift_detected

        shifted_data = X_normalized + 2
        report_shifted = detector.detect(shifted_data)

        assert report_shifted.drift_detected

    def test_complete_cqc_workflow(self, synthetic_dataset, temp_directory):
        """Test complete CQC workflow end-to-end."""
        validator = DataValidator()
        validation_result = validator.validate(synthetic_dataset)
        assert validation_result.is_valid

        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(synthetic_dataset)
        X_normalized = preprocessor.normalize_features(X, fit=True)
        splits = preprocessor.split_data(X_normalized, y.values)

        model = FraudDetectionModel(
            input_features=X_normalized.shape[1],
            hidden_layers=[32, 16],
        )

        trainer = ModelTrainer(model, device="cpu")
        train_result = trainer.train(
            X_train=splits["X_train"],
            y_train=splits["y_train"],
            X_val=splits["X_val"],
            y_val=splits["y_val"],
            epochs=5,
            batch_size=32,
        )

        eval_result = trainer.evaluate(splits["X_test"], splits["y_test"])

        qg_validator = QualityGateValidator(
            minimum_accuracy=0.5,
            minimum_f1_score=0.1,
            minimum_roc_auc=0.5,
        )
        qg_report = qg_validator.validate(eval_result["metrics"])

        drift_detector = DriftDetector()
        drift_detector.fit(splits["X_train"], preprocessor.feature_names)
        drift_report = drift_detector.detect(splits["X_test"])

        model_path = os.path.join(temp_directory, "model.pt")
        model.save(model_path)

        inference = ModelInference(model_path=model_path)
        pred_result = inference.predict(splits["X_test"][0])

        assert validation_result.is_valid
        assert train_result["epochs_trained"] > 0
        assert "accuracy" in eval_result["metrics"]
        assert len(qg_report.results) > 0
        assert isinstance(drift_report.drift_detected, bool)
        assert pred_result["prediction"] in [0, 1]


class TestPipelineReproducibility:
    """Test pipeline reproducibility."""

    def test_training_reproducibility(self, sample_dataframe):
        """Test that training produces same results with same seed."""
        preprocessor = DataPreprocessor(random_seed=42)
        X, y = preprocessor.extract_features_and_target(sample_dataframe)
        X_normalized = preprocessor.normalize_features(X, fit=True)
        splits = preprocessor.split_data(X_normalized, y.values)

        results = []
        for _ in range(2):
            model = FraudDetectionModel(
                input_features=X_normalized.shape[1],
                hidden_layers=[16],
            )

            trainer = ModelTrainer(model, device="cpu", random_seed=42)
            result = trainer.train(
                X_train=splits["X_train"],
                y_train=splits["y_train"],
                X_val=splits["X_val"],
                y_val=splits["y_val"],
                epochs=2,
                batch_size=32,
            )
            results.append(result)

        assert abs(results[0]["final_train_loss"] - results[1]["final_train_loss"]) < 0.01

    def test_inference_reproducibility(self, temp_model_path, sample_features):
        """Test that inference produces consistent results."""
        inference = ModelInference(model_path=temp_model_path)

        sample = sample_features[0]
        results = [inference.predict(sample) for _ in range(5)]

        probabilities = [r["probability"] for r in results]
        assert all(p == probabilities[0] for p in probabilities)
