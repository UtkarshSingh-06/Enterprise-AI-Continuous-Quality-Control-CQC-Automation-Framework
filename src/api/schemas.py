"""
Pydantic schemas for API request/response validation.

Provides type-safe data models for all API endpoints with
comprehensive validation rules.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime

from pydantic import BaseModel, Field, validator


class FeatureInput(BaseModel):
    """Input schema for a single feature set."""

    V1: float = Field(..., description="PCA transformed feature V1")
    V2: float = Field(..., description="PCA transformed feature V2")
    V3: float = Field(..., description="PCA transformed feature V3")
    V4: float = Field(..., description="PCA transformed feature V4")
    V5: float = Field(..., description="PCA transformed feature V5")
    V6: float = Field(..., description="PCA transformed feature V6")
    V7: float = Field(..., description="PCA transformed feature V7")
    V8: float = Field(..., description="PCA transformed feature V8")
    V9: float = Field(..., description="PCA transformed feature V9")
    V10: float = Field(..., description="PCA transformed feature V10")
    V11: float = Field(..., description="PCA transformed feature V11")
    V12: float = Field(..., description="PCA transformed feature V12")
    V13: float = Field(..., description="PCA transformed feature V13")
    V14: float = Field(..., description="PCA transformed feature V14")
    V15: float = Field(..., description="PCA transformed feature V15")
    V16: float = Field(..., description="PCA transformed feature V16")
    V17: float = Field(..., description="PCA transformed feature V17")
    V18: float = Field(..., description="PCA transformed feature V18")
    V19: float = Field(..., description="PCA transformed feature V19")
    V20: float = Field(..., description="PCA transformed feature V20")
    V21: float = Field(..., description="PCA transformed feature V21")
    V22: float = Field(..., description="PCA transformed feature V22")
    V23: float = Field(..., description="PCA transformed feature V23")
    V24: float = Field(..., description="PCA transformed feature V24")
    V25: float = Field(..., description="PCA transformed feature V25")
    V26: float = Field(..., description="PCA transformed feature V26")
    V27: float = Field(..., description="PCA transformed feature V27")
    V28: float = Field(..., description="PCA transformed feature V28")
    Amount: float = Field(..., ge=0, description="Transaction amount")

    def to_array(self) -> List[float]:
        """Convert to feature array in correct order."""
        return [
            self.V1, self.V2, self.V3, self.V4, self.V5, self.V6, self.V7,
            self.V8, self.V9, self.V10, self.V11, self.V12, self.V13, self.V14,
            self.V15, self.V16, self.V17, self.V18, self.V19, self.V20, self.V21,
            self.V22, self.V23, self.V24, self.V25, self.V26, self.V27, self.V28,
            self.Amount
        ]

    class Config:
        json_schema_extra = {
            "example": {
                "V1": -1.3598071336738,
                "V2": -0.0727811733098497,
                "V3": 2.53634673796914,
                "V4": 1.37815522427443,
                "V5": -0.338320769942518,
                "V6": 0.462387777762292,
                "V7": 0.239598554061257,
                "V8": 0.0986979012610507,
                "V9": 0.363786969611213,
                "V10": 0.0907941719789316,
                "V11": -0.551599533260813,
                "V12": -0.617800855762348,
                "V13": -0.991389847235408,
                "V14": -0.311169353699879,
                "V15": 1.46817697209427,
                "V16": -0.470400525259478,
                "V17": 0.207971241929242,
                "V18": 0.0257905801985591,
                "V19": 0.403992960255733,
                "V20": 0.251412098239705,
                "V21": -0.018306777944153,
                "V22": 0.277837575558899,
                "V23": -0.110473910188767,
                "V24": 0.0669280749146731,
                "V25": 0.128539358273528,
                "V26": -0.189114843888824,
                "V27": 0.133558376740387,
                "V28": -0.0210530534538215,
                "Amount": 149.62,
            }
        }


class SimplifiedFeatureInput(BaseModel):
    """Simplified input with raw feature array."""

    features: List[float] = Field(
        ..., min_length=29, max_length=30, description="Feature array (29-30 values)"
    )

    @validator("features")
    def validate_features(cls, v):
        if any(not isinstance(x, (int, float)) for x in v):
            raise ValueError("All features must be numeric")
        return v


class BatchPredictionInput(BaseModel):
    """Input schema for batch predictions."""

    samples: List[SimplifiedFeatureInput] = Field(
        ..., min_length=1, max_length=100, description="List of samples to predict"
    )


class PredictionResponse(BaseModel):
    """Response schema for single prediction."""

    prediction: int = Field(..., ge=0, le=1, description="Binary prediction (0 or 1)")
    probability: float = Field(..., ge=0, le=1, description="Fraud probability")
    is_fraud: bool = Field(..., description="Whether transaction is classified as fraud")
    confidence: float = Field(..., ge=0, le=1, description="Prediction confidence")
    threshold: float = Field(..., description="Classification threshold used")
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")
    timestamp: str = Field(..., description="Prediction timestamp")

    class Config:
        json_schema_extra = {
            "example": {
                "prediction": 0,
                "probability": 0.0234,
                "is_fraud": False,
                "confidence": 0.9766,
                "threshold": 0.5,
                "inference_time_ms": 2.34,
                "timestamp": "2024-01-15T10:30:00.000000",
            }
        }


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""

    predictions: List[int] = Field(..., description="List of binary predictions")
    probabilities: List[float] = Field(..., description="List of fraud probabilities")
    fraud_count: int = Field(..., description="Number of fraud detections")
    batch_size: int = Field(..., description="Number of samples processed")
    inference_time_ms: float = Field(..., description="Total inference time")
    average_time_per_sample_ms: float = Field(..., description="Average time per sample")
    timestamp: str = Field(..., description="Prediction timestamp")


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str = Field(..., description="Service status")
    model_loaded: bool = Field(..., description="Whether model is loaded")
    device: str = Field(..., description="Compute device")
    threshold: float = Field(..., description="Classification threshold")
    version: str = Field(..., description="API version")
    uptime_seconds: float = Field(..., description="Service uptime")
    inference_test: Optional[str] = Field(None, description="Inference test result")


class StatisticsResponse(BaseModel):
    """Inference statistics response schema."""

    total_predictions: int = Field(..., description="Total predictions made")
    total_inference_time_ms: Optional[float] = Field(
        None, description="Total inference time"
    )
    average_inference_time_ms: Optional[float] = Field(
        None, description="Average inference time"
    )
    confidence_statistics: Optional[Dict[str, float]] = Field(
        None, description="Confidence distribution statistics"
    )


class ErrorResponse(BaseModel):
    """Error response schema."""

    error: str = Field(..., description="Error message")
    detail: Optional[str] = Field(None, description="Detailed error information")
    timestamp: str = Field(..., description="Error timestamp")

    class Config:
        json_schema_extra = {
            "example": {
                "error": "Prediction failed",
                "detail": "Invalid input features",
                "timestamp": "2024-01-15T10:30:00.000000",
            }
        }


class MetricsResponse(BaseModel):
    """Model metrics response schema."""

    accuracy: float = Field(..., description="Model accuracy")
    precision: float = Field(..., description="Model precision")
    recall: float = Field(..., description="Model recall")
    f1_score: float = Field(..., description="Model F1 score")
    roc_auc: float = Field(..., description="Model ROC-AUC")
    model_version: str = Field(..., description="Model version")
    last_updated: str = Field(..., description="Metrics last updated")


class DriftReportResponse(BaseModel):
    """Data drift report response schema."""

    drift_detected: bool = Field(..., description="Whether drift was detected")
    drift_score: float = Field(..., description="Overall drift score")
    feature_drift_scores: Dict[str, float] = Field(
        ..., description="Per-feature drift scores"
    )
    threshold: float = Field(..., description="Drift detection threshold")
    method: str = Field(..., description="Drift detection method used")
    timestamp: str = Field(..., description="Report timestamp")
