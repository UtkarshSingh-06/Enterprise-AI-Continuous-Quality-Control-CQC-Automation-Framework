"""
AWS CloudWatch integration for monitoring.

Provides metrics publishing and log streaming to CloudWatch
for production monitoring and alerting.
"""

import logging
import os
from typing import Dict, Any, Optional, List
from datetime import datetime

logger = logging.getLogger(__name__)

try:
    import boto3
    from botocore.exceptions import ClientError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False
    logger.warning("boto3 not available, CloudWatch features disabled")


class CloudWatchMetrics:
    """
    Publishes custom metrics to AWS CloudWatch.

    Tracks model performance, inference latency, and system health.
    """

    def __init__(
        self,
        namespace: str = "CQC/FraudDetection",
        region: Optional[str] = None,
    ):
        """
        Initialize CloudWatch metrics publisher.

        Args:
            namespace: CloudWatch metrics namespace
            region: AWS region (defaults to AWS_REGION env var)
        """
        self.namespace = namespace
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self._client = None
        self._enabled = BOTO3_AVAILABLE and os.getenv("CLOUDWATCH_ENABLED", "true").lower() == "true"

        if self._enabled:
            self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize the CloudWatch client."""
        try:
            self._client = boto3.client("cloudwatch", region_name=self.region)
            logger.info(f"CloudWatch client initialized for region {self.region}")
        except Exception as e:
            logger.error(f"Failed to initialize CloudWatch client: {e}")
            self._enabled = False

    def publish_metric(
        self,
        metric_name: str,
        value: float,
        unit: str = "None",
        dimensions: Optional[Dict[str, str]] = None,
    ) -> bool:
        """
        Publish a single metric to CloudWatch.

        Args:
            metric_name: Name of the metric
            value: Metric value
            unit: Metric unit (Count, Milliseconds, Percent, etc.)
            dimensions: Optional dimensions for the metric

        Returns:
            True if published successfully
        """
        if not self._enabled:
            return False

        try:
            metric_data = {
                "MetricName": metric_name,
                "Value": value,
                "Unit": unit,
                "Timestamp": datetime.utcnow(),
            }

            if dimensions:
                metric_data["Dimensions"] = [
                    {"Name": k, "Value": v} for k, v in dimensions.items()
                ]

            self._client.put_metric_data(
                Namespace=self.namespace,
                MetricData=[metric_data],
            )

            logger.debug(f"Published metric {metric_name}={value}")
            return True

        except ClientError as e:
            logger.error(f"Failed to publish metric {metric_name}: {e}")
            return False

    def publish_inference_metrics(
        self,
        inference_time_ms: float,
        prediction: int,
        confidence: float,
        model_version: str = "1.0.0",
    ) -> None:
        """
        Publish inference-related metrics.

        Args:
            inference_time_ms: Inference time in milliseconds
            prediction: Prediction result (0 or 1)
            confidence: Prediction confidence
            model_version: Model version
        """
        dimensions = {"ModelVersion": model_version}

        self.publish_metric(
            "InferenceTime",
            inference_time_ms,
            unit="Milliseconds",
            dimensions=dimensions,
        )

        self.publish_metric(
            "PredictionCount",
            1,
            unit="Count",
            dimensions={**dimensions, "Class": str(prediction)},
        )

        self.publish_metric(
            "PredictionConfidence",
            confidence * 100,
            unit="Percent",
            dimensions=dimensions,
        )

    def publish_batch_metrics(
        self,
        batch_size: int,
        fraud_count: int,
        total_time_ms: float,
    ) -> None:
        """
        Publish batch prediction metrics.

        Args:
            batch_size: Number of samples in batch
            fraud_count: Number of fraud predictions
            total_time_ms: Total processing time
        """
        self.publish_metric("BatchSize", batch_size, unit="Count")
        self.publish_metric("BatchFraudCount", fraud_count, unit="Count")
        self.publish_metric("BatchProcessingTime", total_time_ms, unit="Milliseconds")
        self.publish_metric(
            "FraudRate",
            (fraud_count / batch_size) * 100 if batch_size > 0 else 0,
            unit="Percent",
        )

    def publish_model_metrics(
        self,
        accuracy: float,
        f1_score: float,
        roc_auc: float,
        model_version: str,
    ) -> None:
        """
        Publish model performance metrics.

        Args:
            accuracy: Model accuracy
            f1_score: Model F1 score
            roc_auc: Model ROC-AUC
            model_version: Model version
        """
        dimensions = {"ModelVersion": model_version}

        self.publish_metric("Accuracy", accuracy * 100, unit="Percent", dimensions=dimensions)
        self.publish_metric("F1Score", f1_score * 100, unit="Percent", dimensions=dimensions)
        self.publish_metric("ROCAUC", roc_auc * 100, unit="Percent", dimensions=dimensions)

    def publish_drift_metrics(
        self,
        drift_detected: bool,
        drift_score: float,
        features_with_drift: int,
    ) -> None:
        """
        Publish data drift metrics.

        Args:
            drift_detected: Whether drift was detected
            drift_score: Overall drift score
            features_with_drift: Number of features with drift
        """
        self.publish_metric("DriftDetected", 1 if drift_detected else 0, unit="Count")
        self.publish_metric("DriftScore", drift_score, unit="None")
        self.publish_metric("FeaturesWithDrift", features_with_drift, unit="Count")

    def publish_health_metrics(
        self,
        status: str,
        uptime_seconds: float,
        memory_usage_mb: Optional[float] = None,
    ) -> None:
        """
        Publish service health metrics.

        Args:
            status: Service status
            uptime_seconds: Service uptime
            memory_usage_mb: Optional memory usage
        """
        status_value = 1 if status == "healthy" else 0
        self.publish_metric("ServiceHealth", status_value, unit="Count")
        self.publish_metric("Uptime", uptime_seconds, unit="Seconds")

        if memory_usage_mb is not None:
            self.publish_metric("MemoryUsage", memory_usage_mb, unit="Megabytes")


class CloudWatchLogs:
    """
    Streams logs to AWS CloudWatch Logs.

    Provides structured logging for production monitoring.
    """

    def __init__(
        self,
        log_group: str = "cqc-fraud-detection",
        log_stream_prefix: str = "api",
        region: Optional[str] = None,
    ):
        """
        Initialize CloudWatch Logs streamer.

        Args:
            log_group: CloudWatch log group name
            log_stream_prefix: Prefix for log stream names
            region: AWS region
        """
        self.log_group = log_group
        self.log_stream_prefix = log_stream_prefix
        self.region = region or os.getenv("AWS_REGION", "us-east-1")
        self._client = None
        self._enabled = BOTO3_AVAILABLE

        if self._enabled:
            self._initialize_client()

    def _initialize_client(self) -> None:
        """Initialize CloudWatch Logs client."""
        try:
            self._client = boto3.client("logs", region_name=self.region)
            logger.info("CloudWatch Logs client initialized")
        except Exception as e:
            logger.error(f"Failed to initialize CloudWatch Logs client: {e}")
            self._enabled = False

    def create_log_stream(self, stream_name: str) -> bool:
        """
        Create a new log stream.

        Args:
            stream_name: Name of the log stream

        Returns:
            True if created successfully
        """
        if not self._enabled:
            return False

        try:
            self._client.create_log_stream(
                logGroupName=self.log_group,
                logStreamName=f"{self.log_stream_prefix}-{stream_name}",
            )
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] != "ResourceAlreadyExistsException":
                logger.error(f"Failed to create log stream: {e}")
                return False
            return True

    def put_log_event(self, stream_name: str, message: str) -> bool:
        """
        Put a log event to CloudWatch.

        Args:
            stream_name: Log stream name
            message: Log message

        Returns:
            True if logged successfully
        """
        if not self._enabled:
            return False

        try:
            self._client.put_log_events(
                logGroupName=self.log_group,
                logStreamName=f"{self.log_stream_prefix}-{stream_name}",
                logEvents=[
                    {
                        "timestamp": int(datetime.utcnow().timestamp() * 1000),
                        "message": message,
                    }
                ],
            )
            return True
        except ClientError as e:
            logger.error(f"Failed to put log event: {e}")
            return False
