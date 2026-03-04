"""
FastAPI main application for Fraud Detection API.

Production-grade API with health checks, structured logging,
and comprehensive error handling.
"""

import logging
import os
import time
from datetime import datetime
from typing import Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response

from src.api.schemas import (
    FeatureInput,
    SimplifiedFeatureInput,
    BatchPredictionInput,
    PredictionResponse,
    BatchPredictionResponse,
    HealthResponse,
    StatisticsResponse,
    ErrorResponse,
)
from src.model.inference import ModelInference
from src.utils.logging_config import setup_logging, get_structured_logger

try:
    from src.monitoring.prometheus_metrics import (
        generate_metrics,
        increment_prediction_total,
        increment_errors_total,
        observe_inference_latency,
        observe_request_latency,
        set_prediction_confidence,
        set_health_status,
        is_available as prometheus_available,
    )
except ImportError:
    prometheus_available = lambda: False
    generate_metrics = lambda: (b"# Prometheus not installed\n", "text/plain")
    increment_prediction_total = lambda *a: None
    increment_errors_total = lambda *a: None
    observe_inference_latency = lambda *a: None
    observe_request_latency = lambda *a, **k: None
    set_prediction_confidence = lambda *a: None
    set_health_status = lambda *a: None

setup_logging()
logger = get_structured_logger(__name__)

inference_engine: Optional[ModelInference] = None
start_time: float = time.time()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager for startup and shutdown."""
    global inference_engine, start_time

    start_time = time.time()
    logger.info("Starting Fraud Detection API")

    model_path = os.getenv("MODEL_PATH", "models/fraud_detection_model.pt")

    try:
        inference_engine = ModelInference(device="cpu")

        if os.path.exists(model_path):
            inference_engine.load_model(model_path)
            logger.info("Model loaded successfully", model_path=model_path)
        else:
            logger.warning(
                "Model file not found, running in demo mode",
                model_path=model_path,
            )
    except Exception as e:
        logger.error("Failed to initialize inference engine", error=str(e))

    yield

    logger.info("Shutting down Fraud Detection API")


app = FastAPI(
    title="CQC Fraud Detection API",
    description="Enterprise-grade fraud detection service with continuous quality control",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log all incoming requests with timing and record Prometheus metrics."""
    request_start = time.time()
    response = await call_next(request)
    duration_s = time.time() - request_start
    duration_ms = duration_s * 1000

    if prometheus_available():
        observe_request_latency(
            path=request.url.path or "/",
            method=request.method,
            latency_seconds=duration_s,
        )
        if response.status_code >= 500:
            increment_errors_total("server_error")
        elif response.status_code >= 400:
            increment_errors_total("client_error")

    logger.info(
        "Request processed",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        duration_ms=round(duration_ms, 2),
    )

    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler for unhandled errors."""
    increment_errors_total("unhandled_exception")
    logger.error(
        "Unhandled exception",
        path=request.url.path,
        error=str(exc),
        error_type=type(exc).__name__,
    )

    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "Internal server error",
            "detail": str(exc) if os.getenv("DEBUG", "false").lower() == "true" else None,
            "timestamp": datetime.utcnow().isoformat(),
        },
    )


@app.get("/", tags=["Root"])
async def root():
    """Root endpoint with API information."""
    return {
        "name": "CQC Fraud Detection API",
        "version": "1.0.0",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Health"],
    summary="Health check endpoint",
)
async def health_check():
    """
    Perform health check on the API service.

    Returns service status, model status, and basic diagnostics.
    """
    global inference_engine, start_time

    uptime = time.time() - start_time

    if inference_engine is None:
        return HealthResponse(
            status="degraded",
            model_loaded=False,
            device="unknown",
            threshold=0.5,
            version="1.0.0",
            uptime_seconds=uptime,
            inference_test="skipped",
        )

    health = inference_engine.health_check()

    if prometheus_available():
        set_health_status(1 if health.get("status") == "healthy" else 0)

    return HealthResponse(
        status=health.get("status", "unknown"),
        model_loaded=health.get("model_loaded", False),
        device=health.get("device", "unknown"),
        threshold=health.get("threshold", 0.5),
        version="1.0.0",
        uptime_seconds=uptime,
        inference_test=health.get("inference_test"),
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={400: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
    tags=["Prediction"],
    summary="Make a fraud prediction",
)
async def predict(features: FeatureInput):
    """
    Make a single fraud prediction.

    Accepts transaction features and returns fraud probability
    with classification result.
    """
    global inference_engine

    if inference_engine is None or not inference_engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Service is starting up or in demo mode.",
        )

    try:
        feature_array = features.to_array()
        result = inference_engine.predict(feature_array)

        if prometheus_available():
            increment_prediction_total("fraud" if result["prediction"] == 1 else "legitimate")
            observe_inference_latency(result["inference_time_ms"] / 1000)
            set_prediction_confidence(result["confidence"])

        logger.info(
            "Prediction made",
            prediction=result["prediction"],
            probability=round(result["probability"], 4),
            inference_time_ms=round(result["inference_time_ms"], 2),
        )

        return PredictionResponse(**result)

    except ValueError as e:
        increment_errors_total("invalid_input")
        logger.warning("Invalid input", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        increment_errors_total("prediction_failed")
        logger.error("Prediction failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        )


@app.get(
    "/metrics",
    tags=["Monitoring"],
    summary="Prometheus metrics endpoint",
    include_in_schema=False,
)
async def prometheus_metrics():
    """
    Expose Prometheus metrics for scraping.

    Returns metrics in Prometheus exposition format.
    """
    metrics_bytes, content_type = generate_metrics()
    return Response(content=metrics_bytes, media_type=content_type)


@app.post(
    "/predict/simple",
    response_model=PredictionResponse,
    tags=["Prediction"],
    summary="Make prediction with raw feature array",
)
async def predict_simple(input_data: SimplifiedFeatureInput):
    """
    Make prediction using a raw feature array.

    Alternative endpoint for simplified integration.
    """
    global inference_engine

    if inference_engine is None or not inference_engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    try:
        result = inference_engine.predict(input_data.features)
        return PredictionResponse(**result)

    except Exception as e:
        logger.error("Prediction failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Prediction failed",
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    tags=["Prediction"],
    summary="Make batch predictions",
)
async def predict_batch(input_data: BatchPredictionInput):
    """
    Make predictions for multiple samples.

    Accepts up to 100 samples in a single request.
    """
    global inference_engine

    if inference_engine is None or not inference_engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    try:
        features_batch = [sample.features for sample in input_data.samples]
        result = inference_engine.predict_batch(features_batch)

        logger.info(
            "Batch prediction made",
            batch_size=result["batch_size"],
            fraud_count=result["fraud_count"],
            inference_time_ms=round(result["inference_time_ms"], 2),
        )

        return BatchPredictionResponse(**result)

    except Exception as e:
        logger.error("Batch prediction failed", error=str(e))
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Batch prediction failed",
        )


@app.get(
    "/statistics",
    response_model=StatisticsResponse,
    tags=["Monitoring"],
    summary="Get inference statistics",
)
async def get_statistics():
    """
    Get inference statistics and performance metrics.

    Returns aggregated statistics about predictions made.
    """
    global inference_engine

    if inference_engine is None:
        return StatisticsResponse(total_predictions=0)

    stats = inference_engine.get_statistics()
    return StatisticsResponse(
        total_predictions=stats.get("total_predictions", 0),
        total_inference_time_ms=stats.get("total_inference_time_ms"),
        average_inference_time_ms=stats.get("average_inference_time_ms"),
        confidence_statistics=stats.get("confidence_statistics"),
    )


@app.get(
    "/confidence-distribution",
    tags=["Monitoring"],
    summary="Get confidence distribution",
)
async def get_confidence_distribution(bins: int = 10):
    """
    Get distribution of prediction confidences.

    Useful for monitoring model stability over time.
    """
    global inference_engine

    if inference_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    return inference_engine.get_confidence_distribution(bins=bins)


@app.post(
    "/threshold",
    tags=["Configuration"],
    summary="Update classification threshold",
)
async def update_threshold(threshold: float):
    """
    Update the fraud classification threshold.

    Threshold must be between 0 and 1.
    """
    global inference_engine

    if inference_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded",
        )

    if not 0 <= threshold <= 1:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Threshold must be between 0 and 1",
        )

    inference_engine.update_threshold(threshold)
    logger.info("Threshold updated", new_threshold=threshold)

    return {"message": "Threshold updated", "new_threshold": threshold}


@app.get("/ready", tags=["Health"])
async def readiness_check():
    """
    Kubernetes-style readiness probe.

    Returns 200 only when service is ready to accept traffic.
    """
    global inference_engine

    if inference_engine is None or not inference_engine.is_ready:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready",
        )

    return {"status": "ready"}


@app.get("/live", tags=["Health"])
async def liveness_check():
    """
    Kubernetes-style liveness probe.

    Returns 200 if service is alive.
    """
    return {"status": "alive"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
