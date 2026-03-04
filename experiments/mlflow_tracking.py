"""
MLflow experiment tracking integration.

Tracks hyperparameters, metrics, model artifacts, and experiment versions.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MLFLOW_AVAILABLE = False
try:
    import mlflow
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    pass


def log_experiment(
    run_name: str,
    params: Dict[str, Any],
    metrics: Dict[str, float],
    artifact_path: Optional[str] = None,
    model: Any = None,
) -> Optional[str]:
    """
    Log experiment to MLflow.

    Args:
        run_name: Run name
        params: Hyperparameters
        metrics: Evaluation metrics
        artifact_path: Path to artifacts
        model: Model to log

    Returns:
        Run ID or None
    """
    if not MLFLOW_AVAILABLE:
        logger.warning("MLflow not installed")
        return None

    mlflow.set_experiment("cqc-fraud-detection")

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        if artifact_path and Path(artifact_path).exists():
            mlflow.log_artifacts(artifact_path)
        if model is not None:
            mlflow.pytorch.log_model(model, "model")
        return run.info.run_id


def load_experiment_config(experiment_name: str = "cqc-fraud-detection") -> Dict:
    """Load experiment configuration from MLflow."""
    if not MLFLOW_AVAILABLE:
        return {}

    exp = mlflow.get_experiment_by_name(experiment_name)
    if exp is None:
        return {}
    return {"experiment_id": exp.experiment_id, "name": exp.name}
