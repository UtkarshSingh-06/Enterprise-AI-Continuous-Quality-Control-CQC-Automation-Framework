"""
Shadow deployment testing.

Request -> production model (response returned)
Request -> shadow model (logged, no impact on response)
Compare predictions for validation before full deployment.
"""

import json
import logging
import threading
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class ShadowComparison:
    """Comparison of production vs shadow model predictions."""

    request_id: str
    production_prediction: Any
    production_probability: float
    shadow_prediction: Any
    shadow_probability: float
    match: bool
    latency_production_ms: float
    latency_shadow_ms: float
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class ShadowDeployment:
    """
    Shadow deployment handler.

    Runs shadow model in parallel, logs comparisons,
    does not affect production response.
    """

    def __init__(
        self,
        log_dir: str = "logs/shadow",
        max_log_size: int = 10000,
        async_shadow: bool = True,
    ):
        """
        Initialize shadow deployment.

        Args:
            log_dir: Directory for shadow comparison logs
            max_log_size: Max comparisons to keep in memory
            async_shadow: Run shadow model in background thread
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.max_log_size = max_log_size
        self.async_shadow = async_shadow
        self._comparisons: List[ShadowComparison] = []
        self._lock = threading.Lock()

    def run_shadow(
        self,
        features: Any,
        production_predict_fn: Callable[[Any], Dict[str, Any]],
        shadow_predict_fn: Callable[[Any], Dict[str, Any]],
        request_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run production prediction and shadow prediction.

        Returns production result. Shadow runs in background if async_shadow.
        """
        import uuid
        request_id = request_id or str(uuid.uuid4())

        # Production prediction (blocking)
        import time
        t0 = time.time()
        prod_result = production_predict_fn(features)
        prod_latency = (time.time() - t0) * 1000

        def _shadow_task():
            try:
                t1 = time.time()
                shadow_result = shadow_predict_fn(features)
                shadow_latency = (time.time() - t1) * 1000

                comp = ShadowComparison(
                    request_id=request_id,
                    production_prediction=prod_result.get("prediction"),
                    production_probability=prod_result.get("probability", 0),
                    shadow_prediction=shadow_result.get("prediction"),
                    shadow_probability=shadow_result.get("probability", 0),
                    match=prod_result.get("prediction") == shadow_result.get("prediction"),
                    latency_production_ms=prod_latency,
                    latency_shadow_ms=shadow_latency,
                )
                self._add_comparison(comp)
            except Exception as e:
                logger.error(f"Shadow prediction failed: {e}")

        if self.async_shadow:
            thread = threading.Thread(target=_shadow_task)
            thread.daemon = True
            thread.start()
        else:
            _shadow_task()

        return prod_result

    def _add_comparison(self, comp: ShadowComparison) -> None:
        """Add comparison and optionally persist."""
        with self._lock:
            self._comparisons.append(comp)
            if len(self._comparisons) > self.max_log_size:
                self._comparisons = self._comparisons[-self.max_log_size:]

        # Append to log file
        log_file = self.log_dir / f"shadow_{datetime.utcnow().strftime('%Y%m%d')}.jsonl"
        try:
            with open(log_file, "a") as f:
                f.write(json.dumps({
                    "request_id": comp.request_id,
                    "production_pred": comp.production_prediction,
                    "shadow_pred": comp.shadow_prediction,
                    "match": comp.match,
                    "prod_prob": comp.production_probability,
                    "shadow_prob": comp.shadow_probability,
                    "prod_latency_ms": comp.latency_production_ms,
                    "shadow_latency_ms": comp.latency_shadow_ms,
                    "timestamp": comp.timestamp,
                }) + "\n")
        except Exception as e:
            logger.warning(f"Failed to write shadow log: {e}")

    def get_summary(self) -> Dict[str, Any]:
        """Get shadow comparison summary."""
        with self._lock:
            comps = self._comparisons.copy()

        if not comps:
            return {"total": 0}

        matches = sum(1 for c in comps if c.match)
        return {
            "total": len(comps),
            "matches": matches,
            "match_rate": matches / len(comps),
            "avg_prod_latency_ms": sum(c.latency_production_ms for c in comps) / len(comps),
            "avg_shadow_latency_ms": sum(c.latency_shadow_ms for c in comps) / len(comps),
        }
