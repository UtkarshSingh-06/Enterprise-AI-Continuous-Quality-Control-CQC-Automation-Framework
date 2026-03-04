"""
Redis-based feature store for training-serving consistency.

Stores feature definitions, retrieves features consistently during
training and inference, and maintains feature versioning.
"""

import json
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class FeatureStoreConfig:
    """Feature store configuration."""

    redis_url: str = "redis://localhost:6379/0"
    feature_set_prefix: str = "cqc:features"
    version_prefix: str = "cqc:feature_versions"
    default_ttl_seconds: int = 86400 * 7  # 7 days


@dataclass
class FeatureDefinition:
    """Feature definition with metadata."""

    name: str
    dtype: str
    description: str = ""
    version: str = "v1"
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())


class RedisFeatureStore:
    """
    Lightweight Redis-based feature store.

    Prevents training-serving skew by providing consistent feature
    retrieval for both training and inference.
    """

    def __init__(self, config: Optional[FeatureStoreConfig] = None):
        """
        Initialize the feature store.

        Args:
            config: Feature store configuration. Uses defaults if None.
        """
        self.config = config or FeatureStoreConfig()
        self._client = None
        self._connect()

    def _connect(self) -> None:
        """Establish Redis connection."""
        try:
            import redis
            self._client = redis.from_url(
                self.config.redis_url,
                decode_responses=True,
            )
            self._client.ping()
            logger.info("Feature store connected to Redis")
        except ImportError:
            logger.warning("Redis not installed. Feature store will run in no-op mode.")
            self._client = None
        except Exception as e:
            logger.warning(f"Could not connect to Redis: {e}. Running in no-op mode.")
            self._client = None

    @property
    def is_available(self) -> bool:
        """Check if Redis is available."""
        if self._client is None:
            return False
        try:
            self._client.ping()
            return True
        except Exception:
            return False

    def register_feature_set(
        self,
        name: str,
        features: List[FeatureDefinition],
        version: str = "v1",
    ) -> bool:
        """
        Register a feature set with versioning.

        Args:
            name: Feature set name
            features: List of feature definitions
            version: Version string

        Returns:
            True if successful
        """
        if not self._client:
            return False

        key = f"{self.config.feature_set_prefix}:{name}:{version}"
        data = {
            "name": name,
            "version": version,
            "features": [
                {
                    "name": f.name,
                    "dtype": f.dtype,
                    "description": f.description,
                }
                for f in features
            ],
            "created_at": datetime.utcnow().isoformat(),
        }
        try:
            self._client.setex(
                key,
                self.config.default_ttl_seconds,
                json.dumps(data),
            )
            self._client.sadd(f"{self.config.version_prefix}:{name}", version)
            return True
        except Exception as e:
            logger.error(f"Failed to register feature set: {e}")
            return False

    def get_feature_set(
        self,
        name: str,
        version: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Get feature set definition.

        Args:
            name: Feature set name
            version: Optional version. Uses latest if not specified.

        Returns:
            Feature set definition or None
        """
        if not self._client:
            return None

        if version is None:
            versions = self._client.smembers(f"{self.config.version_prefix}:{name}")
            version = max(versions) if versions else None

        if not version:
            return None

        key = f"{self.config.feature_set_prefix}:{name}:{version}"
        data = self._client.get(key)
        return json.loads(data) if data else None

    def store_entity_features(
        self,
        entity_id: str,
        features: Dict[str, Any],
        feature_set: str = "default",
        ttl: Optional[int] = None,
    ) -> bool:
        """
        Store features for an entity (e.g., for online serving).

        Args:
            entity_id: Entity identifier
            features: Feature key-value pairs
            feature_set: Feature set name
            ttl: Optional TTL in seconds

        Returns:
            True if successful
        """
        if not self._client:
            return False

        key = f"{self.config.feature_set_prefix}:entity:{feature_set}:{entity_id}"
        ttl = ttl or self.config.default_ttl_seconds
        try:
            serialized = {k: str(v) if not isinstance(v, (int, float)) else v
                         for k, v in features.items()}
            self._client.setex(key, ttl, json.dumps(serialized))
            return True
        except Exception as e:
            logger.error(f"Failed to store entity features: {e}")
            return False

    def get_entity_features(
        self,
        entity_id: str,
        feature_set: str = "default",
        feature_names: Optional[List[str]] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Retrieve features for an entity.

        Args:
            entity_id: Entity identifier
            feature_set: Feature set name
            feature_names: Optional list to filter returned features

        Returns:
            Feature dict or None
        """
        if not self._client:
            return None

        key = f"{self.config.feature_set_prefix}:entity:{feature_set}:{entity_id}"
        data = self._client.get(key)
        if not data:
            return None

        features = json.loads(data)
        if feature_names:
            features = {k: v for k, v in features.items() if k in feature_names}
        return features

    def get_feature_names(self, feature_set: str, version: Optional[str] = None) -> List[str]:
        """
        Get ordered feature names for a feature set.

        Args:
            feature_set: Feature set name
            version: Optional version

        Returns:
            List of feature names in order
        """
        definition = self.get_feature_set(feature_set, version)
        if not definition:
            return []
        return [f["name"] for f in definition.get("features", [])]
