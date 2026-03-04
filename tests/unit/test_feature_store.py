"""Unit tests for feature store."""

import pytest

from src.feature_store.redis_store import (
    RedisFeatureStore,
    FeatureStoreConfig,
    FeatureDefinition,
)


def test_feature_store_config_defaults():
    """Feature store config has sensible defaults."""
    config = FeatureStoreConfig()
    assert config.redis_url.startswith("redis://")
    assert "cqc" in config.feature_set_prefix


def test_feature_store_init_without_redis():
    """Feature store initializes without Redis (no-op mode)."""
    store = RedisFeatureStore()
    # May or may not be available
    assert hasattr(store, "is_available")


def test_feature_store_get_feature_set_returns_none_when_unavailable():
    """When Redis unavailable, get_feature_set returns None."""
    store = RedisFeatureStore()
    if not store.is_available:
        result = store.get_feature_set("nonexistent")
        assert result is None
