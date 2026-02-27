"""
Performance tests for the CQC Framework.

Tests response time, throughput, and resource usage.
"""

import time
import numpy as np
import pytest
import concurrent.futures
from statistics import mean, stdev

from src.model.fraud_detector import FraudDetectionModel
from src.model.inference import ModelInference


MAX_SINGLE_INFERENCE_TIME_MS = 100
MAX_BATCH_INFERENCE_TIME_MS = 500
MAX_AVG_INFERENCE_TIME_MS = 50
MIN_THROUGHPUT_PER_SECOND = 100


class TestInferencePerformance:
    """Performance tests for model inference."""

    def test_single_inference_time(self, temp_model_path):
        """Test single inference completes within time limit."""
        inference = ModelInference(model_path=temp_model_path)

        times = []
        for _ in range(100):
            features = np.random.randn(29)
            start = time.time()
            inference.predict(features)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)

        avg_time = mean(times)
        max_time = max(times)
        p95_time = sorted(times)[int(len(times) * 0.95)]

        assert avg_time < MAX_AVG_INFERENCE_TIME_MS, (
            f"Average inference time {avg_time:.2f}ms exceeds limit {MAX_AVG_INFERENCE_TIME_MS}ms"
        )

        assert max_time < MAX_SINGLE_INFERENCE_TIME_MS, (
            f"Max inference time {max_time:.2f}ms exceeds limit {MAX_SINGLE_INFERENCE_TIME_MS}ms"
        )

        print(f"\nSingle Inference Performance:")
        print(f"  Average: {avg_time:.2f}ms")
        print(f"  Std Dev: {stdev(times):.2f}ms")
        print(f"  P95: {p95_time:.2f}ms")
        print(f"  Max: {max_time:.2f}ms")

    def test_batch_inference_time(self, temp_model_path):
        """Test batch inference completes within time limit."""
        inference = ModelInference(model_path=temp_model_path)

        batch_sizes = [10, 50, 100]
        for batch_size in batch_sizes:
            features_batch = np.random.randn(batch_size, 29)

            start = time.time()
            result = inference.predict_batch(features_batch)
            elapsed = (time.time() - start) * 1000

            per_sample_time = elapsed / batch_size

            assert elapsed < MAX_BATCH_INFERENCE_TIME_MS, (
                f"Batch inference for {batch_size} samples took {elapsed:.2f}ms, "
                f"exceeds limit {MAX_BATCH_INFERENCE_TIME_MS}ms"
            )

            print(f"\nBatch {batch_size} Performance:")
            print(f"  Total time: {elapsed:.2f}ms")
            print(f"  Per sample: {per_sample_time:.2f}ms")

    def test_throughput(self, temp_model_path):
        """Test inference throughput meets minimum requirements."""
        inference = ModelInference(model_path=temp_model_path)

        features = np.random.randn(29)
        duration_seconds = 2
        count = 0

        start = time.time()
        while time.time() - start < duration_seconds:
            inference.predict(features)
            count += 1

        elapsed = time.time() - start
        throughput = count / elapsed

        assert throughput >= MIN_THROUGHPUT_PER_SECOND, (
            f"Throughput {throughput:.1f}/s below minimum {MIN_THROUGHPUT_PER_SECOND}/s"
        )

        print(f"\nThroughput Test:")
        print(f"  Predictions: {count}")
        print(f"  Duration: {elapsed:.2f}s")
        print(f"  Throughput: {throughput:.1f}/s")

    def test_concurrent_inference(self, temp_model_path):
        """Test concurrent inference performance."""
        num_workers = 4
        predictions_per_worker = 50

        def worker_task(worker_id):
            inference = ModelInference(model_path=temp_model_path)
            times = []

            for _ in range(predictions_per_worker):
                features = np.random.randn(29)
                start = time.time()
                inference.predict(features)
                times.append((time.time() - start) * 1000)

            return times

        start = time.time()

        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(worker_task, i) for i in range(num_workers)]
            all_times = []
            for future in concurrent.futures.as_completed(futures):
                all_times.extend(future.result())

        total_elapsed = time.time() - start
        total_predictions = num_workers * predictions_per_worker
        throughput = total_predictions / total_elapsed

        print(f"\nConcurrent Inference Performance ({num_workers} workers):")
        print(f"  Total predictions: {total_predictions}")
        print(f"  Total time: {total_elapsed:.2f}s")
        print(f"  Throughput: {throughput:.1f}/s")
        print(f"  Avg per prediction: {mean(all_times):.2f}ms")

        assert mean(all_times) < MAX_SINGLE_INFERENCE_TIME_MS * 2, (
            "Concurrent inference too slow"
        )

    def test_memory_stability(self, temp_model_path):
        """Test memory doesn't grow unboundedly during inference."""
        import sys

        inference = ModelInference(model_path=temp_model_path)

        for _ in range(10):
            inference.predict(np.random.randn(29))

        initial_history = len(inference._confidence_history)

        for _ in range(1000):
            inference.predict(np.random.randn(29))

        final_history = len(inference._confidence_history)

        assert final_history <= 10000, (
            f"Confidence history grew to {final_history}, should be bounded"
        )


class TestModelPerformance:
    """Performance tests for model operations."""

    def test_model_load_time(self, temp_model_path):
        """Test model loads within acceptable time."""
        max_load_time_ms = 5000

        start = time.time()
        model = FraudDetectionModel.load(temp_model_path)
        load_time = (time.time() - start) * 1000

        assert load_time < max_load_time_ms, (
            f"Model load time {load_time:.2f}ms exceeds limit {max_load_time_ms}ms"
        )

        print(f"\nModel Load Time: {load_time:.2f}ms")

    def test_model_forward_pass_time(self, trained_model):
        """Test model forward pass performance."""
        import torch

        trained_model.eval()
        batch_sizes = [1, 32, 64, 128]

        print("\nForward Pass Performance:")
        for batch_size in batch_sizes:
            x = torch.randn(batch_size, 29)

            with torch.no_grad():
                for _ in range(10):
                    _ = trained_model(x)

            times = []
            with torch.no_grad():
                for _ in range(100):
                    start = time.time()
                    _ = trained_model(x)
                    times.append((time.time() - start) * 1000)

            avg_time = mean(times)
            print(f"  Batch {batch_size}: {avg_time:.3f}ms")

            assert avg_time < 100, f"Forward pass too slow for batch size {batch_size}"


class TestAPIPerformance:
    """Performance tests for API endpoints."""

    def test_health_endpoint_response_time(self, api_client):
        """Test health endpoint responds quickly."""
        max_response_time_ms = 100

        times = []
        for _ in range(50):
            start = time.time()
            response = api_client.get("/health")
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)
            assert response.status_code == 200

        avg_time = mean(times)

        assert avg_time < max_response_time_ms, (
            f"Health endpoint avg response time {avg_time:.2f}ms "
            f"exceeds limit {max_response_time_ms}ms"
        )

        print(f"\nHealth Endpoint Performance:")
        print(f"  Average: {avg_time:.2f}ms")

    def test_predict_endpoint_response_time(self, api_client):
        """Test predict endpoint responds within limits."""
        max_response_time_ms = 200

        times = []
        for _ in range(50):
            features = {f"V{i}": np.random.randn() for i in range(1, 29)}
            features["Amount"] = 150.0

            start = time.time()
            response = api_client.post("/predict", json=features)
            elapsed = (time.time() - start) * 1000
            times.append(elapsed)
            assert response.status_code == 200

        avg_time = mean(times)
        p95_time = sorted(times)[int(len(times) * 0.95)]

        assert avg_time < max_response_time_ms, (
            f"Predict endpoint avg response time {avg_time:.2f}ms "
            f"exceeds limit {max_response_time_ms}ms"
        )

        print(f"\nPredict Endpoint Performance:")
        print(f"  Average: {avg_time:.2f}ms")
        print(f"  P95: {p95_time:.2f}ms")

    def test_batch_endpoint_response_time(self, api_client):
        """Test batch predict endpoint performance."""
        max_response_time_ms = 1000

        samples = [
            {"features": [np.random.randn() for _ in range(29)]}
            for _ in range(50)
        ]

        start = time.time()
        response = api_client.post("/predict/batch", json={"samples": samples})
        elapsed = (time.time() - start) * 1000

        assert response.status_code == 200
        assert elapsed < max_response_time_ms, (
            f"Batch endpoint took {elapsed:.2f}ms, exceeds limit {max_response_time_ms}ms"
        )

        print(f"\nBatch Endpoint Performance (50 samples):")
        print(f"  Total time: {elapsed:.2f}ms")
        print(f"  Per sample: {elapsed/50:.2f}ms")


@pytest.fixture
def api_client(test_model_path, monkeypatch):
    """Create test client for API performance tests."""
    import os
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MODEL_PATH", test_model_path)

    from src.api.main import app

    with TestClient(app) as client:
        yield client


@pytest.fixture
def test_model_path(trained_model, temp_directory):
    """Create a test model file."""
    import os
    model_path = os.path.join(temp_directory, "perf_test_model.pt")
    trained_model.save(model_path)
    return model_path
