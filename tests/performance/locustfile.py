"""
Locust load testing configuration for the CQC Fraud Detection API.

Run with: locust -f tests/performance/locustfile.py --host http://localhost:8000
"""

import random
from locust import HttpUser, task, between


class FraudDetectionUser(HttpUser):
    """Simulated user for load testing the Fraud Detection API."""

    wait_time = between(0.1, 0.5)

    def on_start(self):
        """Initialize user session."""
        self.client.get("/health")

    @task(10)
    def predict_single(self):
        """Make single prediction - most common operation."""
        features = {f"V{i}": random.gauss(0, 1) for i in range(1, 29)}
        features["Amount"] = abs(random.gauss(100, 50))

        with self.client.post(
            "/predict",
            json=features,
            catch_response=True
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if "prediction" in data:
                    response.success()
                else:
                    response.failure("Missing prediction in response")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(3)
    def predict_batch(self):
        """Make batch predictions."""
        batch_size = random.randint(5, 20)
        samples = [
            {"features": [random.gauss(0, 1) for _ in range(29)]}
            for _ in range(batch_size)
        ]

        with self.client.post(
            "/predict/batch",
            json={"samples": samples},
            catch_response=True
        ) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("batch_size") == batch_size:
                    response.success()
                else:
                    response.failure("Batch size mismatch")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(2)
    def health_check(self):
        """Check service health."""
        with self.client.get("/health", catch_response=True) as response:
            if response.status_code == 200:
                data = response.json()
                if data.get("status") in ["healthy", "degraded"]:
                    response.success()
                else:
                    response.failure("Unhealthy status")
            else:
                response.failure(f"Status code: {response.status_code}")

    @task(1)
    def get_statistics(self):
        """Get inference statistics."""
        self.client.get("/statistics")

    @task(1)
    def predict_simple(self):
        """Make prediction with simple feature array."""
        features = [random.gauss(0, 1) for _ in range(29)]

        with self.client.post(
            "/predict/simple",
            json={"features": features},
            catch_response=True
        ) as response:
            if response.status_code == 200:
                response.success()
            else:
                response.failure(f"Status code: {response.status_code}")


class HighLoadUser(HttpUser):
    """User for high-load stress testing."""

    wait_time = between(0.01, 0.05)

    @task
    def rapid_predictions(self):
        """Make rapid predictions for stress testing."""
        features = {f"V{i}": random.gauss(0, 1) for i in range(1, 29)}
        features["Amount"] = abs(random.gauss(100, 50))

        self.client.post("/predict", json=features)


class MixedWorkloadUser(HttpUser):
    """User simulating realistic mixed workload."""

    wait_time = between(0.5, 2.0)

    @task(5)
    def typical_prediction(self):
        """Normal prediction request."""
        features = {f"V{i}": random.gauss(0, 1) for i in range(1, 29)}
        features["Amount"] = abs(random.expovariate(0.01))

        self.client.post("/predict", json=features)

    @task(2)
    def periodic_batch(self):
        """Periodic batch processing."""
        samples = [
            {"features": [random.gauss(0, 1) for _ in range(29)]}
            for _ in range(50)
        ]

        self.client.post("/predict/batch", json={"samples": samples})

    @task(1)
    def monitoring_check(self):
        """Monitoring and health checks."""
        self.client.get("/health")
        self.client.get("/statistics")
        self.client.get("/confidence-distribution")
