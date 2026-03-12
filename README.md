# AI Continuous Quality Control (CQC) Automation Framework

[![CI/CD Pipeline](https://github.com/username/cqc-automation-framework/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/username/cqc-automation-framework/actions/workflows/ci-cd.yml)
[![codecov](https://codecov.io/gh/username/cqc-automation-framework/branch/main/graph/badge.svg)](https://codecov.io/gh/username/cqc-automation-framework)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

An enterprise-grade **ML Reliability and Quality Assurance Platform** for production AI systems. Built for ML platform teams, it provides **real-time monitoring**, **feature store**, **automated retraining**, **canary/shadow deployment**, **advanced drift detection**, **experiment tracking**, **security controls**, and **alerting**.

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Testing Strategy](#testing-strategy)
- [Quality Assurance](#quality-assurance)
- [CI/CD Pipeline](#cicd-pipeline)
- [Deployment](#deployment)
- [Monitoring](#monitoring)
- [API Documentation](#api-documentation)
- [Contributing](#contributing)

## Features

### Test Automation Framework
- **Unit Tests**: Comprehensive tests for preprocessing, feature engineering, model, and inference modules
- **Integration Tests**: End-to-end pipeline tests from data to prediction
- **API Tests**: FastAPI endpoint testing with TestClient
- **Regression Tests**: Baseline comparison with automatic failure on degradation
- **Performance Tests**: Latency, throughput, and load testing with Locust

### AI Model Quality Assurance
- **Data Validation**: Schema checks, missing values, data types, ranges, duplicates
- **Quality Gates**: Strict thresholds that block deployment if not met
- **Drift Detection**: PSI and KL divergence for distribution monitoring
- **Reproducibility**: Fixed seeds, versioned artifacts, stored configs

### CI/CD Pipeline
- Lint → Test → Model Validation → Build → Deploy      
- Code quality: Black, isort, Flake8, MyPy, Bandit (security)
- 85% minimum test coverage
- Quality gates block deployment on failure
- Docker + AWS ECS deployment

### Enterprise ML Platform Features
- **Real-time Monitoring**: Prometheus `/metrics`, Grafana dashboards
- **Feature Store**: Redis-based with versioning (training-serving consistency)
- **Retraining Pipeline**: Prefect workflow on drift/regression
- **Canary Deployment**: 90/10 traffic split with metrics evaluation
- **Shadow Deployment**: Validate new models without affecting production
- **Advanced Drift**: PSI, KL Divergence, Wasserstein + HTML/JSON reports
- **Dataset Versioning**: DVC for reproducibility
- **Experiment Tracking**: MLflow for hyperparameters, metrics, artifacts
- **Security**: Input validation, adversarial detection, rate limiting
- **Explainability**: SHAP and LIME
- **Synthetic Test Data**: Edge-case generator for robustness testing
- **Alerting**: Slack, Email, Webhooks
- **Auto GitHub Issues**: On model regression or pipeline failure
- **Infrastructure as Code**: Terraform for AWS

## Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         CQC Automation Framework                             │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────┐ │
│  │    Data      │───▶│   Feature    │───▶│    Model     │───▶│   API     │ │
│  │ Validation   │    │ Engineering  │    │  Inference   │    │  Service  │ │
│  └──────────────┘    └──────────────┘    └──────────────┘    └───────────┘ │
│         │                   │                   │                   │       │
│         ▼                   ▼                   ▼                   ▼       │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                     Quality Control Layer                            │   │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌────────────────┐ │   │
│  │  │   Schema   │  │  Quality   │  │   Drift    │  │   Regression   │ │   │
│  │  │  Checks    │  │   Gates    │  │ Detection  │  │    Testing     │ │   │
│  │  └────────────┘  └────────────┘  └────────────┘  └────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        CI/CD Pipeline                                │   │
│  │  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────┐  ┌────────────────┐ │   │
│  │  │  Lint  │─▶│  Test  │─▶│ Quality│─▶│ Build  │─▶│    Deploy      │ │   │
│  │  │        │  │        │  │  Gates │  │ Docker │  │  (AWS ECS)     │ │   │
│  │  └────────┘  └────────┘  └────────┘  └────────┘  └────────────────┘ │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                        │
│                                    ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                       Monitoring & Alerting                          │   │
│  │         CloudWatch Metrics │ Structured Logging │ Drift Alerts      │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
└─────────────────────────────────────────────────────────────────────────────┘
```

### Data Flow

```
Raw Data → Validation → Preprocessing → Feature Engineering → Model Training
                                                                    │
                                                                    ▼
         Monitoring ◀── Production API ◀── Deployment ◀── Quality Gates
```

## Project Structure

```
cqc-automation-framework/
├── .github/
│   └── workflows/
│       ├── ci-cd.yml              # Main CI/CD pipeline
│       └── model-validation.yml   # Model-specific validation
├── config/
│   ├── config.yaml                # Application configuration
│   └── baseline_metrics.json      # Baseline for regression testing
├── src/
│   ├── api/
│   │   ├── main.py               # FastAPI application
│   │   └── schemas.py            # Pydantic models
│   ├── data/
│   │   ├── preprocessor.py       # Data preprocessing
│   │   └── feature_engineering.py # Feature engineering
│   ├── model/
│   │   ├── fraud_detector.py     # PyTorch model
│   │   ├── trainer.py            # Training pipeline
│   │   └── inference.py          # Inference engine
│   ├── monitoring/
│   │   ├── cloudwatch.py         # AWS CloudWatch integration
│   │   └── alerts.py             # Alert management
│   ├── utils/
│   │   ├── logging_config.py     # Structured logging
│   │   └── config_loader.py      # Configuration management
│   ├── feature_store/            # Redis feature store
│   ├── deployment/               # Canary, shadow deployment
│   ├── explainability/           # SHAP, LIME
│   └── alerts/                   # Slack, webhook notifiers
├── validation/
│   ├── data_validator.py         # Data quality validation
│   ├── quality_gates.py          # Deployment quality gates
│   ├── drift_detector.py         # Data drift detection
│   └── advanced_drift.py         # PSI, KL, Wasserstein
├── tests/
│   ├── unit/                     # Unit tests
│   ├── integration/              # Integration tests
│   ├── regression/               # Regression tests
│   ├── performance/              # Performance tests
│   └── synthetic_data/           # Edge-case data generator
├── pipelines/                    # Prefect retraining pipeline
├── experiments/                  # MLflow tracking
├── monitoring/                   # Prometheus config, Grafana dashboards
├── infrastructure/terraform/     # IaC for AWS
├── docs/ARCHITECTURE.md          # Detailed architecture
├── Dockerfile                    # Multi-stage Docker build
├── docker-compose.yml            # Local development setup
├── requirements.txt              # Python dependencies
└── pyproject.toml               # Project configuration
```

## Quick Start

### Prerequisites

- Python 3.10+
- Docker (optional)
- AWS CLI (for deployment)

### Local Development

1. **Clone the repository**
   ```bash
   git clone https://github.com/username/cqc-automation-framework.git
   cd cqc-automation-framework
   ```

2. **Create virtual environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the API**
   ```bash
   uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
   ```

5. **Access the API**
   - Swagger UI: http://localhost:8000/docs
   - Health Check: http://localhost:8000/health
   - Prometheus Metrics: http://localhost:8000/metrics

### Docker Deployment

```bash
# Build and run with Docker Compose
docker-compose up --build

# Or build manually
docker build -t cqc-fraud-detection .
docker run -p 8000:8000 cqc-fraud-detection

# Run with Prometheus + Grafana monitoring
docker-compose --profile monitoring up --build
# Prometheus: http://localhost:9090 | Grafana: http://localhost:3000
```

## Monitoring

### Prometheus & Grafana

```bash
docker-compose --profile monitoring up
```

- **Prometheus**: http://localhost:9090 (scrapes `/metrics` from API)
- **Grafana**: http://localhost:3000 (admin/admin)
- **API Metrics**: http://localhost:8000/metrics

Metrics: `cqc_predictions_total`, `cqc_inference_latency_seconds`, `cqc_drift_score`, `cqc_errors_total`.

### Retraining Workflow

When drift or performance regression is detected:
1. Prefect flow triggers
2. Training script runs
3. New model evaluated vs baseline
4. Redeploy only if improved

### Deployment Strategy

- **Canary**: 10% traffic to new model, promote if metrics stable
- **Shadow**: New model runs in parallel; logs comparisons

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full details.

## Testing Strategy

### Test Pyramid

```
                    ┌─────────────────┐
                    │   E2E Tests     │  ← Minimal, critical paths
                   ─┼─────────────────┼─
                  │ │ Integration     │  ← Pipeline tests, API tests
                 ─┼─┼─────────────────┼─
                │ │ │   Unit Tests    │  ← Comprehensive coverage
               ─┴─┴─┴─────────────────┴─
```

### Running Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=src --cov=validation --cov-report=html

# Run specific test categories
pytest tests/unit/ -v
pytest tests/integration/ -v
pytest tests/regression/ -v
pytest tests/performance/ -v

# Run with coverage threshold
pytest --cov-fail-under=85
```

### Load Testing

```bash
# Start the API first
uvicorn src.api.main:app --host 0.0.0.0 --port 8000

# Run Locust load tests
locust -f tests/performance/locustfile.py --host http://localhost:8000
```

## Quality Assurance

### Quality Gates

The framework enforces strict quality gates before deployment:

| Metric | Minimum Threshold |
|--------|------------------|
| Accuracy | ≥ 90% |
| F1 Score | ≥ 85% |
| ROC-AUC | ≥ 92% |
| Inference Time | ≤ 100ms |
| Regression | ≤ 2% degradation |

### Data Validation Checks

- Schema validation (required columns)
- Missing value detection (≤ 5% threshold)
- Data type validation
- Value range validation
- Duplicate detection (≤ 1% threshold)
- Infinite value detection

### Drift Detection

```python
from validation.drift_detector import DriftDetector

detector = DriftDetector(method="psi", psi_threshold=0.2)
detector.fit(reference_data)
report = detector.detect(current_data)

if report.drift_detected:
    print(f"Drift detected! Score: {report.overall_score}")
    print(f"Affected features: {report.drifted_features}")
```

## CI/CD Pipeline

### Pipeline Stages

```
┌────────┐    ┌────────┐    ┌─────────┐    ┌───────┐    ┌────────┐
│  Lint  │───▶│  Test  │───▶│ Quality │───▶│ Build │───▶│ Deploy │
│        │    │        │    │  Gates  │    │       │    │        │
└────────┘    └────────┘    └─────────┘    └───────┘    └────────┘
    │              │              │             │            │
    ▼              ▼              ▼             ▼            ▼
  Black        Unit Tests    Baseline      Docker      AWS ECS
  isort      Integration    Comparison     Image      Health
  Flake8      Regression    Metrics                   Check
  MyPy        Bandit        Coverage
```

### Triggering Deployments

- **Develop Branch**: Deploys to staging
- **Main Branch**: Deploys to production (after approval)
- Quality gates must pass before deployment proceeds

## Deployment

### AWS Architecture

```
                         ┌─────────────────────────────┐
                         │        Amazon ECS           │
                         │   ┌─────────────────────┐   │
Internet ──▶ ALB ──────▶│   │  CQC API Service    │   │
                         │   │  (Fargate)          │   │
                         │   └─────────────────────┘   │
                         └─────────────────────────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                 ▼
              CloudWatch         CloudWatch         S3 Bucket
               Metrics            Logs           (Model Storage)
```

### Deployment Steps

1. **Configure AWS Credentials**
   ```bash
   aws configure
   ```

2. **Create ECR Repository**
   ```bash
   aws ecr create-repository --repository-name cqc-fraud-detection
   ```

3. **Deploy via GitHub Actions**
   - Push to `main` branch triggers production deployment
   - Push to `develop` branch triggers staging deployment

## Monitoring

### CloudWatch Metrics

The system publishes the following metrics:

- `InferenceTime`: Latency per prediction
- `PredictionCount`: Total predictions by class
- `PredictionConfidence`: Confidence distribution
- `DriftScore`: Data drift metrics
- `ServiceHealth`: API health status

### Structured Logging

```json
{
  "timestamp": "2024-01-15T10:30:00.000Z",
  "level": "info",
  "event": "prediction",
  "prediction": 0,
  "probability": 0.0234,
  "inference_time_ms": 12.5
}
```

### Alerting

Automatic alerts are raised for:
- Data drift detected
- Quality gate failures
- High latency (>100ms)
- Model accuracy degradation

## API Documentation

### Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | API information |
| GET | `/health` | Health check |
| GET | `/ready` | Readiness probe |
| GET | `/live` | Liveness probe |
| POST | `/predict` | Single prediction |
| POST | `/predict/simple` | Prediction with feature array |
| POST | `/predict/batch` | Batch predictions |
| GET | `/statistics` | Inference statistics |
| GET | `/confidence-distribution` | Confidence histogram |
| POST | `/threshold` | Update classification threshold |
| GET | `/metrics` | Prometheus metrics endpoint |

### Example Request

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "V1": -1.359,
    "V2": -0.072,
    "V3": 2.536,
    ...
    "V28": -0.021,
    "Amount": 149.62
  }'
```

### Example Response

```json
{
  "prediction": 0,
  "probability": 0.0234,
  "is_fraud": false,
  "confidence": 0.9766,
  "threshold": 0.5,
  "inference_time_ms": 12.34,
  "timestamp": "2024-01-15T10:30:00.000000"
}
```

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

### Code Quality

- Run `black .` for code formatting
- Run `isort .` for import sorting
- Run `flake8` for linting
- Ensure tests pass with `pytest`
- Maintain ≥85% code coverage

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Author

**Utkarsh Singh**

- GitHub: [@UtkarshSingh-06](https://github.com/UtkarshSingh-06)
- Email: utkarsh@example.com

---

Built with ❤️ for CQC Automation Engineering
