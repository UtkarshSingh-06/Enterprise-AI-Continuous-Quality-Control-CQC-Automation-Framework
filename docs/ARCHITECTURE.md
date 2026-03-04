# CQC ML Platform - Architecture

## Overview

The CQC (Continuous Quality Control) Automation Framework is a production-grade ML reliability platform for enterprise ML teams. It provides end-to-end capabilities from model development to deployment and monitoring.

## Architecture Diagram

```
┌───────────────────────────────────────────────────────────────────────────────────┐
│                    CQC Enterprise ML Reliability Platform                           │
├───────────────────────────────────────────────────────────────────────────────────┤
│                                                                                     │
│  ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐                │
│  │  Feature Store  │    │  Data Pipeline  │    │ Experiment      │                │
│  │  (Redis)        │◀──▶│  (DVC tracked)  │◀──▶│ Tracking        │                │
│  │  Versioning     │    │  Versioning     │    │ (MLflow)        │                │
│  └────────┬────────┘    └────────┬────────┘    └────────┬────────┘                │
│           │                      │                      │                          │
│           └──────────────────────┼──────────────────────┘                          │
│                                  ▼                                                  │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │                         Retraining Pipeline (Prefect)                          │ │
│  │   Drift Detection → Trigger Retrain → Evaluate → Redeploy (if improved)       │ │
│  └──────────────────────────────────────────────────────────────────────────────┘ │
│                                  │                                                  │
│                                  ▼                                                  │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌───────────────┐    │
│  │   Canary     │    │   Shadow     │    │  Inference   │    │  FastAPI      │    │
│  │  Deployment  │    │  Deployment  │    │   Engine     │    │  Service      │    │
│  │  90/10 split │    │  Validation  │    │              │    │  /predict     │    │
│  └──────────────┘    └──────────────┘    └──────────────┘    └───────┬───────┘    │
│                                                                      │             │
│  ┌──────────────────────────────────────────────────────────────────┼───────────┐ │
│  │                    Monitoring & Observability                     │           │ │
│  │  Prometheus (/metrics) │ Grafana │ CloudWatch │ Drift Reports (HTML/JSON)    │ │
│  └──────────────────────────────────────────────────────────────────────────────┘ │
│                                  │                                                  │
│                                  ▼                                                  │
│  ┌──────────────────────────────────────────────────────────────────────────────┐ │
│  │  Alerting: Slack │ Email │ Webhooks │ Auto GitHub Issues on Failure           │ │
│  └──────────────────────────────────────────────────────────────────────────────┘ │
│                                                                                     │
└───────────────────────────────────────────────────────────────────────────────────┘
```

## CI/CD Pipeline

```
Lint (Black, isort, Flake8, MyPy, Bandit)
    → Test (Unit, Integration, Regression)
    → Model Validation (Quality Gates)
    → Build (Docker)
    → Deploy (Staging/Production)
```

## Monitoring Setup

1. **Prometheus**: Scrapes `/metrics` from the API every 15s
2. **Grafana**: Connects to Prometheus for dashboards
3. **Run with monitoring**: `docker-compose --profile monitoring up`

## Retraining Workflow

1. Drift detector monitors incoming data (PSI, KL, Wasserstein)
2. When drift exceeds threshold or performance drops:
   - Prefect flow triggers
   - Training script runs
   - New model evaluated vs baseline
   - If improved: recommendation to redeploy
   - If not: do not redeploy

## Deployment Strategy

- **Canary**: 10% traffic to new model, 90% to old; promote if metrics stable
- **Shadow**: Run new model in parallel, log comparisons, no impact on response

## Model Lifecycle

1. Train → Validate (quality gates) → Register (MLflow)
2. Deploy: Shadow → Canary → Full
3. Monitor: Drift, latency, error rate
4. Alert on anomalies
5. Retrain when drift/regression detected
