# MLPulse — Production MLOps Stack for Churn Prediction

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![MLflow](https://img.shields.io/badge/MLflow-tracking-blue.svg)](https://mlflow.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-serving-green.svg)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A reference MLOps implementation for customer churn prediction. Covers the full lifecycle: experiment tracking with MLflow, Champion/Challenger A/B deployment, Evidently-based drift detection, and automated retraining — all wired together with Docker Compose and observable via Prometheus + Grafana.

---

## Model Benchmark

| Model | ROC-AUC | F1 | Precision | Recall | Train Time |
|---|---|---|---|---|---|
| Logistic Regression | 0.841 | 0.612 | 0.654 | 0.576 | 2 s |
| Random Forest | 0.873 | 0.643 | 0.681 | 0.609 | 45 s |
| XGBoost | 0.908 | 0.674 | 0.709 | 0.643 | 4 min |
| **LightGBM (tuned)** | **0.912** | **0.681** | **0.714** | **0.651** | 3 min |

LightGBM is promoted to `champion` in the MLflow Model Registry and serves live traffic. XGBoost is kept as `challenger` and receives 10% of requests for ongoing comparison.

---

## System Architecture

```
Raw Data
    │
    ▼
Feature Pipeline (src/data/)
    │
    ▼
MLflow Experiment Tracking
    │
    ▼
Model Registry  ──── champion alias
    │           └─── challenger alias
    ▼
FastAPI Serving (A/B router — hash on customer_id)
    │
    ├── Predictions → PostgreSQL logs
    │
    ▼
Evidently Drift Detector
    │
    ├── drift detected? ──► GitHub Actions auto-retrain
    │
    ▼
Prometheus → Grafana Dashboard
```

---

## Quick Start

```bash
git clone https://github.com/walle250ai/mlpulse.git
cd mlpulse
cp .env.example .env
docker-compose up -d

python scripts/download_data.py
python scripts/train.py --experiment churn-v1
```

| Service | URL |
|---|---|
| Prediction API + Swagger | http://localhost:8000/docs |
| MLflow UI | http://localhost:5000 |
| Grafana | http://localhost:3000 (admin / admin) |

---

## API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "C001",
    "tenure": 12,
    "monthly_charges": 65.5,
    "total_charges": 786.0,
    "contract": "Month-to-month",
    "internet_service": "Fiber optic",
    "payment_method": "Electronic check"
  }'
```

```json
{
  "churn": true,
  "churn_probability": 0.784,
  "model_alias": "champion",
  "model_version": "1.0.0"
}
```

---

## Features

- **A/B testing** — hash-based routing on `customer_id` guarantees session consistency; traffic split configurable via env var
- **Drift detection** — Evidently AI computes PSI and statistical tests on prediction distribution; alerts trigger retraining
- **Auto-retraining** — GitHub Actions workflow re-runs the training pipeline and promotes the new model if ROC-AUC improves
- **MLflow Model Registry** — champion / challenger aliases with full artifact and metric lineage
- **Prometheus + Grafana** — request rate, latency, A/B split ratio, and churn probability distribution

---

## Design Decisions

**MLflow over Weights & Biases** — self-hosted, no data leaves the environment, open-source model registry with built-in staging workflow.

**Evidently over custom drift detection** — battle-tested statistical tests (PSI, KS, chi-squared), generates standalone HTML reports, integrates directly with Prometheus.

**Hash-based A/B routing** — deterministic and stateless: the same customer always hits the same model, which gives valid experiment design without a session store.

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Training | scikit-learn · LightGBM · XGBoost |
| Experiment Tracking | MLflow |
| Drift Detection | Evidently AI |
| Serving | FastAPI |
| Database | PostgreSQL |
| Monitoring | Prometheus + Grafana |
| Packaging | Poetry |
| Deployment | Docker Compose |

---

## Project Structure

```
mlpulse/
├── src/
│   ├── data/             # Data loading and feature engineering
│   ├── training/         # Model training and MLflow logging
│   ├── serving/          # FastAPI prediction service + A/B router
│   └── monitoring/       # Drift detector, Prometheus metrics
├── monitoring/
│   ├── prometheus.yml
│   └── grafana/          # Dashboard JSON + provisioning
├── scripts/
│   ├── download_data.py
│   ├── train.py
│   ├── prepare_features.py
│   └── detect_drift.py
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```

---

## License

MIT
