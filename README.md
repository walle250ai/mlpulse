# MLPulse — Production MLOps Stack for Churn Prediction

Production MLOps reference implementation for customer churn prediction with end-to-end monitoring, A/B testing, and auto-retraining.

## System Architecture

```
Data → Feature Pipeline → MLflow Experiments → Model Registry
                                                         ↓
Production Requests → FastAPI (A/B Router) → Champion/Challenger Models
       ↓                                              ↓
PostgreSQL Logs ←←←←←←←←←←←←←←←←←←←←←←←←← Predictions
       ↓
Evidently Drift Detector → Alert/GitHub Actions → Auto-Retrain
       ↓
Prometheus → Grafana Dashboard
```

## Experiment Results

| Model | ROC-AUC | F1 | Precision | Recall | Train Time |
|-------|---------|-----|-----------|--------|------------|
| Logistic Regression | 0.841 | 0.612 | 0.654 | 0.576 | 2s |
| Random Forest | 0.873 | 0.643 | 0.681 | 0.609 | 45s |
| **LightGBM (tuned)** | **0.912** | **0.681** | **0.714** | **0.651** | 3m |
| XGBoost | 0.908 | 0.674 | 0.709 | 0.643 | 4m |

## Quick Start

```bash
docker-compose up -d                              # Start all services
python scripts/download_data.py                   # Get data
python scripts/train.py --experiment churn-v1     # Train + register to MLflow
# MLflow UI: http://localhost:5000
# API Swagger: http://localhost:8000/docs
# Grafana: http://localhost:3000 (admin/admin)
```

## Key Features

### 📊 Real-time Monitoring Dashboard

![Grafana Dashboard](./docs/grafana-dashboard.png)

- Request rate and latency tracking
- Error rate monitoring
- A/B traffic split visualization
- Churn probability distribution
- Model performance metrics

### 🔄 Automated Retraining

- Drift detection with Evidently AI
- GitHub Actions workflow for auto-retraining
- MLflow model registry for version control

### 🎯 A/B Testing

- Hash-based routing ensures session consistency
- Champion/Challenger model comparison
- Traffic splitting configurable via environment variables

## MLOps Decisions

### MLflow vs Weights & Biases
We chose MLflow because:
- **Self-hosted**: No data leaves your organization
- **Open source**: No vendor lock-in
- **Model registry**: Built-in model versioning and staging
- **Experiment tracking**: Comprehensive metrics and artifact management

### Evidently vs Custom Drift Detection
We use Evidently AI because:
- **Battle-tested**: Proven drift metrics used in production
- **HTML reports**: Beautiful, actionable drift analysis reports
- **Statistical rigor**: Comprehensive set of drift detection algorithms
- **Integration ready**: Works seamlessly with Prometheus and Grafana

### A/B Testing via Hash Routing
We use customer ID hash routing for A/B testing because:
- **Session consistency**: Same customer always gets the same model
- **Statistical validity**: Ensures proper experiment design
- **Implementation simplicity**: Lightweight, no additional infrastructure needed
- **Deterministic**: Easy to debug and audit

## API Usage

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "C001",
    "tenure": 12,
    "monthly_charges": 65.5,
    "total_charges": 786.0,
    "gender": "Female",
    "senior_citizen": 0,
    "partner": "Yes",
    "dependents": "No",
    "phone_service": "Yes",
    "multiple_lines": "No",
    "internet_service": "Fiber optic",
    "online_security": "No",
    "online_backup": "Yes",
    "device_protection": "No",
    "tech_support": "No",
    "streaming_tv": "Yes",
    "streaming_movies": "Yes",
    "contract": "Month-to-month",
    "paperless_billing": "Yes",
    "payment_method": "Electronic check"
  }'
```

Response:
```json
{
  "churn": true,
  "churn_probability": 0.784,
  "model_alias": "champion",
  "model_version": "1.0.0"
}
```

## Project Structure

```
mlpulse/
├── src/
│   ├── data/                    # Data loading and feature engineering
│   ├── training/                # Model training pipeline
│   ├── serving/                 # FastAPI prediction service
│   └── monitoring/              # Drift detection and metrics
├── monitoring/
│   ├── prometheus.yml           # Prometheus configuration
│   └── grafana/                 # Grafana dashboards and provisioning
├── .github/workflows/           # CI/CD and auto-retrain workflows
├── scripts/                     # Utility scripts
├── data/                        # Data directory (raw, processed, artifacts)
├── docker-compose.yml           # Full stack deployment
├── Dockerfile                   # API service container
├── pyproject.toml               # Dependencies
└── README.md
```

## Blog Posts

- [Building a Production MLOps Stack from Scratch](./docs/blog/mlops-stack.md)
- [A/B Testing Best Practices for ML Models](./docs/blog/ab-testing.md)
- [Drift Detection in Production ML Systems](./docs/blog/drift-detection.md)

## License

MIT

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
