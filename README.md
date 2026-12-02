# Telco Customer Churn Prediction

[![CI Pipeline](https://github.com/deepakj111/telco-churn-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/deepakj111/telco-churn-ml/actions/workflows/ci.yml)
[![CD Pipeline](https://github.com/deepakj111/telco-churn-ml/actions/workflows/cd.yml/badge.svg)](https://github.com/deepakj111/telco-churn-ml/actions/workflows/cd.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![MLflow](https://img.shields.io/badge/MLflow-2.17+-0194E2.svg?logo=mlflow&logoColor=white)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED.svg?logo=docker&logoColor=white)](https://www.docker.com/)

An end-to-end tabular ML system for predicting subscriber churn on the [IBM Telco Customer Churn dataset](data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv) (`7,043` rows), built around **calibrated probabilities**, **cost-optimal thresholding**, **schema-validated pipelines**, and **production serving**.

---

## Key Design Decisions (Right-Sized for 7k Rows)

1. **Regularized Trees & Linear Baseline Parity**: On 7,043 rows with 8 domain-engineered features, regularized **Logistic Regression** (`0.8473` 5-fold CV ROC-AUC) and regularized **LightGBM** (`0.8457` 5-fold CV ROC-AUC) are statistically indistinguishable ($p = 0.430$, Nadeau-Bengio corrected t-test). Heavy tabular deep learning or foundation models are intentionally excluded; LightGBM is served for `0.029 ms/sample` inference and exact `TreeExplainer` SHAP attributions.
2. **Leakage-Free Calibration & Thresholding**: A 70/10/20 stratified split isolates model fitting (`X_train`), threshold selection (`X_val`), and final evaluation (`X_test`). Rather than double-counting class imbalance (`scale_pos_weight`) and overfitting isotonic calibration on validation data, LightGBM is trained with log-loss (`ECE = 0.0243`) and tuned on `X_val` against a 4:1 asymmetric cost matrix (`FN = $200`, `FP = $50`), yielding an optimal operating threshold of `0.31`.
3. **Single Serializable `sklearn.Pipeline`**: Feature engineering (`engineer_features`), preprocessing (`OneHotEncoder`, `StandardScaler`), and estimation live inside one `Pipeline` so training-serving skew is prevented structurally.
4. **Lightweight, Self-Contained Stack**: Raw data (`948 KB`) is tracked directly in Git, MLflow defaults to local SQLite if no tracking server is configured, and the API caches both the model and `shap.TreeExplainer` in memory.

---

## Verified Results

| Artifact | Key Results | Report |
|---|---|---|
| **Test Set Evaluation** (`n = 1,409`) | ROC-AUC `0.8415` · PR-AUC `0.6537` · F1 `0.6240` · Recall `0.7567` · Precision `0.5310` · ECE `0.0243` · Brier `0.1368` · Threshold `0.31` · Est. Savings `$44,100` | [`results/MODEL_CARD.md`](results/MODEL_CARD.md) |
| **5-Fold CV Benchmark** (`n = 7,043`) | LogisticRegression `0.8473` · RandomForest `0.8463` · HistGradientBoosting `0.8460` · LightGBM `0.8457` (no significant difference, $p \ge 0.43$) | [`results/BENCHMARK_REPORT.md`](results/BENCHMARK_REPORT.md) |
| **Drift Check** (`test` vs `train`) | Max numerical PSI `0.0142` (`MonthlyCharges`) · Prediction mean shift `0.0004` · 1/17 categorical Chi-squared flag (`OnlineBackup`, $p = 0.0408$) | [`results/DRIFT_MONITORING_REPORT.md`](results/DRIFT_MONITORING_REPORT.md) |

---

## Quickstart

```bash
# 1. Install dependencies
poetry install --with dev,dashboard

# 2. Train, calibrate, audit, and log to MLflow (local SQLite fallback)
poetry run python main.py train

# 3. Run 5-fold CV tabular benchmark & Nadeau-Bengio comparison
poetry run python main.py benchmark

# 4. Save training-split drift reference & generate drift report
poetry run python scripts/save_reference_data.py
poetry run python main.py monitor

# 5. Launch FastAPI server (http://localhost:8000/docs)
poetry run python main.py serve

# 6. Launch Streamlit UI (http://localhost:8501)
make dashboard
```

### Docker Compose Stack (API + UI + MLflow + Prometheus + Grafana)

```bash
make docker-up
# API:        http://localhost:8000/docs
# Dashboard:  http://localhost:8501
# MLflow:     http://localhost:5000
# Prometheus: http://localhost:9090
# Grafana:    http://localhost:3000
```

### Tests & Static Checks

```bash
make test   # pytest suite with coverage
make lint   # flake8 + mypy
```

---

## Project Structure

```text
telco-churn-ml/
├── configs/                 # YAML configs (features, model hyperparameters, cost matrix, monitoring)
├── dashboards/              # Streamlit UI (single prediction, batch scoring, model & drift view)
├── data/raw/                # IBM Telco Customer Churn CSV (7,043 rows)
├── docker/                  # Multi-stage Dockerfiles, Compose stack, Prometheus & Grafana configs
├── docs/                    # Architecture, API, Deployment, and Monitoring guides
├── notebooks/               # Exploratory EDA, feature engineering, tuning, and evaluation notebooks
├── results/                 # Model card, benchmark report, drift report, and JSON metrics
├── scripts/                 # Benchmarking, reference snapshot, and drift report CLIs
├── src/
│   ├── data/                # Ingestion, Pandera schema validation, stateless preprocessing
│   ├── features/            # 8 domain-engineered features and ColumnTransformer routing
│   ├── models/              # Pipeline factory, training, calibration, fairness, threshold, evaluation
│   ├── monitoring/          # Reference builder, PSI / Chi-squared / prediction drift detector
│   ├── serving/             # FastAPI app, Pydantic schemas, thread-safe model & SHAP loader
│   └── utils/               # Typed YAML config loader and logging
├── tests/                   # Unit, data-validation, and FastAPI integration tests
└── main.py                  # Unified CLI (train, benchmark, monitor, serve)
```

---

## Documentation

- [System Architecture](docs/ARCHITECTURE.md)
- [REST API Reference](docs/API.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Drift Monitoring Guide](docs/MONITORING.md)
- [Contributing](CONTRIBUTING.md) · [Security Policy](SECURITY.md) · [License](LICENSE)
