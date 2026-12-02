# System Architecture

## Design Goals

The codebase is organized into clear, decoupled layers (`data` → `features` → `models` → `serving` / `monitoring`) sized appropriately for a `7,043`-row tabular classification problem.

```text
data/raw/*.csv
   │
   ▼  src/data/ingest.py + validate.py (Pandera) + preprocess.py
Clean (X, y)
   │
   ├──▶ src/models/train.py ──▶ sklearn Pipeline (engineer_features -> ColumnTransformer -> LGBMClassifier)
   │                               ├── 5-fold CV on X_train (70%)
   │                               ├── Adaptive calibration check (ECE <= 0.05)
   │                               ├── Cost-matrix threshold optimization on X_val (10%)
   │                               ├── Evaluation + ECE + Fairness audit on X_test (20%)
   │                               └── Persisted to MLflow + models/champion_pipeline.joblib
   │
   ├──▶ src/monitoring/      ──▶ Training-split reference snapshot + PSI / Chi-squared drift checks
   │
   └──▶ src/serving/api.py   ──▶ FastAPI (/api/v1/predict, /batch, /health, /readiness, /metrics)
                                   ├── Cached model + cached shap.TreeExplainer
                                   ├── Streamlit UI (dashboards/streamlit_app.py)
                                   └── Prometheus -> Grafana
```

## Key Engineering Choices

### 1. Single Serializable `sklearn.Pipeline`
[`src/models/pipeline.py`](../src/models/pipeline.py) wraps [`engineer_features`](../src/features/feature_store.py), `ColumnTransformer` (`set_output(transform="pandas")`), and `LGBMClassifier` in one pipeline object so training and inference execute identical transformations.

### 2. Minimal, Non-Redundant Feature Engineering (8 Features)
Rather than creating dozens of collinear indicator flags, [`src/features/feature_store.py`](../src/features/feature_store.py) adds 8 orthogonal domain features:
- `tenure_group`, `service_adoption_count`, `charge_to_tenure_ratio`, `avg_charge_per_service`, `charges_gap`, `has_protection_bundle`, `is_auto_pay`, and `m2m_and_fiber`.

### 3. Adaptive Calibration & Leakage-Free Thresholding
In [`src/models/train.py`](../src/models/train.py), LightGBM is trained with log-loss (`scale_pos_weight=1`) rather than distortionary sample weighting. Raw validation ECE (`0.0303 <= 0.05`) is verified before deciding whether to apply 5-fold CV Platt scaling, keeping `X_val` strictly isolated for cost-matrix threshold optimization (`0.31`) and `X_test` untouched until final audit.

### 4. Model Fallback Chain & Cached SHAP
[`src/serving/model_loader.py`](../src/serving/model_loader.py) resolves the model via:
1. MLflow Registry (if `MLFLOW_TRACKING_URI` is set)
2. Local `models/champion_pipeline.joblib`
3. Local training fallback from `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`

`shap.TreeExplainer` is initialized once per loaded model and cached alongside it rather than reconstructed on every request.
