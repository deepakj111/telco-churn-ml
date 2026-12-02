# Changelog

All notable changes to `telco-churn-ml` are documented in this file.

## [0.2.0] - 2026-12-02

### Changed
- **Repository Rename & Simplification**: Renamed from `customer-churn-mlops` to `telco-churn-ml` and right-sized the stack for the 7,043-row Telco Customer Churn dataset.
- **Feature Engineering & Pipeline**: Consolidated 28 overlapping features into 8 orthogonal domain features (`src/features/feature_store.py`) and removed `SelectFromModel` from `src/models/pipeline.py`.
- **Training & Calibration Fixes**: Removed `scale_pos_weight` distortion, prevented calibration/threshold validation leakage in `src/models/train.py`, and adopted adaptive CV Platt calibration (`ECE <= 0.05` check) with a 4:1 asymmetric cost matrix (`FN=$200`, `FP=$50`).
- **Serving & Dashboard**: Streamlined `src/serving/api.py`, cached `shap.TreeExplainer`, and simplified `dashboards/streamlit_app.py` to prediction, batch scoring, and verified monitoring tabs.
- **Benchmark & Drift Verification**: Replaced stale benchmark/drift outputs with 5-fold CV comparisons (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `LightGBM`) and training-vs-test split drift checks.

### Removed
- Removed over-engineered or methodologically flawed modules: observational EconML uplift, MAPIE conformal prediction, PyTorch / FT-Transformer / TabPFN wrappers, Feast SQLite lookup, Prefect wrappers, Kubernetes HPA manifests, DVC/DagsHub config, and unused dependencies (`great-expectations`, `evidently`, `imbalanced-learn`, `optuna`, `xgboost`, `catboost`).

## [0.1.0] - 2026-10-11

### Added
- Initial Telco churn prediction pipeline, FastAPI `/api/v1` service, Prometheus metrics, Docker Compose stack, and GitHub Actions CI/CD workflows.
