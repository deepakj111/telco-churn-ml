"""
Thread-safe model loading and caching for the serving layer.

Loading strategy (fallback chain):
    1. MLflow Model Registry (when MLFLOW_TRACKING_URI is set)
    2. Local persisted artifact (`models/champion_pipeline.joblib`)
    3. Local training fallback (fits calibrated LightGBM pipeline on raw CSV)
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any

import joblib

from src.utils.logging import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()
_pipeline: Any | None = None
_explainer: Any | None = None
_threshold: float = 0.5
_model_info: dict[str, Any] = {}


def _try_load_from_mlflow() -> bool:
    """Attempt to load the model from MLflow Model Registry."""
    global _pipeline, _threshold, _model_info

    try:
        import mlflow
        import mlflow.sklearn

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if not tracking_uri:
            return False

        mlflow.set_tracking_uri(tracking_uri)

        from src.utils.config_loader import get_config

        cfg = get_config()
        model_name = cfg.model.registered_model_name
        stage = cfg.model.champion_stage
        model_uri = f"models:/{model_name}/{stage}"

        logger.info("Loading model from MLflow: %s (stage: %s)", model_name, stage)
        _pipeline = mlflow.sklearn.load_model(model_uri)

        try:
            client = mlflow.MlflowClient()
            versions = client.get_latest_versions(model_name, stages=[stage])
            if versions:
                run_id = versions[0].run_id
                run = client.get_run(run_id)
                _threshold = float(run.data.metrics.get("optimal_threshold", 0.5))
                _model_info = {
                    "model_name": model_name,
                    "model_version": versions[0].version,
                    "mlflow_run_id": run_id,
                    "optimal_threshold": _threshold,
                    "algorithm": run.data.tags.get("model_type", "unknown"),
                    "feature_count": int(run.data.tags.get("feature_count", "0")),
                    "source": "mlflow_registry",
                }
        except Exception as meta_err:
            logger.warning("Model loaded but metadata retrieval failed: %s", meta_err)
            _model_info = {
                "model_name": model_name,
                "source": "mlflow_registry",
                "optimal_threshold": _threshold,
            }

        logger.info("Model loaded from MLflow — threshold: %.2f", _threshold)
        return True
    except Exception as e:
        logger.debug("MLflow load failed: %s", e)
        return False


def _try_load_from_disk() -> bool:
    """Attempt to load champion model from local models/ directory."""
    global _pipeline, _threshold, _model_info

    model_path = Path("models/champion_pipeline.joblib")
    meta_path = Path("models/model_metadata.json")

    if not model_path.exists():
        return False

    try:
        logger.info("Loading model from local artifact: %s", model_path)
        _pipeline = joblib.load(model_path)

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                _model_info = json.load(f)
                _threshold = float(_model_info.get("optimal_threshold", 0.5))
        else:
            _threshold = 0.5
            _model_info = {
                "model_name": "customer-churn-lgbm",
                "source": "local_disk",
                "optimal_threshold": _threshold,
            }

        logger.info("Model loaded from local disk — threshold: %.2f", _threshold)
        return True
    except Exception as e:
        logger.warning("Failed to load local model artifact: %s", e)
        return False


def _train_local_model() -> None:
    """Train a calibrated model locally when no artifact/MLflow model is present."""
    global _pipeline, _threshold, _model_info

    logger.info("Training local model fallback...")

    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.model_selection import StratifiedKFold, train_test_split

    from src.data.ingest import load_for_training
    from src.data.preprocess import run_preprocessing
    from src.data.validate import validate_raw_data
    from src.models.pipeline import build_pipeline
    from src.models.threshold import find_cost_optimal_threshold
    from src.utils.config_loader import get_config

    cfg = get_config()
    raw_df = load_for_training()
    validated_df = validate_raw_data(raw_df)
    X, y = run_preprocessing(validated_df)

    X_trainval, _X_test, y_trainval, _y_test = train_test_split(
        X,
        y,
        test_size=cfg.training.test_size,
        random_state=cfg.training.random_state,
        stratify=y,
    )
    relative_val_size = cfg.training.val_size / (1.0 - cfg.training.test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=relative_val_size,
        random_state=cfg.training.random_state,
        stratify=y_trainval,
    )

    cv = StratifiedKFold(
        n_splits=cfg.training.cv_folds,
        shuffle=True,
        random_state=cfg.training.random_state,
    )
    calibrated_pipeline = CalibratedClassifierCV(
        estimator=build_pipeline(),
        method="sigmoid",
        cv=cv,
    )
    calibrated_pipeline.fit(X_train, y_train)

    y_val_proba = calibrated_pipeline.predict_proba(X_val)[:, 1]
    threshold = find_cost_optimal_threshold(y_val.values, y_val_proba)

    _pipeline = calibrated_pipeline
    _threshold = threshold
    _model_info = {
        "model_name": cfg.model.registered_model_name,
        "model_version": "local-dev",
        "mlflow_run_id": None,
        "optimal_threshold": _threshold,
        "algorithm": cfg.model.algorithm,
        "feature_count": len(X_train.columns),
        "source": "local_training",
    }
    logger.info("Local model trained — threshold: %.2f", _threshold)


def _ensure_loaded() -> None:
    """Ensure the model is loaded once in a thread-safe manner."""
    if _pipeline is not None:
        return

    with _lock:
        if _pipeline is not None:
            return

        if _try_load_from_mlflow():
            return
        if _try_load_from_disk():
            return

        try:
            _train_local_model()
        except Exception as e:
            raise RuntimeError(
                "Failed to load model from MLflow, local disk, and local training: "
                f"{e}. Ensure data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv exists."
            ) from e


def get_model() -> Any:
    """Return the cached fitted prediction pipeline."""
    _ensure_loaded()
    return _pipeline


def get_explainer() -> tuple[Any, Any] | None:
    """Return a cached (base_pipeline, shap.TreeExplainer) pair."""
    global _explainer
    pipeline = get_model()

    # Unwrap CalibratedClassifierCV if present
    if (
        hasattr(pipeline, "calibrated_classifiers_")
        and pipeline.calibrated_classifiers_
    ):
        base_pipeline = pipeline.calibrated_classifiers_[0].estimator
    elif hasattr(pipeline, "estimator"):
        base_pipeline = pipeline.estimator
    else:
        base_pipeline = pipeline

    if _explainer is None:
        with _lock:
            if _explainer is None:
                try:
                    import shap

                    classifier = base_pipeline.named_steps["classifier"]
                    _explainer = shap.TreeExplainer(classifier)
                except Exception as e:
                    logger.warning("Failed to initialize SHAP TreeExplainer: %s", e)
                    return None

    return base_pipeline, _explainer


def get_threshold() -> float:
    """Return the cached decision threshold."""
    _ensure_loaded()
    return _threshold


def get_model_info() -> dict[str, Any]:
    """Return cached model metadata."""
    _ensure_loaded()
    return _model_info.copy()


def reload_model() -> None:
    """Force reload of model and clear cached SHAP explainer."""
    global _pipeline, _explainer, _threshold, _model_info
    with _lock:
        _pipeline = None
        _explainer = None
        _threshold = 0.5
        _model_info = {}
    _ensure_loaded()
