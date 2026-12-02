"""
Training orchestration — end-to-end training pipeline in one callable function.

Flow:
    1. Load, validate (Pandera), and preprocess raw data
    2. Stratified train / val / test split (70 / 10 / 20)
    3. 5-fold cross-validation on training split
    4. Fit pipeline with 5-fold out-of-fold Platt (sigmoid) calibration on X_train
    5. Tune cost-optimal decision threshold on untouched validation split (X_val)
    6. Evaluate once on held-out test split (X_test) + calibration & fairness checks
    7. Log run to MLflow (local sqlite fallback if MLFLOW_TRACKING_URI is unset)
    8. Persist champion artifact and metrics JSON to models/ and results/metrics/
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from dotenv import load_dotenv
from mlflow.models import infer_signature
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from src.data.ingest import load_for_training
from src.data.preprocess import run_preprocessing
from src.data.validate import validate_raw_data
from src.models.calibration_diagnostics import compute_calibration_report
from src.models.evaluate import evaluate, print_evaluation_report
from src.models.fairness_audit import run_fairness_audit
from src.models.pipeline import build_pipeline
from src.models.threshold import find_cost_optimal_threshold, find_f1_optimal_threshold
from src.utils.config_loader import get_config
from src.utils.logging import get_logger

logger = get_logger(__name__)


def build_training_data() -> tuple[pd.DataFrame, pd.Series]:
    """Load, validate, and preprocess the canonical training dataset."""
    logger.info("Building training data...")
    raw_df = load_for_training()
    validated_df = validate_raw_data(raw_df)
    X, y = run_preprocessing(validated_df)

    logger.info(
        "Training data ready — X: %s, y: %s, churn rate: %.2f%%",
        X.shape,
        y.shape,
        y.mean() * 100,
    )
    return X, y


def _log_params_to_mlflow(pipeline: Any, cfg: Any) -> None:
    """Log estimator hyperparameters and split configuration to MLflow."""
    classifier = pipeline.named_steps["classifier"]
    mlflow.log_params(classifier.get_params())
    mlflow.log_param("test_size", cfg.training.test_size)
    mlflow.log_param("val_size", cfg.training.val_size)
    mlflow.log_param("cv_folds", cfg.training.cv_folds)
    mlflow.log_param("random_state", cfg.training.random_state)


def _log_metrics_to_mlflow(metrics: dict[str, Any], prefix: str = "") -> None:
    """Log numeric metric values to the active MLflow run."""
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            mlflow.log_metric(f"{prefix}{key}", value)


def _resolve_tracking_uri() -> str:
    """Use configured MLFLOW_TRACKING_URI or fall back to local SQLite store."""
    env_uri = os.getenv("MLFLOW_TRACKING_URI")
    if env_uri:
        return env_uri
    return "sqlite:///mlruns.db"


def run_training_experiment(
    params: dict[str, Any] | None = None,
    run_name: str | None = None,
) -> dict[str, Any]:
    """Run the full training, calibration, evaluation, and artifact export flow."""
    load_dotenv()
    cfg = get_config()

    mlflow.set_tracking_uri(_resolve_tracking_uri())
    mlflow.set_experiment(cfg.training.experiment_name)

    X, y = build_training_data()

    # 3-way stratified split: 70% train / 10% val (threshold) / 20% test (final eval)
    X_trainval, X_test, y_trainval, y_test = train_test_split(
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

    logger.info(
        "Split — train: %d rows, val: %d rows, test: %d rows",
        len(X_train),
        len(X_val),
        len(X_test),
    )

    pipeline = build_pipeline(params)

    if run_name is None:
        ts = datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_name = f"{cfg.model.algorithm}_churn_{ts}"

    with mlflow.start_run(run_name=run_name) as run:
        run_id = run.info.run_id
        logger.info("MLflow run started: %s (run_id: %s)", run_name, run_id)

        # 1. Cross-validation on training split
        cv = StratifiedKFold(
            n_splits=cfg.training.cv_folds,
            shuffle=True,
            random_state=cfg.training.random_state,
        )
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=cfg.training.cv_scoring,
            n_jobs=1,
        )
        cv_mean = round(float(cv_scores.mean()), 4)
        cv_std = round(float(cv_scores.std()), 4)
        mlflow.log_metric("cv_mean_roc_auc", cv_mean)
        mlflow.log_metric("cv_std_roc_auc", cv_std)
        logger.info("CV ROC-AUC: %.4f ± %.4f", cv_mean, cv_std)

        # 2. Fit pipeline on training split; apply CV sigmoid calibration if needed.
        # Regularized LightGBM trained with log-loss and scale_pos_weight=1 is often
        # naturally well-calibrated (ECE < 0.05), avoiding unnecessary 5-fold wrapping.
        raw_pipeline = build_pipeline(params)
        raw_pipeline.fit(X_train, y_train)

        val_raw_proba = raw_pipeline.predict_proba(X_val)[:, 1]
        from src.models.calibration_diagnostics import compute_ece

        raw_val_ece = compute_ece(y_val.values, val_raw_proba)
        if raw_val_ece > 0.05:
            logger.info(
                "Raw val ECE=%.4f > 0.05; applying 5-fold CV sigmoid calibration.",
                raw_val_ece,
            )
            serving_pipeline: Any = CalibratedClassifierCV(
                estimator=build_pipeline(params),
                method="sigmoid",
                cv=cv,
            )
            serving_pipeline.fit(X_train, y_train)
        else:
            logger.info(
                "Raw val ECE=%.4f <= 0.05; keeping naturally calibrated pipeline.",
                raw_val_ece,
            )
            serving_pipeline = raw_pipeline

        # 3. Tune decision threshold on untouched validation split
        y_val_proba = serving_pipeline.predict_proba(X_val)[:, 1]
        optimal_threshold = find_cost_optimal_threshold(y_val.values, y_val_proba)
        f1_threshold = find_f1_optimal_threshold(y_val.values, y_val_proba)
        mlflow.log_metric("optimal_threshold", optimal_threshold)
        mlflow.log_metric("f1_threshold", f1_threshold)

        # 4. Unbiased evaluation on held-out test split
        y_test_proba = serving_pipeline.predict_proba(X_test)[:, 1]
        test_metrics = evaluate(y_test.values, y_test_proba, optimal_threshold)
        _log_params_to_mlflow(raw_pipeline, cfg)
        _log_metrics_to_mlflow(test_metrics, prefix="test_")
        print_evaluation_report(test_metrics, split_name="Test")

        # 5. Calibration diagnostics (uncalibrated vs. CV-calibrated)
        y_test_proba_raw = raw_pipeline.predict_proba(X_test)[:, 1]
        cal_report = compute_calibration_report(
            y_true=y_test.values,
            y_prob_before=y_test_proba_raw,
            y_prob_after=y_test_proba,
        )
        _log_metrics_to_mlflow(cal_report.to_dict(), prefix="")
        logger.info("\n%s", cal_report.summary())

        # 6. Fairness / subgroup parity audit
        y_test_pred = (y_test_proba >= optimal_threshold).astype(int)
        sensitive_features = {}
        if "gender" in X_test.columns:
            sensitive_features["gender"] = X_test["gender"].values
        if "SeniorCitizen" in X_test.columns:
            sensitive_features["SeniorCitizen"] = X_test["SeniorCitizen"].values

        fairness_passed = True
        if sensitive_features:
            fairness_report = run_fairness_audit(
                y_true=y_test.values,
                y_pred=y_test_pred,
                y_prob=y_test_proba,
                sensitive_features=sensitive_features,
            )
            fairness_passed = fairness_report.overall_fair
            _log_metrics_to_mlflow(fairness_report.to_dict(), prefix="")
            mlflow.set_tag("fairness_overall", str(fairness_passed))
            logger.info("\n%s", fairness_report.summary())

        # 7. Performance gates check
        gates = cfg.model.performance_gates
        gates_passed = bool(
            test_metrics["roc_auc"] >= gates.min_roc_auc
            and test_metrics["pr_auc"] >= gates.min_pr_auc
            and test_metrics["recall"] >= gates.min_recall_at_threshold
        )
        mlflow.set_tag("gates_passed", str(gates_passed))
        mlflow.set_tag("model_type", cfg.model.algorithm)
        mlflow.set_tag("feature_count", str(len(X_train.columns)))

        # 8. Log model to MLflow
        signature = infer_signature(
            X_train, serving_pipeline.predict_proba(X_train)[:, 1]
        )
        mlflow.sklearn.log_model(
            sk_model=serving_pipeline,
            name="model",
            signature=signature,
            input_example=X_train.head(5),
        )
        logger.info("Model logged to MLflow (run_id: %s)", run_id)

    final_metrics: dict[str, Any] = {
        "model_name": cfg.model.model_name,
        "algorithm": cfg.model.algorithm,
        "feature_count": len(X_train.columns),
        "optimal_threshold": optimal_threshold,
        "f1_threshold": f1_threshold,
        "cv_mean_roc_auc": cv_mean,
        "cv_std_roc_auc": cv_std,
        **test_metrics,
        "brier_score": round(float(cal_report.post_brier["brier_score"]), 4),
        "ece": round(float(cal_report.post_ece), 4),
        "fairness_passed": fairness_passed,
        "gates_passed": gates_passed,
        "mlflow_run_id": run_id,
        "timestamp": datetime.datetime.now(tz=datetime.timezone.utc).isoformat(),
    }

    # Persist local serving artifacts and metrics summary
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(serving_pipeline, models_dir / "champion_pipeline.joblib")

    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(final_metrics, f, indent=2)

    metrics_dir = Path("results/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    with open(
        metrics_dir / "production_pipeline_results.json", "w", encoding="utf-8"
    ) as f:
        json.dump(final_metrics, f, indent=2)

    logger.info("Saved champion pipeline and metadata to %s", models_dir)
    return final_metrics
