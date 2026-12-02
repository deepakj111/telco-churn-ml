"""
Tabular Model Benchmark Suite: Linear vs Bagging vs Gradient Boosting.

Runs 5-fold stratified cross-validation on identical splits across:
    - LogisticRegression (linear baseline)
    - RandomForestClassifier (bagging baseline)
    - HistGradientBoostingClassifier (scikit-learn native GBDT)
    - LightGBM (configured champion candidate)

Evaluates ROC-AUC, PR-AUC, F1, Brier Score, CV fit time, inference latency,
and pairwise statistical differences via the Nadeau-Bengio corrected t-test.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import (  # noqa: E402
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402

from src.data.ingest import load_for_training  # noqa: E402
from src.data.preprocess import run_preprocessing  # noqa: E402
from src.data.validate import validate_raw_data  # noqa: E402
from src.models.pipeline import build_baseline_pipeline, build_pipeline  # noqa: E402
from src.models.statistical_comparison import compare_models  # noqa: E402
from src.utils.config_loader import get_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def evaluate_model(
    model_name: str,
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cv_folds: int = 5,
    random_state: int = 42,
) -> dict:
    """Run stratified k-fold cross-validation and collect classification metrics."""
    logger.info("Evaluating %s via %d-fold CV...", model_name, cv_folds)
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    auc_scores: list[float] = []
    pr_auc_scores: list[float] = []
    f1_scores: list[float] = []
    brier_scores: list[float] = []
    fit_times: list[float] = []
    inference_times: list[float] = []

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        t0 = time.perf_counter()
        pipeline.fit(X_train, y_train)
        fit_times.append(time.perf_counter() - t0)

        t1 = time.perf_counter()
        y_pred_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = pipeline.predict(X_test)
        inf_time = time.perf_counter() - t1

        ms_per_sample = (inf_time / len(X_test)) * 1000
        auc_scores.append(roc_auc_score(y_test, y_pred_proba))
        pr_auc_scores.append(average_precision_score(y_test, y_pred_proba))
        f1_scores.append(f1_score(y_test, y_pred))
        brier_scores.append(brier_score_loss(y_test, y_pred_proba))
        inference_times.append(ms_per_sample)

    report = {
        "ROC-AUC": round(float(np.mean(auc_scores)), 4),
        "ROC-AUC_std": round(float(np.std(auc_scores)), 4),
        "PR-AUC": round(float(np.mean(pr_auc_scores)), 4),
        "F1": round(float(np.mean(f1_scores)), 4),
        "Brier": round(float(np.mean(brier_scores)), 4),
        "Fit_s_per_fold": round(float(np.mean(fit_times)), 3),
        "Latency_ms_per_sample": round(float(np.mean(inference_times)), 4),
        "fold_auc_scores": [round(float(s), 4) for s in auc_scores],
    }

    logger.info(
        "[%s] ROC-AUC: %.4f ± %.4f | PR-AUC: %.4f | Brier: %.4f | %.3f ms/sample",
        model_name,
        report["ROC-AUC"],
        report["ROC-AUC_std"],
        report["PR-AUC"],
        report["Brier"],
        report["Latency_ms_per_sample"],
    )
    return report


def run_all_benchmarks() -> dict:
    """Execute 5-fold CV comparison across tabular model families."""
    cfg = get_config()
    raw_df = load_for_training()
    validated_df = validate_raw_data(raw_df)
    X, y = run_preprocessing(validated_df)

    cv_folds = cfg.training.cv_folds
    seed = cfg.training.random_state

    candidates = {
        "LightGBM": build_pipeline(),
        "HistGradientBoosting": build_baseline_pipeline(
            HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=4,
                learning_rate=0.05,
                min_samples_leaf=30,
                random_state=seed,
            )
        ),
        "LogisticRegression": build_baseline_pipeline(
            LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
        ),
        "RandomForest": build_baseline_pipeline(
            RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=10,
                random_state=seed,
                n_jobs=-1,
            )
        ),
    }

    results = {
        name: evaluate_model(name, pipe, X, y, cv_folds=cv_folds, random_state=seed)
        for name, pipe in candidates.items()
    }

    sorted_results: dict = {
        name: metrics
        for name, metrics in sorted(
            results.items(), key=lambda item: item[1]["ROC-AUC"], reverse=True
        )
    }

    fold_scores = {
        name: np.array(metrics["fold_auc_scores"]) for name, metrics in results.items()
    }
    n_total = len(X)
    n_test_approx = n_total // cv_folds
    n_train_approx = n_total - n_test_approx

    comparison_report = compare_models(
        fold_scores=fold_scores,
        n_train=n_train_approx,
        n_test=n_test_approx,
        metric_name="ROC-AUC",
    )
    logger.info("\n%s", comparison_report.summary())
    sorted_results["statistical_comparison"] = comparison_report.to_dict()

    metrics_dir = Path("results/metrics")
    metrics_dir.mkdir(parents=True, exist_ok=True)
    out_path = metrics_dir / "benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sorted_results, f, indent=2)

    logger.info("Benchmarking suite complete. Results written to %s", out_path)
    return sorted_results


if __name__ == "__main__":
    run_all_benchmarks()
