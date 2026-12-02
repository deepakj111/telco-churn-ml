#!/usr/bin/env python
"""
Generate a data and prediction drift monitoring report.

Compares either a specified production CSV (--current) or the held-out 20%
test split against the saved training-split reference snapshot.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sklearn.model_selection import train_test_split  # noqa: E402

from src.data.ingest import load_for_training, load_raw_data  # noqa: E402
from src.data.preprocess import preprocess, run_preprocessing  # noqa: E402
from src.data.validate import validate_raw_data  # noqa: E402
from src.features.feature_store import engineer_features  # noqa: E402
from src.monitoring.drift_detector import DriftDetector  # noqa: E402
from src.monitoring.reference_builder import load_reference  # noqa: E402
from src.utils.config_loader import get_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def main(cli_args: list[str] | None = None) -> None:
    """Generate a drift monitoring report."""
    parser = argparse.ArgumentParser(description="Generate a drift monitoring report.")
    parser.add_argument(
        "--current",
        type=str,
        default=None,
        help=(
            "Path to current production CSV. "
            "If omitted, evaluates held-out 20% test split against training reference."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results/metrics/drift_results.json",
        help="Path to save the JSON drift report.",
    )
    args = parser.parse_args(cli_args)

    cfg = get_config()
    reference_df, reference_proba = load_reference()

    if args.current is not None:
        logger.info("Loading current data from: %s", args.current)
        current_raw = load_raw_data(args.current)
        current_validated = validate_raw_data(current_raw)
        current_clean = preprocess(current_validated)
        if "Churn" in current_clean.columns:
            current_clean = current_clean.drop(columns=["Churn"])
    else:
        logger.info("Evaluating held-out test split against training reference.")
        raw_df = load_for_training()
        validated_df = validate_raw_data(raw_df)
        X, y = run_preprocessing(validated_df)
        _, current_clean, _, _ = train_test_split(
            X,
            y,
            test_size=cfg.training.test_size,
            random_state=cfg.training.random_state,
            stratify=y,
        )

    current_engineered = engineer_features(current_clean)

    current_proba = None
    champion_path = Path("models/champion_pipeline.joblib")
    if champion_path.exists():
        try:
            import joblib

            pipeline = joblib.load(champion_path)
            current_proba = pipeline.predict_proba(current_clean)[:, 1]
        except Exception as e:
            logger.warning("Could not compute current model probabilities: %s", e)

    detector = DriftDetector(reference_df)
    report = detector.generate_report(
        current_df=current_engineered,
        reference_proba=reference_proba,
        current_proba=current_proba,
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report.to_dict(), f, indent=2, default=str)

    md_report_path = Path("results/DRIFT_MONITORING_REPORT.md")
    drift_status_badge = (
        "**DRIFT DETECTED**"
        if report.overall_drift_detected
        else "**NO DRIFT DETECTED (STABLE)**"
    )
    drifted_list = (
        "\n".join(f"- `{feat}`" for feat in report.drifted_features)
        if report.drifted_features
        else "_None. All monitored features align with the training baseline._"
    )

    psi_rows = []
    if report.numerical_drift:
        for item in sorted(
            report.numerical_drift, key=lambda x: x.drift_score, reverse=True
        ):
            status = "Drifted" if item.is_drifted else "Stable"
            psi_rows.append(
                f"| `{item.feature_name}` | {item.drift_score:.4f} | {status} |"
            )
    psi_table = (
        "\n".join(psi_rows)
        if psi_rows
        else "| _No numerical features recorded_ | - | - |"
    )

    pred_drift_display = (
        f"`{report.prediction_drift_score:.4f}`"
        if report.prediction_drift_score is not None
        else "`N/A`"
    )

    psi_thresh = cfg.monitoring.psi_threshold
    chi_alpha = cfg.monitoring.chi_squared_alpha
    pred_thresh = cfg.monitoring.prediction_drift_threshold

    md_content = "\n".join(
        [
            "# Drift Monitoring Report",
            "",
            f"**Generated:** {report.timestamp}",
            (
                f"**Comparison:** Held-out batch (`{report.current_shape[0]}` rows) "
                f"vs. training split (`{report.reference_shape[0]}` rows)"
            ),
            "",
            "## Summary",
            "",
            "| Dimension | Value | Status |",
            "|---|---|---|",
            (
                f"| Overall Drift Detected | `{report.overall_drift_detected}` | "
                f"{drift_status_badge} |"
            ),
            f"| Reference Rows (Train) | `{report.reference_shape[0]}` | Baseline |",
            f"| Evaluation Rows | `{report.current_shape[0]}` | Monitored batch |",
            (
                f"| Drifted Features | `{len(report.drifted_features)}` | "
                f"PSI >= {psi_thresh} or Chi2 p < {chi_alpha} |"
            ),
            (
                f"| Prediction Drift (Mean Shift) | {pred_drift_display} | "
                f"Threshold: {pred_thresh} |"
            ),
            "",
            "## Numerical Feature PSI",
            "",
            "| Feature | PSI | Status |",
            "|---|---|---|",
            psi_table,
            "",
            "## Drifted Features",
            "",
            drifted_list,
            "",
            "## Next Steps",
            "",
            (
                "If feature or prediction drift exceeds configured thresholds on new "
                "production data, retrain the pipeline with "
                "`poetry run python main.py train`."
            ),
            "",
        ]
    )

    with open(md_report_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"\nDrift report saved to {output_path} and {md_report_path}")
    print(f"Overall drift detected: {report.overall_drift_detected}")
    print(
        f"Drifted features ({len(report.drifted_features)}): {report.drifted_features}"
    )


if __name__ == "__main__":
    main()
