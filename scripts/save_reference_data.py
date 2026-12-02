#!/usr/bin/env python
"""
Save the training split as the drift monitoring reference snapshot.

Uses the canonical 70% training split (matching src/models/train.py) so drift
monitoring compares incoming/held-out batches against the actual training
distribution rather than the whole dataset.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import joblib  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from src.data.ingest import load_for_training  # noqa: E402
from src.data.preprocess import run_preprocessing  # noqa: E402
from src.data.validate import validate_raw_data  # noqa: E402
from src.features.feature_store import engineer_features  # noqa: E402
from src.monitoring.reference_builder import build_reference  # noqa: E402
from src.utils.config_loader import get_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

logger = get_logger(__name__)


def main() -> None:
    """Build and save the reference dataset from the training split."""
    cfg = get_config()
    raw_df = load_for_training()
    validated_df = validate_raw_data(raw_df)
    X, y = run_preprocessing(validated_df)

    # Match the exact training split from src/models/train.py
    X_trainval, _, y_trainval, _ = train_test_split(
        X,
        y,
        test_size=cfg.training.test_size,
        random_state=cfg.training.random_state,
        stratify=y,
    )
    relative_val_size = cfg.training.val_size / (1.0 - cfg.training.test_size)
    X_train, _, y_train, _ = train_test_split(
        X_trainval,
        y_trainval,
        test_size=relative_val_size,
        random_state=cfg.training.random_state,
        stratify=y_trainval,
    )

    X_engineered = engineer_features(X_train)

    predictions = None
    champion_path = Path("models/champion_pipeline.joblib")
    if champion_path.exists():
        try:
            pipeline = joblib.load(champion_path)
            predictions = pipeline.predict_proba(X_train)[:, 1]
        except Exception as e:
            logger.warning("Could not compute reference predictions: %s", e)

    output_dir = build_reference(
        X=X_engineered,
        y=y_train,
        predictions=predictions,
        model_version="champion",
    )

    print(f"\nReference dataset saved to {output_dir.resolve()}")
    print(f"  Rows (train split): {len(X_engineered)}")
    print(f"  Features:           {len(X_engineered.columns)}")
    print(f"  Churn rate:         {y_train.mean():.2%}")


if __name__ == "__main__":
    main()
