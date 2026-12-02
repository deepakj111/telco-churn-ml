"""
sklearn Pipeline factory for the churn prediction model.

Builds a single serializable Pipeline object containing:
    1. feature_engineering : stateless FunctionTransformer(engineer_features)
    2. preprocessor        : ColumnTransformer (OneHotEncoder + StandardScaler + passthrough)
    3. classifier          : configured estimator (default: LGBMClassifier)
"""

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features.feature_store import (
    engineer_features,
    get_binary_features,
    get_categorical_features,
    get_numerical_features,
)
from src.utils.config_loader import get_config
from src.utils.logging import get_logger

logger = get_logger(__name__)

ALGORITHM_MAP = {
    "lightgbm": LGBMClassifier,
    "hist_gradient_boosting": HistGradientBoostingClassifier,
    "random_forest": RandomForestClassifier,
    "extra_trees": ExtraTreesClassifier,
    "gradient_boosting": GradientBoostingClassifier,
    "logistic_regression": LogisticRegression,
}


def _build_pipeline_steps(classifier) -> list[tuple[str, object]]:
    """Build the 3-step pipeline shared across training and benchmarking."""
    return [
        (
            "feature_engineering",
            FunctionTransformer(engineer_features, validate=False),
        ),
        (
            "preprocessor",
            get_preprocessor(),
        ),
        (
            "classifier",
            classifier,
        ),
    ]


def get_preprocessor() -> ColumnTransformer:
    """Build the ColumnTransformer routing categorical, numerical, and binary columns."""
    categorical = get_categorical_features()
    numerical = get_numerical_features()
    binary = get_binary_features()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    drop=None,
                ),
                categorical,
            ),
            (
                "num",
                StandardScaler(),
                numerical,
            ),
            (
                "bin",
                "passthrough",
                binary,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
    # Preserve feature names into downstream estimators and eliminate sklearn warnings
    preprocessor.set_output(transform="pandas")

    logger.debug(
        "Preprocessor built — categorical: %d, numerical: %d, binary: %d cols.",
        len(categorical),
        len(numerical),
        len(binary),
    )

    return preprocessor


def build_pipeline(params: dict | None = None) -> Pipeline:
    """Build an unfitted sklearn Pipeline using model_config.yaml and optional overrides."""
    cfg = get_config()
    algo_name = getattr(cfg.model, "algorithm", "lightgbm").lower()

    if algo_name not in ALGORITHM_MAP:
        raise ValueError(
            f"Unknown algorithm '{algo_name}' in config. "
            f"Must be one of {list(ALGORITHM_MAP.keys())}"
        )

    model_params = dict(cfg.model.hyperparameters)

    if params:
        model_params.update(params)
        logger.debug("Pipeline built with param overrides: %s", params)

    classifier_class = ALGORITHM_MAP[algo_name]
    classifier = classifier_class(**model_params)

    pipeline = Pipeline(steps=_build_pipeline_steps(classifier))
    logger.info("Pipeline built — classifier: %s", classifier_class.__name__)

    return pipeline


def build_baseline_pipeline(classifier) -> Pipeline:
    """Build an unfitted sklearn Pipeline for any compatible estimator."""
    pipeline = Pipeline(steps=_build_pipeline_steps(classifier))
    logger.debug(
        "Baseline pipeline built — classifier: %s",
        type(classifier).__name__,
    )
    return pipeline
