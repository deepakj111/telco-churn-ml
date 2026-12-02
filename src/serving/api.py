"""
FastAPI application for the Telco Customer Churn Prediction API.

Endpoints:
    POST /predict         (and /api/v1/predict)       Single customer prediction + SHAP
    POST /predict/batch   (and /api/v1/predict/batch) Batch prediction (1-100 customers)
    GET  /health          (and /api/v1/health)        Liveness probe
    GET  /readiness       (and /api/v1/readiness)     Readiness probe (model loaded)
    GET  /model/info      (and /api/v1/model/info)    Active model metadata
    GET  /metrics                                     Prometheus metrics scrape endpoint
"""

from __future__ import annotations

import os
import time
import uuid
from collections import defaultdict
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Awaitable, Callable

import numpy as np
import pandas as pd
from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from src import __version__
from src.serving.model_loader import (
    get_explainer,
    get_model,
    get_model_info,
    get_threshold,
)
from src.serving.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    CustomerFeatures,
    ErrorDetail,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
    RiskTier,
)
from src.utils.logging import get_logger

logger = get_logger(__name__)

# Prometheus metrics
PREDICTION_REQUEST_COUNT = Counter(
    "prediction_requests_total", "Total prediction requests", ["endpoint"]
)
PREDICTION_ERROR_COUNT = Counter(
    "prediction_errors_total", "Total prediction errors", ["endpoint"]
)
PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds", "Prediction latency", ["endpoint"]
)
CHURN_PROBABILITY_HISTOGRAM = Histogram(
    "churn_prediction_probability",
    "Distribution of churn probabilities predicted",
    buckets=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Pre-load the model on startup so first requests avoid cold-start delay."""
    logger.info("Starting Telco Customer Churn Prediction API...")
    try:
        get_model()
        get_explainer()
        logger.info("Model and SHAP explainer loaded during startup.")
    except Exception as e:
        logger.warning("Model pre-loading failed (will retry on request): %s", e)
    yield
    logger.info("Shutting down Telco Customer Churn Prediction API.")


app = FastAPI(
    title="Telco Customer Churn Prediction API",
    description=(
        "REST API for predicting customer churn with calibrated LightGBM "
        "probabilities, cost-optimal thresholding, and local SHAP attributions."
    ),
    version=__version__,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorDetail(
            error="http_error",
            message=str(exc.detail),
            request_id=request_id,
        ).model_dump(),
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    request_id = getattr(request.state, "request_id", None)
    logger.error(
        "Unhandled exception [request_id=%s]: %s", request_id, exc, exc_info=True
    )
    return JSONResponse(
        status_code=500,
        content=ErrorDetail(
            error="internal_error",
            message=(
                "An unexpected error occurred. Contact support with the request_id."
            ),
            request_id=request_id,
        ).model_dump(),
    )


RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "true").lower() in (
    "true",
    "1",
    "yes",
)
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "600"))


class SlidingWindowRateLimiter:
    """In-memory sliding-window rate limiter per client IP."""

    def __init__(self, max_requests: int = 600, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: dict[str, list[float]] = defaultdict(list)

    def check(self, client_ip: str) -> tuple[bool, int]:
        now = time.time()
        cutoff = now - self.window_seconds
        valid = [t for t in self._requests.get(client_ip, []) if t > cutoff]
        if len(valid) >= self.max_requests:
            self._requests[client_ip] = valid
            return False, 0
        valid.append(now)
        self._requests[client_ip] = valid
        return True, self.max_requests - len(valid)

    def reset(self) -> None:
        self._requests.clear()


rate_limiter = SlidingWindowRateLimiter(max_requests=RATE_LIMIT_PER_MINUTE)
v1_router = APIRouter()

_PROBE_OR_DOC_PATHS = frozenset(
    {
        "/health",
        "/readiness",
        "/metrics",
        "/docs",
        "/redoc",
        "/openapi.json",
        "/api/v1/health",
        "/api/v1/readiness",
    }
)


@app.middleware("http")
async def add_request_id_and_security_headers(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Attach request ID, enforce rate limits, and set OWASP security headers."""
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id

    if RATE_LIMIT_ENABLED and request.url.path not in _PROBE_OR_DOC_PATHS:
        client_ip = request.headers.get(
            "X-Forwarded-For", request.client.host if request.client else "unknown"
        )
        if "," in client_ip:
            client_ip = client_ip.split(",")[0].strip()
        allowed, remaining = rate_limiter.check(client_ip)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content=ErrorDetail(
                    error="rate_limit_exceeded",
                    message=(
                        "Too Many Requests: Rate limit exceeded. Please retry later."
                    ),
                    request_id=request_id,
                ).model_dump(),
                headers={
                    "Retry-After": "60",
                    "X-RateLimit-Limit": str(RATE_LIMIT_PER_MINUTE),
                    "X-RateLimit-Remaining": "0",
                    "X-Request-ID": request_id,
                    "X-Content-Type-Options": "nosniff",
                    "X-Frame-Options": "DENY",
                },
            )
    else:
        remaining = RATE_LIMIT_PER_MINUTE

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-RateLimit-Limit"] = str(RATE_LIMIT_PER_MINUTE)
    response.headers["X-RateLimit-Remaining"] = str(remaining)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cache-Control"] = "no-store"
    response.headers["Strict-Transport-Security"] = (
        "max-age=31536000; includeSubDomains"
    )
    return response


def _customers_to_dataframe(customers: list[CustomerFeatures]) -> pd.DataFrame:
    """Convert Pydantic CustomerFeatures records into a pipeline-ready DataFrame."""
    rows = []
    for customer in customers:
        row = customer.model_dump(mode="json")
        row["SeniorCitizen"] = str(row["SeniorCitizen"])
        rows.append(row)
    return pd.DataFrame(rows)


def _explain_predictions(df: pd.DataFrame) -> list[dict[str, float] | None]:
    """Compute top-3 SHAP feature contributions per row using cached TreeExplainer."""
    try:
        explainer_pair = get_explainer()
        if explainer_pair is None:
            return [None] * len(df)

        base_pipeline, explainer = explainer_pair
        X_eng = base_pipeline.named_steps["feature_engineering"].transform(df)
        X_prep = base_pipeline.named_steps["preprocessor"].transform(X_eng)
        feature_names = list(
            base_pipeline.named_steps["preprocessor"].get_feature_names_out()
        )

        shap_values = explainer.shap_values(X_prep)
        if isinstance(shap_values, list):
            sv_array = np.asarray(shap_values[1])
        elif hasattr(shap_values, "values"):
            sv_array = np.asarray(shap_values.values)
        else:
            sv_array = np.asarray(shap_values)

        explanations: list[dict[str, float] | None] = []
        for i in range(len(df)):
            contribs = {
                feat: float(val) for feat, val in zip(feature_names, sv_array[i])
            }
            top_3 = dict(
                sorted(contribs.items(), key=lambda item: abs(item[1]), reverse=True)[
                    :3
                ]
            )
            explanations.append(top_3)
        return explanations
    except Exception as e:
        logger.warning("SHAP explanation failed: %s", e)
        return [None] * len(df)


def _predict_batch_df(df: pd.DataFrame, request_id: str) -> list[PredictionResponse]:
    """Run vectorized prediction and SHAP attribution over a DataFrame."""
    from src.models.threshold import get_risk_tier

    pipeline = get_model()
    threshold = get_threshold()

    probas = pipeline.predict_proba(df)[:, 1]
    explanations = _explain_predictions(df)

    results: list[PredictionResponse] = []
    for i, proba in enumerate(probas):
        p = float(proba)
        results.append(
            PredictionResponse(
                churn_probability=round(p, 4),
                risk_tier=RiskTier(get_risk_tier(p)),
                will_churn=p >= threshold,
                threshold_used=round(threshold, 4),
                explainability=explanations[i],
                request_id=request_id,
            )
        )
    return results


@v1_router.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check() -> HealthResponse:
    """Liveness check returning model load state."""
    from src.serving.model_loader import _pipeline

    loaded = _pipeline is not None
    return HealthResponse(
        status="healthy" if loaded else "degraded",
        model_loaded=loaded,
        version=__version__,
    )


@v1_router.get("/readiness", response_model=HealthResponse, tags=["System"])
async def readiness_check() -> HealthResponse:
    """Readiness probe verifying the model is loaded and ready for traffic."""
    try:
        get_model()
        return HealthResponse(status="ready", model_loaded=True, version=__version__)
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Model not ready: {e}")


@v1_router.get("/model/info", response_model=ModelInfoResponse, tags=["System"])
async def model_info() -> ModelInfoResponse:
    """Return active model metadata and threshold configuration."""
    try:
        info = get_model_info()
        return ModelInfoResponse(
            model_name=info.get("model_name", "unknown"),
            model_version=info.get("model_version"),
            optimal_threshold=round(get_threshold(), 4),
            algorithm=info.get("algorithm", "LightGBM"),
            feature_count=info.get("feature_count", 19),
            mlflow_run_id=info.get("mlflow_run_id"),
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/metrics", tags=["System"])
async def get_metrics() -> Response:
    """Expose Prometheus telemetry metrics."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@v1_router.post("/predict", response_model=PredictionResponse, tags=["Predictions"])
async def predict(customer: CustomerFeatures, request: Request) -> PredictionResponse:
    """Predict churn probability, risk tier, and top-3 SHAP drivers for one customer."""
    request_id = request.state.request_id
    PREDICTION_REQUEST_COUNT.labels(endpoint="predict").inc()
    start_time = time.perf_counter()

    try:
        df = _customers_to_dataframe([customer])
        response = _predict_batch_df(df, request_id)[0]

        PREDICTION_LATENCY.labels(endpoint="predict").observe(
            time.perf_counter() - start_time
        )
        CHURN_PROBABILITY_HISTOGRAM.observe(response.churn_probability)
        return response
    except RuntimeError as e:
        PREDICTION_ERROR_COUNT.labels(endpoint="predict").inc()
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        PREDICTION_ERROR_COUNT.labels(endpoint="predict").inc()
        logger.error(
            "Prediction failed [request_id=%s]: %s", request_id, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")


@v1_router.post(
    "/predict/batch", response_model=BatchPredictionResponse, tags=["Predictions"]
)
async def predict_batch(
    batch: BatchPredictionRequest, request: Request
) -> BatchPredictionResponse:
    """Predict churn for a batch of 1-100 customers."""
    request_id = request.state.request_id
    PREDICTION_REQUEST_COUNT.labels(endpoint="predict_batch").inc()
    start_time = time.perf_counter()

    try:
        df = _customers_to_dataframe(batch.customers)
        predictions = _predict_batch_df(df, request_id)

        high = sum(1 for p in predictions if p.risk_tier == RiskTier.HIGH)
        med = sum(1 for p in predictions if p.risk_tier == RiskTier.MEDIUM)
        low = sum(1 for p in predictions if p.risk_tier == RiskTier.LOW)
        avg_prob = round(
            sum(p.churn_probability for p in predictions) / len(predictions), 4
        )

        PREDICTION_LATENCY.labels(endpoint="predict_batch").observe(
            time.perf_counter() - start_time
        )
        for p in predictions:
            CHURN_PROBABILITY_HISTOGRAM.observe(p.churn_probability)

        return BatchPredictionResponse(
            predictions=predictions,
            total_customers=len(predictions),
            high_risk_count=high,
            medium_risk_count=med,
            low_risk_count=low,
            avg_churn_probability=avg_prob,
            request_id=request_id,
        )
    except RuntimeError as e:
        PREDICTION_ERROR_COUNT.labels(endpoint="predict_batch").inc()
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        PREDICTION_ERROR_COUNT.labels(endpoint="predict_batch").inc()
        logger.error(
            "Batch prediction failed [request_id=%s]: %s", request_id, e, exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {e}")


app.include_router(v1_router, prefix="/api/v1")
app.include_router(v1_router)
