# REST API Reference

FastAPI serving layer implemented in [`src/serving/api.py`](../src/serving/api.py) with Pydantic v2 schemas in [`src/serving/schemas.py`](../src/serving/schemas.py).

Interactive Swagger UI is served at `http://localhost:8000/docs`. All functional routes are mounted under both `/api/v1/*` and root `/*`.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Liveness check (`status`, `model_loaded`, `version`) |
| `GET` | `/readiness` | Readiness check (`200` when model is loaded, `503` otherwise) |
| `GET` | `/model/info` | Active model name, algorithm, threshold, and MLflow run ID |
| `GET` | `/metrics` | Prometheus text-format metrics (`prediction_requests_total`, `prediction_latency_seconds`, `churn_prediction_probability`) |
| `POST` | `/api/v1/predict` | Single customer prediction with risk tier and top-3 SHAP drivers |
| `POST` | `/api/v1/predict/batch` | Vectorized batch scoring for 1–100 customers |

## Example Request & Response

```bash
curl -s -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 4,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 74.50,
    "TotalCharges": 298.00
  }' | python -m json.tool
```

Example response fields:
- `churn_probability`: calibrated churn probability `[0, 1]`
- `risk_tier`: `HIGH_RISK` ($\ge 0.60$), `MEDIUM_RISK` ($\ge 0.35$), or `LOW_RISK` ($< 0.35$)
- `will_churn`: boolean decision against `threshold_used` (`0.31`)
- `explainability`: top 3 SHAP feature contributions
- `request_id`: UUID4 matching the `X-Request-ID` response header

## Security & Rate Limiting

- Sliding-window per-IP rate limiting (`RATE_LIMIT_ENABLED`, `RATE_LIMIT_PER_MINUTE=600`), bypassing system probes (`/health`, `/readiness`, `/metrics`).
- Standard security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store`, `Strict-Transport-Security`).
