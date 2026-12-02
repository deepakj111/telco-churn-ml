"""
Streamlit Dashboard for Telco Customer Churn Prediction.

Stateless UI client communicating with the FastAPI prediction service:
    1. Single Prediction — score one customer and inspect top SHAP drivers
    2. Batch Scoring     — upload a CSV and download batch churn predictions
    3. Model & Drift     — view verified metrics, benchmark comparison, and drift status
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
METRICS_DIR = Path("results/metrics")


def _load_json(filename: str) -> dict[str, Any] | None:
    path = METRICS_DIR / filename
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return dict(json.load(f))


def check_api_health() -> dict[str, Any] | None:
    try:
        resp = httpx.get(f"{API_URL}/health", timeout=3.0)
        return dict(resp.json()) if resp.status_code == 200 else None
    except Exception:
        return None


def predict_single(payload: dict[str, Any]) -> dict[str, Any] | None:
    try:
        resp = httpx.post(f"{API_URL}/api/v1/predict", json=payload, timeout=15.0)
        if resp.status_code == 200:
            return dict(resp.json())
        st.error(f"API error ({resp.status_code}): {resp.text}")
        return None
    except Exception as e:
        st.error(f"Could not reach API at {API_URL}: {e}")
        return None


def predict_batch(customers: list[dict[str, Any]]) -> dict[str, Any] | None:
    try:
        resp = httpx.post(
            f"{API_URL}/api/v1/predict/batch",
            json={"customers": customers},
            timeout=30.0,
        )
        if resp.status_code == 200:
            return dict(resp.json())
        st.error(f"Batch API error ({resp.status_code}): {resp.text}")
        return None
    except Exception as e:
        st.error(f"Could not reach API at {API_URL}: {e}")
        return None


st.set_page_config(
    page_title="Telco Churn Prediction",
    page_icon="📊",
    layout="wide",
)

st.title("Telco Customer Churn Prediction")
st.caption(
    "Calibrated LightGBM pipeline · Cost-optimal thresholding · SHAP explanations"
)

with st.sidebar:
    st.subheader("API Status")
    health = check_api_health()
    if health and health.get("model_loaded"):
        st.success(f"Connected ({health.get('status')})")
    elif health:
        st.warning("API reachable — model warming up")
    else:
        st.error(f"API unreachable at {API_URL}")

    prod_metrics = _load_json("production_pipeline_results.json")
    if prod_metrics:
        st.divider()
        st.subheader("Champion Snapshot")
        st.metric("Test ROC-AUC", f"{prod_metrics.get('roc_auc', 0):.4f}")
        st.metric("Test PR-AUC", f"{prod_metrics.get('pr_auc', 0):.4f}")
        st.metric(
            "Decision Threshold", f"{prod_metrics.get('optimal_threshold', 0):.2f}"
        )

tab_single, tab_batch, tab_monitor = st.tabs(
    ["Single Prediction", "Batch Scoring", "Model & Drift"]
)

with tab_single:
    st.subheader("Score a Customer")
    c1, c2, c3 = st.columns(3)

    with c1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", min_value=0, max_value=72, value=6)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

    with c2:
        phone_service = st.selectbox("Phone Service", ["Yes", "No"])
        multiple_lines = st.selectbox(
            "Multiple Lines", ["No", "Yes", "No phone service"]
        )
        internet_service = st.selectbox(
            "Internet Service", ["Fiber optic", "DSL", "No"]
        )
        online_security = st.selectbox(
            "Online Security", ["No", "Yes", "No internet service"]
        )
        online_backup = st.selectbox(
            "Online Backup", ["No", "Yes", "No internet service"]
        )
        device_protection = st.selectbox(
            "Device Protection", ["No", "Yes", "No internet service"]
        )

    with c3:
        tech_support = st.selectbox(
            "Tech Support", ["No", "Yes", "No internet service"]
        )
        streaming_tv = st.selectbox(
            "Streaming TV", ["No", "Yes", "No internet service"]
        )
        streaming_movies = st.selectbox(
            "Streaming Movies", ["No", "Yes", "No internet service"]
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        )
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=1.0, max_value=200.0, value=79.50
        )
        total_charges = st.number_input(
            "Total Charges ($)",
            min_value=0.0,
            max_value=20000.0,
            value=round(monthly_charges * max(tenure, 1), 2),
        )

    if st.button("Predict Churn", type="primary"):
        payload = {
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": monthly_charges,
            "TotalCharges": total_charges,
        }
        result = predict_single(payload)
        if result:
            m1, m2, m3 = st.columns(3)
            m1.metric("Churn Probability", f"{result['churn_probability']:.1%}")
            m2.metric("Risk Tier", result["risk_tier"])
            m3.metric(
                "Action",
                "Flag for Outreach" if result["will_churn"] else "No Action",
            )
            if result.get("explainability"):
                st.markdown("**Top SHAP Drivers (log-odds contribution)**")
                shap_df = pd.DataFrame(
                    [
                        {"Feature": k, "SHAP Value": round(v, 4)}
                        for k, v in result["explainability"].items()
                    ]
                )
                st.dataframe(shap_df, use_container_width=True, hide_index=True)

with tab_batch:
    st.subheader("Batch Customer Scoring")
    uploaded = st.file_uploader("Upload Telco CSV", type=["csv"])
    if uploaded is not None:
        raw_df = pd.read_csv(uploaded)
        st.write(f"Loaded {len(raw_df)} rows.")
        score_df = raw_df.drop(
            columns=[c for c in ("customerID", "Churn") if c in raw_df.columns]
        ).copy()
        if "TotalCharges" in score_df.columns:
            score_df["TotalCharges"] = pd.to_numeric(
                score_df["TotalCharges"], errors="coerce"
            ).fillna(score_df.get("MonthlyCharges", 0.0))

        if st.button("Run Batch Scoring"):
            records = score_df.to_dict(orient="records")
            all_preds: list[dict[str, Any]] = []
            for start in range(0, len(records), 100):
                chunk = records[start : start + 100]
                batch_res = predict_batch(chunk)
                if not batch_res:
                    break
                all_preds.extend(batch_res["predictions"])

            if len(all_preds) == len(records):
                out_df = raw_df.copy()
                out_df["churn_probability"] = [
                    p["churn_probability"] for p in all_preds
                ]
                out_df["risk_tier"] = [p["risk_tier"] for p in all_preds]
                out_df["will_churn"] = [p["will_churn"] for p in all_preds]
                st.dataframe(out_df.head(50), use_container_width=True)
                st.download_button(
                    "Download Predictions CSV",
                    data=out_df.to_csv(index=False).encode("utf-8"),
                    file_name="churn_predictions.csv",
                    mime="text/csv",
                )

with tab_monitor:
    st.subheader("Production Metrics & Drift Status")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("**Model Benchmark (5-Fold CV)**")
        bench = _load_json("benchmark_results.json")
        if bench:
            rows = [
                {
                    "Model": name,
                    "ROC-AUC": m["ROC-AUC"],
                    "PR-AUC": m["PR-AUC"],
                    "Brier": m["Brier"],
                    "Latency (ms/sample)": m["Latency_ms_per_sample"],
                }
                for name, m in bench.items()
                if isinstance(m, dict) and "ROC-AUC" in m
            ]
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("Run `poetry run python main.py benchmark` to generate benchmarks.")

    with col_b:
        st.markdown("**Drift Check (Evaluation Split vs. Training Reference)**")
        drift = _load_json("drift_results.json")
        if drift:
            st.metric(
                "Overall Drift Detected",
                "Yes" if drift.get("overall_drift_detected") else "No",
            )
            st.metric("Drifted Features", str(drift.get("n_drifted_features", 0)))
            if drift.get("features"):
                feat_df = pd.DataFrame(drift["features"]).sort_values(
                    "drift_score", ascending=False
                )
                st.dataframe(
                    feat_df.head(10), use_container_width=True, hide_index=True
                )
        else:
            st.info("Run `poetry run python main.py monitor` to generate drift report.")
