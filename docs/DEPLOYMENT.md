# Deployment Guide

## Local Development

```bash
git clone https://github.com/deepakj111/telco-churn-ml.git
cd telco-churn-ml
poetry install --with dev,dashboard
cp .env.example .env

poetry run python main.py train
poetry run python main.py serve --port 8000
```

## Docker Compose Stack

[`docker/docker-compose.yml`](../docker/docker-compose.yml) runs five services on a shared bridge network:

| Service | Port | Image / Dockerfile | Purpose |
|---|---|---|---|
| `api` | `8000` | [`docker/Dockerfile`](../docker/Dockerfile) | FastAPI model serving (`--only main` dependencies) |
| `dashboard` | `8501` | [`docker/Dockerfile.streamlit`](../docker/Dockerfile.streamlit) | Streamlit prediction & monitoring UI |
| `mlflow` | `5000` | `ghcr.io/mlflow/mlflow:v2.21.3` | Experiment tracking & model registry |
| `prometheus` | `9090` | `prom/prometheus:v2.45.0` | Metrics scraping (`api:8000/metrics`) |
| `grafana` | `3000` | `grafana/grafana:10.0.3` | Pre-provisioned monitoring dashboards |

```bash
make docker-build
make docker-up
make docker-down
```

## CI/CD

- **CI ([`.github/workflows/ci.yml`](../.github/workflows/ci.yml))**: Runs `black`, `isort`, `flake8`, `mypy`, `pytest --cov=src`, `pip-audit`, and validates both Docker image builds on every push/PR to `main`.
- **CD ([`.github/workflows/cd.yml`](../.github/workflows/cd.yml))**: Publishes `churn-api` and `churn-dashboard` images to `ghcr.io` on pushes to `main`.
