# Security Policy

## Reporting a Vulnerability

If you discover a security issue in `telco-churn-ml`, please report it privately via GitHub Security Advisories or contact the repository maintainer directly rather than opening a public issue.

## Security Controls

- **Three-Tier Input Validation**: Pydantic v2 schemas (`src/serving/schemas.py`), Pandera DataFrame schema checks (`src/data/validate.py`), and explicit `ColumnTransformer` column routing (`src/models/pipeline.py`).
- **Rate Limiting**: In-memory sliding-window rate limiter (`RATE_LIMIT_ENABLED`, `RATE_LIMIT_PER_MINUTE=600`) returning HTTP `429` with `Retry-After` headers.
- **Response Hardening**: Standard security headers (`X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Cache-Control: no-store`, `Strict-Transport-Security`) and sanitized JSON error responses keyed by `request_id`.
- **Container Hardening**: Non-root runtime user (`appuser`) in Docker images and read-only (`:ro`) data mounts in `docker/docker-compose.yml`.
