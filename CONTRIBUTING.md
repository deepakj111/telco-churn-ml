# Contributing to telco-churn-ml

Thank you for your interest in contributing. This guide covers local setup, coding standards, and running checks before opening a pull request.

## Local Setup

```bash
git clone https://github.com/deepakj111/telco-churn-ml.git
cd telco-churn-ml
poetry install --with dev,dashboard
cp .env.example .env
```

The raw dataset (`data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`) is included directly in the repository, so no external data pull is required.

## Branching & Commits

- Branches: `feature/<topic>`, `fix/<issue>`, `refactor/<component>`, `docs/<topic>`
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `refactor:`, `test:`, `docs:`, `chore:`).

## Code Standards & Checks

- Formatting and imports: `black` and `isort` (`make format`)
- Linting and static typing: `flake8` and `mypy` (`make lint`)
- Logging: use `src.utils.logging.get_logger(__name__)` rather than `print()` in library modules.

```bash
make format
make lint
make test
```
