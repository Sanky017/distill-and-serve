# syntax=docker/dockerfile:1
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DISTILL_SERVE_MODE=offline

WORKDIR /app

# Install system utilities for healthchecks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy package manifests first for layer caching
COPY pyproject.toml README.md ./
COPY src/ ./src/
COPY configs/ ./configs/
COPY data/ ./data/
COPY scripts/ ./scripts/

# Install core package and test tools
RUN pip install --upgrade pip setuptools wheel && \
    pip install -e ".[dev]"

# ----------------------------------------------------------------------------
# Stage: test (runs unit tests + offline eval harness + CI regression gate)
# ----------------------------------------------------------------------------
FROM base AS test
COPY tests/ ./tests/
RUN pytest -v && \
    python -m distill_serve.cli eval --profile student-lora-filtered-stub --check-gate

# ----------------------------------------------------------------------------
# Stage: gateway (web console + REST API + docs + metrics + feedback loop)
# ----------------------------------------------------------------------------
FROM base AS gateway

RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -fsS http://localhost:8080/readyz || exit 1

CMD ["python", "-m", "distill_serve.cli", "serve", "--host", "0.0.0.0", "--port", "8080"]
