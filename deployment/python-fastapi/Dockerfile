# External Python FastAPI Deployment Dockerfile
# Target repository: https://github.com/abolfazlkianejad/credit_risk_scoring
# Canonical commit:  b9ca8c7a51de598d4a969f740acd30008c13ee1f
#
# Build from the root of a cloned `credit_risk_scoring` repository:
#   docker build -f Dockerfile -t credit-risk-fastapi:0.1.0 .
#
# Ensure `models/credit_risk_model_bundle.joblib` is either generated before build
# or mounted at runtime to `/app/models/credit_risk_model_bundle.joblib`.

FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    LOG_LEVEL=INFO

WORKDIR /app

# OpenMP runtime required by LightGBM wheel on Debian slim
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install pinned/ranged dependencies from canonical repository
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install -r requirements.txt

# Copy canonical Python source, config, and reports (never copy .env or secrets)
COPY pyproject.toml config/ ./config/
COPY src/ ./src/
COPY reports/ ./reports/
COPY models/ ./models/

# Run as unprivileged user
RUN useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request, sys; port = os.environ.get('PORT', '8000'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4).status == 200 else 1)"

CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers ${WORKERS:-1}"]
