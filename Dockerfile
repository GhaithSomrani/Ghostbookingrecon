# Multi-stage build: wheels are built in the first stage, the runtime stage only
# installs them, so compilers and build caches never reach the final image.

FROM python:3.12-slim AS builder
WORKDIR /build
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
# Poetry only lives in this stage: it turns the lock file into the slim serve set
# (main + serve groups, no training stack), with hashes, for pip to build wheels from.
RUN pip install poetry==2.5.4 poetry-plugin-export==1.10.2
COPY pyproject.toml poetry.lock ./
RUN poetry export --only main,serve --format requirements.txt --output serve.txt \
    && pip wheel --wheel-dir /wheels --require-hashes -r serve.txt
COPY README.md ./
COPY src ./src
RUN pip wheel --no-deps --wheel-dir /wheels .

FROM python:3.12-slim AS runtime
LABEL org.opencontainers.image.title="hotel-cancel-api" \
      org.opencontainers.image.description="Hotel booking cancellation inference API"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_SOURCE=local \
    MODEL_PATH=/app/models/model.joblib \
    DRIFT_LATEST_JSON=/app/reports/drift/latest.json \
    MLFLOW_DISABLE_TELEMETRY=true

# xgboost needs the OpenMP runtime
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

# /wheels holds the resolved serve requirements plus our package: install them
# offline and without re-resolving, so the training stack (full mlflow,
# matplotlib, prefect...) declared in pyproject.toml never enters the image.
COPY --from=builder /wheels /wheels
RUN pip install --no-index --no-deps /wheels/*.whl && rm -rf /wheels

WORKDIR /app
COPY --chown=app:app models/model.joblib models/model_meta.json ./models/
RUN mkdir -p /app/reports/drift && chown -R app:app /app/reports

USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
