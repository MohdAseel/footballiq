# footballiq-mlflow: MLflow tracking server + model registry.
# Backend store (sqlite) and artifacts live under /mlflow, bind-mounted from the shared store.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MLFLOW_DISABLE_TELEMETRY=true \
    DO_NOT_TRACK=1

COPY infra/mlflow/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

COPY infra/mlflow/start.sh /usr/local/bin/start-mlflow
RUN chmod +x /usr/local/bin/start-mlflow

EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:5000/health', timeout=4)" || exit 1

CMD ["start-mlflow"]
