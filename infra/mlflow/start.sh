#!/bin/sh
# Start the MLflow tracking server with a sqlite backend and proxied artifact storage.
# All state lives under /mlflow so it can be shared between machines through a bind mount.
# Prometheus metrics (request count and latency per endpoint) are served on /metrics; the
# exporter's multiprocess files stay inside the container, not on the shared store.
set -eu

mkdir -p /mlflow/artifacts "${MLFLOW_PROMETHEUS_DIR:=/tmp/mlflow-prometheus}"

exec mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri "${MLFLOW_BACKEND_STORE_URI:-sqlite:////mlflow/mlflow.db}" \
    --artifacts-destination "${MLFLOW_ARTIFACTS_DESTINATION:-/mlflow/artifacts}" \
    --serve-artifacts \
    --expose-prometheus "${MLFLOW_PROMETHEUS_DIR}" \
    ${MLFLOW_EXTRA_ARGS:-}
