#!/bin/sh
# Start the MLflow tracking server with a sqlite backend and proxied artifact storage.
# All state lives under /mlflow so it can be shared between machines through a bind mount.
set -eu

mkdir -p /mlflow/artifacts

exec mlflow server \
    --host 0.0.0.0 \
    --port 5000 \
    --backend-store-uri "${MLFLOW_BACKEND_STORE_URI:-sqlite:////mlflow/mlflow.db}" \
    --artifacts-destination "${MLFLOW_ARTIFACTS_DESTINATION:-/mlflow/artifacts}" \
    --serve-artifacts \
    ${MLFLOW_EXTRA_ARGS:-}
