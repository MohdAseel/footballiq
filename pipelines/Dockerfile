# footballiq-ml: one environment for the DVC pipeline, MLproject runs, CI tests and model serving.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    HOME=/tmp/home \
    RAY_USAGE_STATS_ENABLED=0 \
    MLFLOW_DISABLE_TELEMETRY=true \
    DO_NOT_TRACK=1

# git is required by DVC and by the commit-hash lookup; the repository is bind-mounted at /app,
# so every directory is marked safe for whichever UID runs the container.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*' \
    && mkdir -p /tmp/home && chmod 1777 /tmp/home

WORKDIR /app

COPY pipelines/requirements.txt pipelines/requirements-dev.txt /tmp/req/
# BuildKit cache mount: downloaded wheels survive a failed build, so retries on a flaky network
# only fetch what is still missing. The cache never ends up inside the image.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r /tmp/req/requirements.txt -r /tmp/req/requirements-dev.txt

# Non-root user matching the host user (FIQ_UID/FIQ_GID from .env) so files written into the
# bind-mounted repository keep the host owner on Linux. Tools such as DVC need a passwd entry.
# Placed after the dependency layer so changing the UID does not reinstall packages.
ARG FIQ_UID=1000
ARG FIQ_GID=1000
RUN groupadd --gid "${FIQ_GID}" fiq 2>/dev/null || true \
    && useradd --uid "${FIQ_UID}" --gid "${FIQ_GID}" --home-dir /tmp/home --no-create-home \
       --shell /bin/sh fiq

# Copy the package so the image also works without a bind mount (e.g. MLproject docker_env runs).
COPY pyproject.toml params.yaml /app/
COPY pipelines /app/pipelines

CMD ["python", "-m", "pipelines.run"]
