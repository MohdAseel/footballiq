# footballiq-frontend: Streamlit UI. It only knows the backend URL (API_BASE_URL).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    PYTHONPATH=/app \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app
COPY frontend/requirements.txt /tmp/requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip pip install -r /tmp/requirements.txt

RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin ui
COPY frontend/.streamlit /app/.streamlit
COPY frontend/ui /app/ui
USER ui

EXPOSE 8501 9101
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=5 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4)" || exit 1

# The launcher opens the metrics port (9101) before Streamlit serves the UI on 8501.
CMD ["python", "-m", "ui.launch"]
