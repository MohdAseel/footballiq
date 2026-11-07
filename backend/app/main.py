"""FastAPI application factory and entry point (``uvicorn app.main:app``)."""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app import __version__
from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.metrics import metrics_middleware
from app.services.container import Services

logger = logging.getLogger(__name__)


async def _refresh_loop(services: Services, interval: float) -> None:
    """Periodically follow the champion alias (deployments and rollbacks)."""
    while True:
        await asyncio.sleep(interval)
        await asyncio.to_thread(services.refresh)


async def _drift_loop(services: Services, interval: float) -> None:
    """Periodically recompute drift so Prometheus alerting sees current PSI values."""
    while True:
        await asyncio.sleep(interval)
        try:
            await asyncio.to_thread(services.evaluate_drift)
        except Exception as exc:  # noqa: BLE001 - monitoring must not stop the loop
            logger.warning("Drift evaluation failed: %s", exc)


def create_app(settings: Settings | None = None, services: Services | None = None) -> FastAPI:
    """Build the application; ``services`` can be injected by tests."""
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container = services or Services(settings)
        app.state.services = container
        await asyncio.to_thread(container.refresh)
        tasks = [asyncio.create_task(_refresh_loop(container, settings.refresh_seconds)),
                 asyncio.create_task(_drift_loop(container, settings.drift_eval_seconds))]
        logger.info("Backend started (model version %s)",
                    container._bundle.version if container._bundle else None)
        try:
            yield
        finally:
            for task in tasks:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(
        title="FootballIQ API",
        version=__version__,
        description="Role classification of football players: predictions, explanations, "
                    "player profiles, similarity, model registry and pipeline status.",
        lifespan=lifespan,
    )
    app.add_middleware(CORSMiddleware,
                       allow_origins=[o.strip() for o in settings.cors_origins.split(",")
                                      if o.strip()],
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
    app.middleware("http")(metrics_middleware)
    register_exception_handlers(app)
    app.include_router(router)

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        """Prometheus scrape endpoint."""
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app


app = create_app()
