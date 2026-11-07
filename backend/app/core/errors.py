"""Domain exceptions and their mapping to HTTP responses."""

from __future__ import annotations

import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.core.metrics import EXCEPTIONS

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """Base class: an error with an HTTP status and a user-friendly message."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str) -> None:
        """Store the message shown to API clients."""
        super().__init__(message)
        self.message = message


class NotFoundError(ApiError):
    """Requested player, role or model version does not exist."""

    status_code, code = 404, "not_found"


class BadRequestError(ApiError):
    """Request is syntactically valid but cannot be processed."""

    status_code, code = 400, "bad_request"


class ModelUnavailableError(ApiError):
    """Model server or serving bundle is not reachable / not loaded yet."""

    status_code, code = 503, "model_unavailable"


class ModelError(ApiError):
    """Model server answered with an error."""

    status_code, code = 502, "model_error"


class UpstreamError(ApiError):
    """A dependency (MLflow, pipeline runner) failed."""

    status_code, code = 502, "upstream_error"


class ServiceUnavailableError(ApiError):
    """A dependency is not configured or not reachable."""

    status_code, code = 503, "service_unavailable"


def _body(code: str, message: str, details: object = None) -> dict[str, object]:
    """Uniform error payload: ``{"error": {"code", "message", "details"}}``."""
    return {"error": {"code": code, "message": message, "details": details}}


def register_exception_handlers(app: FastAPI) -> None:
    """Attach handlers so every failure returns JSON with a meaningful status code."""

    @app.exception_handler(ApiError)
    async def _api_error(_: Request, exc: ApiError) -> JSONResponse:
        EXCEPTIONS.labels(type(exc).__name__).inc()
        logger.warning("%s: %s", type(exc).__name__, exc.message)
        return JSONResponse(status_code=exc.status_code, content=_body(exc.code, exc.message))

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        EXCEPTIONS.labels("RequestValidationError").inc()
        details = [{"field": ".".join(str(p) for p in err["loc"][1:]), "message": err["msg"]}
                   for err in exc.errors()]
        return JSONResponse(status_code=422, content=_body(
            "validation_error", "Some inputs are missing or out of range.", details))

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        EXCEPTIONS.labels(type(exc).__name__).inc()
        logger.exception("Unhandled error")
        return JSONResponse(status_code=500, content=_body(
            "internal_error", "Unexpected server error. The incident was logged."))
