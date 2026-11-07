"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from app.services.container import Services


def get_services(request: Request) -> Services:
    """Return the service container stored on the application."""
    return request.app.state.services
