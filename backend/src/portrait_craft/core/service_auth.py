"""Shared token policy for the independently deployed worker and telemetry services."""

from __future__ import annotations

import hmac
import re
from typing import Any


def strong_token(value: str) -> bool:
    """Reject missing, malformed and obvious placeholder values. Generate with token_urlsafe(32)."""
    return (
        re.fullmatch(r"[a-zA-Z0-9_-]{32,128}", value) is not None
        and len(set(value)) >= 12
        and not re.search(r"change[-_]?me|replace[-_]?(?:me|with)|password|your[-_]?token|placeholder", value, re.I)
        and not re.fullmatch(r"(.{1,16})\1+", value)
    )


def matches_bearer(headers: list[str], token: str) -> bool:
    if len(headers) != 1 or not headers[0].isascii() or not strong_token(token):
        return False
    return hmac.compare_digest(headers[0], f"Bearer {token}")


def protect_worker(app: Any, token: str) -> None:
    """Authenticate before parsing any request body, including invalid or large image payloads."""
    from starlette.responses import JSONResponse

    @app.middleware("http")
    async def authenticate(request, call_next):
        if not strong_token(token):
            return JSONResponse({"detail": "Worker authentication is not configured."}, 503)
        if not matches_bearer(request.headers.getlist("authorization"), token):
            return JSONResponse({"detail": "Invalid or missing Bearer token."}, 401)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response
