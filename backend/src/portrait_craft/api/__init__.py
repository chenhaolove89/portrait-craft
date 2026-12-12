"""FastAPI REST & WebSocket server for Portrait Craft."""

from __future__ import annotations

from typing import Any

from portrait_craft.api.app import create_app

__all__ = ["app", "create_app"]


def __getattr__(name: str) -> Any:
    if name == "app":
        from portrait_craft.api import app as app_mod

        return app_mod.app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
