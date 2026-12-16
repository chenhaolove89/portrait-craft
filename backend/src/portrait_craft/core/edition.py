"""Build-time and runtime Edition policy (Commercial vs Personal) for Portrait Craft.

Commercial builds can freeze the active edition via an optional generated module
`portrait_craft._build_edition` so environment variables cannot downgrade a commercial
binary or container back into personal mode.
"""

from __future__ import annotations

import importlib
import os
from typing import Literal

from pydantic import BaseModel, ConfigDict

Edition = Literal["commercial", "personal"]
ServerMode = Literal["local", "all-in-one", "api", "worker"]

_VALID_EDITIONS: frozenset[str] = frozenset({"commercial", "personal"})
_VALID_SERVER_MODES: frozenset[str] = frozenset({"local", "all-in-one", "api", "worker"})


class EditionPolicy(BaseModel):
    """Immutable capability and compliance policy derived from the active Edition."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    edition: Edition
    locked_by_build: bool = False
    server_mode: ServerMode = "local"
    commercial_only_locked: bool = False
    allow_personal_routes: bool = True
    allow_personal_manifests: bool = True
    allow_fivek_micro_models: bool = True
    allow_experimental_generative: bool = True
    require_commercial_cloud_worker: bool = False
    data_provenance_strict: bool = False


def _load_build_locked_edition() -> Edition | None:
    """Read optional build-time frozen edition from `portrait_craft._build_edition`."""
    try:
        mod = importlib.import_module("portrait_craft._build_edition")
    except ModuleNotFoundError:
        return None
    raw = str(getattr(mod, "LOCKED_EDITION", "") or "").strip().lower()
    if raw == "commercial":
        return "commercial"
    if raw == "personal":
        return "personal"
    return None


def _normalize_edition(raw: str | None) -> Edition | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if not cleaned:
        return None
    if cleaned not in _VALID_EDITIONS:
        raise ValueError(f"Unsupported Portrait Craft edition: {raw!r} (expected 'commercial' or 'personal').")
    return cleaned  # type: ignore[return-value]


def resolve_server_mode(explicit: ServerMode | None = None) -> ServerMode:
    """Resolve backend deployment role (`local`, `all-in-one`, `api`, or `worker`)."""
    raw = explicit if explicit is not None else os.getenv("PORTRAIT_CRAFT_SERVER_MODE", "local")
    cleaned = str(raw or "local").strip().lower()
    if cleaned not in _VALID_SERVER_MODES:
        return "local"
    return cleaned  # type: ignore[return-value]


def resolve_edition(explicit: Edition | None = None) -> tuple[Edition, bool]:
    """Resolve `(edition, locked_by_build)` with build-time lock taking precedence over env vars."""
    build_locked = _load_build_locked_edition()
    if build_locked is not None:
        if explicit is not None and _normalize_edition(explicit) != build_locked:
            raise ValueError(
                f"This build is locked to edition={build_locked!r}; cannot switch to {explicit!r}."
            )
        return build_locked, True

    normalized_explicit = _normalize_edition(explicit)
    if normalized_explicit is not None:
        return normalized_explicit, False

    env_val = _normalize_edition(os.getenv("PORTRAIT_CRAFT_EDITION"))
    if env_val is not None:
        return env_val, False

    return "personal", False


def get_edition_policy(
    explicit: Edition | None = None,
    *,
    server_mode: ServerMode | None = None,
) -> EditionPolicy:
    """Return the active immutable EditionPolicy."""
    edition, locked = resolve_edition(explicit)
    mode = resolve_server_mode(server_mode)
    if edition == "commercial":
        return EditionPolicy(
            edition="commercial",
            locked_by_build=locked,
            server_mode=mode,
            commercial_only_locked=True,
            allow_personal_routes=False,
            allow_personal_manifests=False,
            allow_fivek_micro_models=False,
            allow_experimental_generative=False,
            require_commercial_cloud_worker=True,
            data_provenance_strict=True,
        )
    return EditionPolicy(
        edition="personal",
        locked_by_build=locked,
        server_mode=mode,
        commercial_only_locked=False,
        allow_personal_routes=True,
        allow_personal_manifests=True,
        allow_fivek_micro_models=True,
        allow_experimental_generative=True,
        require_commercial_cloud_worker=False,
        data_provenance_strict=False,
    )


def is_commercial_edition(explicit: Edition | None = None) -> bool:
    """Return True when the active edition is strictly `commercial`."""
    edition, _ = resolve_edition(explicit)
    return edition == "commercial"
