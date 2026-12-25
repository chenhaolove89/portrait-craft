"""Edition policy for Portrait Craft (unified Personal Open-Source Edition).

This open-source repository ships a single unified personal edition with all local routes,
manifests, micro-models, and experimental generative workflows enabled by default.
Public symbol signatures (`Edition`, `ServerMode`, `EditionPolicy`, `resolve_server_mode`,
`resolve_edition`, `get_edition_policy`, `is_commercial_edition`) are preserved for API
and test compatibility.
"""

from __future__ import annotations

import os
from typing import Literal

from pydantic import BaseModel, ConfigDict

Edition = Literal["commercial", "personal"]
ServerMode = Literal["local", "all-in-one", "api", "worker"]

_VALID_SERVER_MODES: frozenset[str] = frozenset({"local", "all-in-one", "api", "worker"})


class EditionPolicy(BaseModel):
    """Immutable capability policy for Portrait Craft (unified personal open-source defaults)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    edition: Edition = "personal"
    locked_by_build: bool = False
    server_mode: ServerMode = "local"
    commercial_only_locked: bool = False
    allow_personal_routes: bool = True
    allow_personal_manifests: bool = True
    allow_fivek_micro_models: bool = True
    allow_experimental_generative: bool = True
    require_commercial_cloud_worker: bool = False
    data_provenance_strict: bool = False


def resolve_server_mode(explicit: ServerMode | None = None) -> ServerMode:
    """Resolve backend deployment role (`local`, `all-in-one`, `api`, or `worker`)."""
    raw = explicit if explicit is not None else os.getenv("PORTRAIT_CRAFT_SERVER_MODE", "local")
    cleaned = str(raw or "local").strip().lower()
    if cleaned not in _VALID_SERVER_MODES:
        return "local"
    return cleaned  # type: ignore[return-value]


def resolve_edition(explicit: Edition | None = None) -> tuple[Edition, bool]:
    """Always resolve to the unified open-source personal edition (`("personal", False)`)."""
    _ = explicit
    return "personal", False


def get_edition_policy(
    explicit: Edition | None = None,
    *,
    server_mode: ServerMode | None = None,
) -> EditionPolicy:
    """Return the active immutable EditionPolicy for the unified personal open-source edition."""
    _ = explicit
    mode = resolve_server_mode(server_mode)
    return EditionPolicy(
        edition="personal",
        locked_by_build=False,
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
    """Always False in the unified personal open-source edition."""
    _ = explicit
    return False
