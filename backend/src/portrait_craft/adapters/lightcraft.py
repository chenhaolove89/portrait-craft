"""Stub adapter for future storytold/lightcraft RAW backend integration."""

from __future__ import annotations

from pathlib import Path
from typing import Any


class LightCraftAdapter:
    """Placeholder interface for future native LightCraft RAW development integration."""

    def __init__(self, cli_path: str | Path | None = None) -> None:
        self.cli_path = Path(cli_path) if cli_path else None

    async def doctor(self) -> dict[str, Any]:
        return {
            "tool": "lightcraft",
            "available": False,
            "status": "planned",
            "cli_path": str(self.cli_path) if self.cli_path else None,
            "version": None,
            "error": "LightCraft adapter is a stub reserved for future RAW pipeline support.",
        }

    async def develop_to_tiff(self, raw_path: Path, output_tiff_path: Path) -> Path:
        raise NotImplementedError(
            "LightCraft RAW development is not yet implemented; use DarktableAdapter."
        )
