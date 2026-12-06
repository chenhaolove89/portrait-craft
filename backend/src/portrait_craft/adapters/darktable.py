"""Adapter for darktable-cli non-destructive 16-bit TIFF RAW development."""

from __future__ import annotations

import asyncio
import os
import shutil
from pathlib import Path
from typing import Any

from portrait_craft.adapters.photocraft import AdapterExecutionError


class DarktableAdapter:
    """Discovers darktable-cli and converts camera RAW files into working 16-bit TIFFs."""

    def __init__(self, cli_path: str | Path | None = None) -> None:
        self._explicit_cli = Path(cli_path) if cli_path else None

    def discover_cli(self) -> Path | None:
        if self._explicit_cli is not None:
            return self._explicit_cli if self._explicit_cli.exists() else None

        env_path = os.environ.get("DARKTABLE_CLI")
        if env_path:
            candidate = Path(env_path).expanduser()
            if candidate.exists():
                return candidate

        which_hit = shutil.which("darktable-cli")
        if which_hit:
            return Path(which_hit)

        candidates: list[Path] = []
        local_appdata = os.environ.get("LOCALAPPDATA")
        if local_appdata:
            candidates.append(
                Path(local_appdata) / "Programs" / "darktable" / "bin" / "darktable-cli.exe"
            )
        candidates.append(Path(r"C:\Program Files\darktable\bin\darktable-cli.exe"))

        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    async def doctor(self) -> dict[str, Any]:
        cli = self.discover_cli()
        if cli is None:
            return {
                "tool": "darktable",
                "available": False,
                "cli_path": None,
                "version": None,
                "error": "darktable-cli not found (set DARKTABLE_CLI to override)",
            }

        try:
            proc = await asyncio.create_subprocess_exec(
                str(cli),
                "--version",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=10.0)
            output = stdout.decode("utf-8", errors="replace").strip()
            err_out = stderr.decode("utf-8", errors="replace").strip()
            if proc.returncode != 0:
                return {
                    "tool": "darktable",
                    "available": False,
                    "cli_path": str(cli),
                    "version": None,
                    "error": err_out or f"exit code {proc.returncode}",
                }
            return {
                "tool": "darktable",
                "available": True,
                "cli_path": str(cli),
                "version": output.splitlines()[0] if output else "unknown",
                "error": None,
            }
        except Exception as exc:  # pragma: no cover - defensive runtime check
            return {
                "tool": "darktable",
                "available": False,
                "cli_path": str(cli),
                "version": None,
                "error": str(exc),
            }

    def build_tiff_command(
        self,
        raw_path: Path,
        output_tiff_path: Path,
        *,
        xmp_path: Path | None = None,
        style: str | None = None,
    ) -> list[str]:
        """Build a `darktable-cli` command outputting 16-bit TIFF outside the RAW folder."""
        cli = self.discover_cli()
        if cli is None:
            raise AdapterExecutionError("darktable-cli executable was not found.")

        raw_resolved = raw_path.resolve(strict=False)
        out_resolved = output_tiff_path.resolve(strict=False)
        if out_resolved == raw_resolved or out_resolved.parent == raw_resolved.parent:
            raise ValueError(
                "Refusing to write darktable intermediate TIFF into the RAW source directory."
            )

        cmd: list[str] = [str(cli), str(raw_path)]
        if xmp_path is not None:
            cmd.append(str(xmp_path))
        cmd.extend(
            [
                str(output_tiff_path),
                "--out-ext",
                "tif",
                "--hq",
                "true",
            ]
        )
        if style:
            cmd.extend(["--style", style])
        return cmd

    async def develop_to_tiff(
        self,
        raw_path: Path,
        output_tiff_path: Path,
        *,
        xmp_path: Path | None = None,
        style: str | None = None,
        timeout: float = 120.0,
    ) -> Path:
        """Execute darktable-cli to convert a RAW image into a working TIFF."""
        output_tiff_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = self.build_tiff_command(
            raw_path,
            output_tiff_path,
            xmp_path=xmp_path,
            style=style,
        )
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        if proc.returncode != 0:
            out_text = stdout.decode("utf-8", errors="replace")
            err_text = stderr.decode("utf-8", errors="replace")
            raise AdapterExecutionError(
                f"darktable-cli failed (code {proc.returncode}): {err_text or out_text}"
            )
        if not output_tiff_path.exists():
            raise AdapterExecutionError(
                f"darktable-cli finished without creating expected TIFF: {output_tiff_path}"
            )
        return output_tiff_path
