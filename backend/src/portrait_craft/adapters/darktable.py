"""Adapter for darktable-cli non-destructive 16-bit TIFF RAW development."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import tifffile

from portrait_craft.adapters.photocraft import AdapterExecutionError


def _windows_no_window_kwargs() -> dict[str, int]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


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
                **_windows_no_window_kwargs(),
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

        # darktable-cli treats backslashes in output paths as escape characters
        # on Windows. Use resolved POSIX-style paths for RAW, XMP, and output.
        cmd: list[str] = [str(cli), raw_resolved.as_posix()]
        if xmp_path is not None:
            cmd.append(xmp_path.resolve(strict=False).as_posix())
        cmd.extend(
            [
                out_resolved.as_posix(),
                "--out-ext",
                "tif",
                "--hq",
                "true",
                "--icc-type",
                "SRGB",
                "--core",
                "--conf",
                "plugins/imageio/storage/overwrite=1",
                "--conf",
                "plugins/imageio/format/tiff/bpp=16",
                "--conf",
                "plugins/imageio/format/tiff/compress=1",
                "--conf",
                "plugins/imageio/format/tiff/compresslevel=6",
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
        raw_resolved = raw_path.resolve(strict=False)
        output_resolved = output_tiff_path.resolve(strict=False)
        if output_resolved == raw_resolved or output_resolved.parent == raw_resolved.parent:
            raise ValueError(
                "Refusing to write darktable intermediate TIFF into the RAW source directory."
            )
        output_tiff_path.parent.mkdir(parents=True, exist_ok=True)
        # darktable-cli can rename an existing target to *_01 even when its
        # overwrite preference is set. Decode into an empty directory, validate
        # the actual bytes, then atomically replace only the requested target.
        with TemporaryDirectory(
            prefix=".raw-decode-",
            dir=output_tiff_path.parent,
        ) as directory:
            staged_tiff = Path(directory) / output_tiff_path.name
            cmd = self.build_tiff_command(
                raw_path,
                staged_tiff,
                xmp_path=xmp_path,
                style=style,
            )
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                **_windows_no_window_kwargs(),
            )
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except TimeoutError as exc:
                proc.kill()
                await proc.communicate()
                raise AdapterExecutionError(
                    f"darktable-cli timed out after {timeout:g} seconds: {raw_path}"
                ) from exc
            out_text = stdout.decode("utf-8", errors="replace")
            err_text = stderr.decode("utf-8", errors="replace")
            if proc.returncode != 0:
                raise AdapterExecutionError(
                    f"darktable-cli failed (code {proc.returncode}): {err_text or out_text}"
                )
            if not staged_tiff.exists():
                raise AdapterExecutionError(
                    f"darktable-cli finished without creating expected TIFF: {staged_tiff}. "
                    f"Decoder output: {err_text or out_text}"
                )
            try:
                with tifffile.TiffFile(staged_tiff) as tiff:
                    page = tiff.pages[0]
                    if page.dtype != np.dtype(np.uint16) or page.samplesperpixel < 3:
                        raise AdapterExecutionError(
                            "darktable-cli did not produce a 16-bit RGB TIFF; "
                            "refusing to silently downgrade the RAW working image."
                        )
            except AdapterExecutionError:
                raise
            except (tifffile.TiffFileError, IndexError, OSError) as exc:
                raise AdapterExecutionError(
                    f"darktable-cli produced an unreadable TIFF: {staged_tiff}: {exc}"
                ) from exc
            staged_tiff.replace(output_tiff_path)
        return output_tiff_path
