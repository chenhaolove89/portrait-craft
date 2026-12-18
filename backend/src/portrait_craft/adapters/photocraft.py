"""Adapter for headless PhotoCraft CLI and desktop editor launching."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from portrait_craft.core.models import LayerPlan


def _default_windows_install_dir() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "Programs" / "PhotoCraft"
    return Path.home() / "AppData" / "Local" / "Programs" / "PhotoCraft"


def _windows_no_window_kwargs() -> dict[str, int]:
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


DEFAULT_WINDOWS_CLI = _default_windows_install_dir() / "photocraft-cli.exe"
DEFAULT_WINDOWS_GUI = _default_windows_install_dir() / "photocraft.exe"

_PHOTOCRAFT_BLEND_MODES: dict[str, str] = {
    "normal": "Normal",
    "soft light": "SoftLight",
    "soft light (luma)": "SoftLight",
    "softlight": "SoftLight",
    "multiply": "Multiply",
    "screen": "Screen",
    "overlay": "Overlay",
    "linear light": "LinearLight",
    "linearlight": "LinearLight",
    "luminosity": "Luminosity",
    "color": "Color",
}


@dataclass(frozen=True, slots=True)
class PsdLayerArtifact:
    """One rendered intermediate raster placed as an independent PSD layer."""

    path: Path
    name: str
    blend_mode: str = "Normal"
    opacity: float = 1.0
    visible: bool = True


class AdapterExecutionError(RuntimeError):
    """Raised when an external imaging CLI command fails."""


class PhotoCraftAdapter:
    """Discovers and drives photocraft-cli (run/convert/serve JSON-RPC) and photocraft GUI."""

    def __init__(
        self,
        cli_path: str | Path | None = None,
        gui_path: str | Path | None = None,
        *,
        launcher: Callable[[list[str]], Any] | None = None,
    ) -> None:
        self._explicit_cli = Path(cli_path) if cli_path else None
        self._explicit_gui = Path(gui_path) if gui_path else None
        self._launcher = launcher

    def discover_cli(self) -> Path | None:
        if self._explicit_cli is not None:
            return self._explicit_cli if self._explicit_cli.exists() else None

        env_path = os.environ.get("PHOTOCRAFT_CLI")
        if env_path:
            candidate = Path(env_path).expanduser()
            if candidate.exists():
                return candidate

        which_hit = shutil.which("photocraft-cli")
        if which_hit:
            return Path(which_hit)

        local_appdata = os.environ.get("LOCALAPPDATA")
        candidates = [DEFAULT_WINDOWS_CLI]
        if local_appdata:
            candidates.append(Path(local_appdata) / "Programs" / "PhotoCraft" / "photocraft-cli.exe")

        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def discover_gui(self) -> Path | None:
        if self._explicit_gui is not None:
            return self._explicit_gui if self._explicit_gui.exists() else None

        env_path = os.environ.get("PHOTOCRAFT_GUI")
        if env_path:
            candidate = Path(env_path).expanduser()
            if candidate.exists():
                return candidate

        which_hit = shutil.which("photocraft")
        if which_hit:
            return Path(which_hit)

        cli = self.discover_cli()
        if cli is not None:
            for name in ("photocraft.exe", "PhotoCraft.exe", "photocraft"):
                sibling = cli.parent / name
                if sibling.exists():
                    return sibling

        if DEFAULT_WINDOWS_GUI.exists():
            return DEFAULT_WINDOWS_GUI
        return None

    async def doctor(self) -> dict[str, Any]:
        cli = self.discover_cli()
        gui = self.discover_gui()
        if cli is None:
            return {
                "tool": "photocraft",
                "available": False,
                "cli_path": None,
                "gui_path": str(gui) if gui else None,
                "version": None,
                "error": "photocraft-cli not found (set PHOTOCRAFT_CLI to override)",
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
                    "tool": "photocraft",
                    "available": False,
                    "cli_path": str(cli),
                    "gui_path": str(gui) if gui else None,
                    "version": None,
                    "error": err_out or f"exit code {proc.returncode}",
                }
            return {
                "tool": "photocraft",
                "available": True,
                "cli_path": str(cli),
                "gui_path": str(gui) if gui else None,
                "version": output.splitlines()[0] if output else "unknown",
                "error": None,
            }
        except Exception as exc:  # pragma: no cover - defensive runtime check
            return {
                "tool": "photocraft",
                "available": False,
                "cli_path": str(cli),
                "gui_path": str(gui) if gui else None,
                "version": None,
                "error": str(exc),
            }

    def build_run_command(
        self,
        input_path: Path,
        output_path: Path,
        *,
        commands: Sequence[tuple[str, dict[str, Any]]] | None = None,
        format_ext: str | None = None,
        quality: int | None = None,
    ) -> list[str]:
        """Build a non-destructive `photocraft-cli run` command (never uses --in-place)."""
        cli = self.discover_cli()
        if cli is None:
            raise AdapterExecutionError("photocraft-cli executable was not found.")
        if input_path.resolve(strict=False) == output_path.resolve(strict=False):
            raise ValueError("Refusing in-place PhotoCraft run command on original input.")

        cmd: list[str] = [str(cli), "run", str(input_path)]
        for command_id, params in commands or []:
            cmd.extend(["--cmd", command_id, "--params", json.dumps(params)])
        if format_ext:
            cmd.extend(["--format", format_ext])
        if quality is not None:
            cmd.extend(["--quality", str(quality)])
        cmd.extend(["--out", str(output_path)])
        return cmd

    def build_serve_command(
        self,
        *,
        read_roots: Sequence[Path] | None = None,
        write_root: Path | None = None,
        port: int | None = None,
    ) -> list[str]:
        """Build a `photocraft-cli serve` command with automation root guardrails."""
        cli = self.discover_cli()
        if cli is None:
            raise AdapterExecutionError("photocraft-cli executable was not found.")

        cmd: list[str] = [str(cli), "serve"]
        if port is not None:
            cmd.extend(["--port", str(port)])
        for root in read_roots or []:
            cmd.extend(["--automation-read-root", str(root)])
        if write_root is not None:
            cmd.extend(["--automation-write-root", str(write_root)])
        return cmd

    async def run_command(self, args: Sequence[str], *, timeout: float = 120.0) -> str:
        """Execute a one-shot photocraft-cli subprocess asynchronously."""
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **_windows_no_window_kwargs(),
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        out_text = stdout.decode("utf-8", errors="replace")
        err_text = stderr.decode("utf-8", errors="replace")
        if proc.returncode != 0:
            raise AdapterExecutionError(
                f"PhotoCraft CLI failed (code {proc.returncode}): {err_text or out_text}"
            )
        return out_text

    async def serve_rpc(
        self,
        requests: Sequence[dict[str, Any]],
        *,
        read_roots: Sequence[Path] | None = None,
        write_root: Path | None = None,
        timeout: float = 120.0,
    ) -> list[dict[str, Any]]:
        """Execute a sequence of JSON-line RPC requests against `photocraft-cli serve`."""
        cmd = self.build_serve_command(read_roots=read_roots, write_root=write_root)
        payload = "\n".join(json.dumps(req) for req in requests) + "\n"

        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **_windows_no_window_kwargs(),
        )
        stdout, stderr = await asyncio.wait_for(
            proc.communicate(input=payload.encode("utf-8")),
            timeout=timeout,
        )
        if proc.returncode != 0:
            err_text = stderr.decode("utf-8", errors="replace")
            raise AdapterExecutionError(
                f"PhotoCraft serve exited with code {proc.returncode}: {err_text}"
            )

        responses: list[dict[str, Any]] = []
        for raw_line in stdout.decode("utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parsed = json.loads(line)
            if not parsed.get("ok", False):
                raise AdapterExecutionError(
                    f"PhotoCraft RPC method failed for id={parsed.get('id')}: {parsed}"
                )
            responses.append(parsed)

        if len(responses) != len(requests):
            raise AdapterExecutionError(
                f"Expected {len(requests)} PhotoCraft RPC responses, received {len(responses)}"
            )
        return responses

    async def assemble_layered_psd(
        self,
        *,
        base_image_path: Path,
        retouched_image_path: Path,
        output_psd_path: Path,
        layer_plans: Sequence[LayerPlan],
        render_export_path: Path | None = None,
        extra_layers: Sequence[PsdLayerArtifact] | None = None,
    ) -> dict[str, Any]:
        """Assemble a non-destructive layered PSD from base + stage rasters via serve RPC."""
        output_psd_path.parent.mkdir(parents=True, exist_ok=True)
        read_roots = {base_image_path.parent, retouched_image_path.parent}
        for artifact in extra_layers or ():
            read_roots.add(artifact.path.parent)

        requests: list[dict[str, Any]] = [
            {
                "id": "open_base",
                "method": "doc.open",
                "params": {"path": str(base_image_path)},
            },
        ]
        if extra_layers:
            for idx, artifact in enumerate(extra_layers):
                requests.append(
                    {
                        "id": f"place_layer_{idx}",
                        "method": "doc.place",
                        "params": {
                            "path": str(artifact.path),
                            "name": artifact.name,
                        },
                    }
                )
                blend = _PHOTOCRAFT_BLEND_MODES.get(artifact.blend_mode.casefold(), "Normal")
                props: dict[str, Any] = {}
                if blend != "Normal":
                    props["blend"] = blend
                if artifact.opacity < 0.999:
                    props["opacity"] = round(max(0.0, min(1.0, artifact.opacity)), 3)
                if not artifact.visible:
                    props["visible"] = False
                if props:
                    requests.append(
                        {
                            "id": f"props_layer_{idx}",
                            "method": "engine.execute",
                            "params": {"command": "layer.setProps", "params": props},
                        }
                    )
        else:
            layer_notes = ", ".join(plan.name for plan in layer_plans) or "Retouch Pass"
            requests.append(
                {
                    "id": "place_retouch",
                    "method": "doc.place",
                    "params": {
                        "path": str(retouched_image_path),
                        "name": f"Portrait Craft Retouch ({layer_notes})",
                    },
                }
            )
        requests.append(
            {
                "id": "save_psd",
                "method": "doc.save",
                "params": {"path": str(output_psd_path)},
            }
        )
        if render_export_path is not None:
            render_export_path.parent.mkdir(parents=True, exist_ok=True)
            requests.append(
                {
                    "id": "render_export",
                    "method": "doc.render",
                    "params": {"path": str(render_export_path)},
                }
            )
        requests.append({"id": "close_doc", "method": "doc.close", "params": {}})

        responses = await self.serve_rpc(
            requests,
            read_roots=list(read_roots),
            write_root=output_psd_path.parent,
        )
        return {
            "psd_path": str(output_psd_path),
            "rpc_steps": len(responses),
            "placed_layers": len(extra_layers) if extra_layers else 1,
        }

    def open_in_photocraft(self, psd_path: Path) -> dict[str, Any]:
        """Open a PSD or image file in the local PhotoCraft desktop editor."""
        if not psd_path.exists():
            raise FileNotFoundError(f"Target file does not exist: {psd_path}")

        gui = self.discover_gui()
        if gui is None:
            return {
                "launched": False,
                "gui_path": None,
                "target_path": str(psd_path),
                "message": "PhotoCraft GUI executable not found; open the PSD path manually.",
            }

        cmd = [str(gui), str(psd_path)]
        if self._launcher is not None:
            proc = self._launcher(cmd)
        else:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )

        return {
            "launched": True,
            "gui_path": str(gui),
            "target_path": str(psd_path),
            "pid": getattr(proc, "pid", None),
            "message": f"Opened {psd_path.name} in PhotoCraft.",
        }
