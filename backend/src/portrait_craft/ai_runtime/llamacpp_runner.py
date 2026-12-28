"""Managed local `llama-server` (llama.cpp GGUF) loopback service for `vlm_agent` models.

Automatically discovers `llama-server` (`llama-server.exe` / `llama-server`) and any installed
`vlm_agent` GGUF weight (`Gemma 4`, `Qwen3-VL-8B` + optional `--mmproj` vision projector),
lazily spawns an ephemeral loopback `http://127.0.0.1:<port>/v1` OpenAI-compatible endpoint,
and terminates cleanly on unload or process exit.
"""

from __future__ import annotations

import atexit
import contextlib
import logging
import os
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import httpx

from portrait_craft.ai_runtime.apple_cli import APPLE_RUNTIME_DIRS, compatible_apple_cli
from portrait_craft.ai_runtime.coreml import is_apple_silicon

_LOG = logging.getLogger(__name__)

_LLAMA_SERVER_NAMES: tuple[str, ...] = ("llama-server.exe", "llama-server")
_RUNTIME_SUBDIRS: tuple[Path, ...] = (
    Path("."),
    Path("runtime/cuda"),
    Path("runtime/vulkan"),
    Path("runtime/metal"),
    Path("bin"),
)


def discover_llama_server_binary(models_root: Path | None = None) -> Path | None:
    """Locate `llama-server` binary from env override, models runtime dirs, or system PATH."""
    apple = is_apple_silicon()
    names = ("llama-server",) if apple else _LLAMA_SERVER_NAMES
    folders = APPLE_RUNTIME_DIRS if apple else _RUNTIME_SUBDIRS
    env_bin = os.environ.get("PORTRAIT_CRAFT_LLAMACPP_BIN", "").strip()
    if env_bin:
        cand = Path(env_bin)
        if cand.is_file() and (not apple or compatible_apple_cli(cand)):
            return cand

    if models_root is not None:
        for sub in folders:
            folder = models_root / sub
            for bname in names:
                cand = folder / bname
                if cand.is_file() and (not apple or compatible_apple_cli(cand)):
                    return cand

    for bname in names:
        found = shutil.which(bname)
        if found and (not apple or compatible_apple_cli(Path(found))):
            return Path(found)
    return None


def _find_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _discover_companion_mmproj(model_gguf: Path) -> Path | None:
    """Locate a companion multimodal vision projector (`*mmproj*.gguf`) in the same folder."""
    parent = model_gguf.parent
    if not parent.is_dir():
        return None
    stem_low = model_gguf.stem.lower()
    candidates = sorted(p for p in parent.glob("*.gguf") if "mmproj" in p.name.lower() and p != model_gguf)
    if not candidates:
        return None
    for cand in candidates:
        # Prefer matching family prefix (e.g. qwen3-vl / gemma-4)
        for prefix in ("qwen3-vl", "qwen2.5-vl", "gemma-4", "gemma-3"):
            if prefix in stem_low and prefix in cand.name.lower():
                return cand
    return candidates[0]


class LlamaCppServerManager:
    """Thread-safe lifecycle manager for an ephemeral loopback `llama-server` GGUF process."""

    def __init__(
        self,
        model_manager: Any = None,
        *,
        startup_timeout_s: float = 25.0,
        ctx_size: int = 4096,
        gpu_layers: int = 99,
    ) -> None:
        self._model_manager = model_manager
        self._startup_timeout_s = startup_timeout_s
        self._ctx_size = ctx_size
        self._gpu_layers = gpu_layers
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._port: int | None = None
        self._active_model_path: Path | None = None
        self._active_model_id: str | None = None
        atexit.register(self.stop)

    @property
    def base_url(self) -> str | None:
        if self._proc is not None and self._proc.poll() is None and self._port is not None:
            return f"http://127.0.0.1:{self._port}/v1"
        return None

    @property
    def active_model_id(self) -> str | None:
        return self._active_model_id if self.base_url is not None else None

    def resolve_local_vlm_candidate(self) -> tuple[str, Path, Path | None, Path] | None:
        """Return `(model_id, gguf_path, mmproj_path, binary_path)` when ready on disk."""
        if self._model_manager is None:
            return None
        models_root = getattr(self._model_manager, "models_dir", None)
        binary = discover_llama_server_binary(models_root if isinstance(models_root, Path) else None)
        if binary is None:
            return None
        try:
            cands = self._model_manager.resolve_slot_candidates("vlm_agent", runtime="gguf")
        except Exception:
            return None
        if not cands:
            return None
        spec, gguf_path = cands[0]
        gguf_p = Path(gguf_path)
        if not gguf_p.is_file():
            return None
        mmproj_p = _discover_companion_mmproj(gguf_p)
        return str(spec.id), gguf_p, mmproj_p, binary

    def ensure_started(self) -> tuple[str, str] | None:
        """Ensure loopback `llama-server` is running; return `(base_url_v1, model_id)` or `None`."""
        resolved = self.resolve_local_vlm_candidate()
        if resolved is None:
            return None
        model_id, gguf_path, mmproj_path, binary = resolved

        with self._lock:
            if (
                self._proc is not None
                and self._proc.poll() is None
                and self._port is not None
                and self._active_model_path == gguf_path
            ):
                return f"http://127.0.0.1:{self._port}/v1", model_id

            self._stop_unlocked()
            port = _find_free_loopback_port()
            cmd: list[str] = [
                str(binary),
                "-m",
                str(gguf_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "-c",
                str(self._ctx_size),
                "-ngl",
                str(self._gpu_layers),
            ]
            if mmproj_path is not None:
                cmd.extend(["--mmproj", str(mmproj_path)])

            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=creationflags,
                )
            except OSError as exc:
                _LOG.warning("Failed to launch llama-server (%s): %s", binary, exc)
                return None

            deadline = time.monotonic() + self._startup_timeout_s
            health_url = f"http://127.0.0.1:{port}/health"
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    break
                try:
                    resp = httpx.get(health_url, timeout=0.6)
                    if resp.status_code == 200:
                        ready = True
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.15)

            if not ready:
                with contextlib.suppress(Exception):
                    proc.terminate()
                    proc.wait(timeout=2.0)
                return None

            self._proc = proc
            self._port = port
            self._active_model_path = gguf_path
            self._active_model_id = model_id
            return f"http://127.0.0.1:{port}/v1", model_id

    def _stop_unlocked(self) -> None:
        proc = self._proc
        self._proc = None
        self._port = None
        self._active_model_path = None
        self._active_model_id = None
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.terminate()
                proc.wait(timeout=3.0)
            if proc.poll() is None:
                with contextlib.suppress(Exception):
                    proc.kill()

    def stop(self) -> None:
        with self._lock:
            self._stop_unlocked()
