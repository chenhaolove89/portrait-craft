"""Zero-config NVIDIA CUDA 12 / cuDNN 9 runtime DLL preloader for Windows & Linux.

Enables `onnxruntime-gpu` (`CUDAExecutionProvider` / `TensorrtExecutionProvider`) to run
out-of-the-box on end-user machines that only have an NVIDIA display driver (`nvcuda.dll`)
installed without a system-wide CUDA Toolkit (`CUDA_PATH`), by discovering bundled
`nvidia-*-cu12` wheel directories in `site-packages` or PyInstaller `sys._MEIPASS`.
"""

from __future__ import annotations

import contextlib
import importlib.util
import os
import sys
import threading
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_PRELOADED = False
_DLL_DIR_HANDLES: list[Any] = []
_DISCOVERED_DIRS: list[str] = []


def _candidate_nvidia_roots() -> list[Path]:
    roots: list[Path] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        mp_nv = Path(meipass) / "nvidia"
        if mp_nv.is_dir():
            roots.append(mp_nv)

    with contextlib.suppress(Exception):
        spec = importlib.util.find_spec("nvidia")
        if spec is not None and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                p = Path(loc)
                if p.is_dir():
                    roots.append(p)

    for entry in list(sys.path):
        if not entry:
            continue
        with contextlib.suppress(OSError):
            cand = Path(entry) / "nvidia"
            if cand.is_dir():
                roots.append(cand)

    unique: list[Path] = []
    seen: set[Path] = set()
    for r in roots:
        resolved = r.resolve(strict=False)
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def preload_nvidia_cuda_runtime() -> list[str]:
    """Discover and register bundled NVIDIA CUDA/cuDNN wheel DLL directories once per process."""
    global _PRELOADED
    if _PRELOADED:
        return list(_DISCOVERED_DIRS)

    with _LOCK:
        if _PRELOADED:
            return list(_DISCOVERED_DIRS)

        dll_dirs: list[Path] = []
        for nv_root in _candidate_nvidia_roots():
            with contextlib.suppress(OSError):
                for child in sorted(nv_root.iterdir()):
                    if not child.is_dir():
                        continue
                    for sub_name in ("bin", "lib"):
                        sub = child / sub_name
                        if sub.is_dir():
                            dll_dirs.append(sub)

        # Also honor system CUDA_PATH if installed
        cuda_path = os.environ.get("CUDA_PATH", "").strip()
        if cuda_path:
            sys_bin = Path(cuda_path) / ("bin" if os.name == "nt" else "lib64")
            if sys_bin.is_dir():
                dll_dirs.append(sys_bin)

        if dll_dirs:
            path_var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
            current_entries = [p for p in os.environ.get(path_var, "").split(os.pathsep) if p]
            current_norm = {os.path.normcase(os.path.normpath(p)) for p in current_entries}
            prepend: list[str] = []

            add_dll_dir = getattr(os, "add_dll_directory", None)
            for d in dll_dirs:
                d_str = str(d)
                _DISCOVERED_DIRS.append(d_str)
                norm = os.path.normcase(os.path.normpath(d_str))
                if norm not in current_norm:
                    prepend.append(d_str)
                    current_norm.add(norm)
                if os.name == "nt" and callable(add_dll_dir):
                    with contextlib.suppress(OSError):
                        _DLL_DIR_HANDLES.append(add_dll_dir(d_str))

            if prepend:
                os.environ[path_var] = os.pathsep.join([*prepend, *current_entries])

        with contextlib.suppress(Exception):
            import onnxruntime as ort  # type: ignore[import-not-found]

            preload_fn = getattr(ort, "preload_dlls", None)
            if callable(preload_fn):
                try:
                    preload_fn(directory="")
                except TypeError:
                    preload_fn()

        _PRELOADED = True
        return list(_DISCOVERED_DIRS)
