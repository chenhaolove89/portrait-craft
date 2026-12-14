"""Zero-config NVIDIA CUDA 12 / cuDNN 9 runtime DLL preloader for Windows & Linux.

Enables `onnxruntime-gpu` (`CUDAExecutionProvider` / `TensorrtExecutionProvider`) to run
out-of-the-box on end-user machines that only have an NVIDIA display driver (`nvcuda.dll`)
installed without a system-wide CUDA Toolkit (`CUDA_PATH`), by discovering bundled
`nvidia-*-cu12` wheel directories in `site-packages` or PyInstaller `sys._MEIPASS`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import hashlib
import importlib.util
import lzma
import os
import shutil
import sys
import threading
import zipfile
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_PRELOADED = False
_DLL_DIR_HANDLES: list[Any] = []
_DISCOVERED_DIRS: list[str] = []


def _cuda_cache_base_dir() -> Path:
    explicit = os.environ.get("PORTRAIT_CRAFT_DATA_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve(strict=False) / "cuda-runtime"
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            return (Path(local_app_data) / "PortraitCraft" / "cuda-runtime").resolve(strict=False)
    return (Path.home() / ".portrait-craft" / "cuda-runtime").resolve(strict=False)


def _archive_fingerprint(archive: Path) -> str:
    hasher = hashlib.sha256()
    st = archive.stat()
    hasher.update(str(st.st_size).encode("ascii"))
    with zipfile.ZipFile(archive, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda item: item.filename):
            hasher.update(f"{info.filename}:{info.file_size}:{info.CRC:08x}\n".encode())
    return hasher.hexdigest()[:16]


def _candidate_cuda_archives() -> list[Path]:
    archives: list[Path] = []
    explicit = os.environ.get("PORTRAIT_CRAFT_CUDA_ARCHIVE", "").strip()
    if explicit:
        p = Path(explicit)
        if p.is_file():
            archives.append(p)
    if getattr(sys, "frozen", False) and sys.executable:
        with contextlib.suppress(OSError):
            exe_dir = Path(sys.executable).resolve().parent
            for rel in ("cuda-runtime.zip", "resources/cuda-runtime.zip"):
                cand = exe_dir / rel
                if cand.is_file():
                    archives.append(cand)
    return archives


def _ensure_cuda_archive_extracted(archive: Path) -> Path | None:
    """Stream-extract a bundled cuda-runtime.zip once into a writable per-user cache dir."""
    try:
        fingerprint = _archive_fingerprint(archive)
        cache_base = _cuda_cache_base_dir()
        target_dir = cache_base / fingerprint
        ready_marker = target_dir / ".ready"
        if ready_marker.is_file():
            return target_dir

        cache_base.mkdir(parents=True, exist_ok=True)
        staging_dir = cache_base / f".extracting-{fingerprint}-{os.getpid()}"
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)
        staging_dir.mkdir(parents=True, exist_ok=True)

        with zipfile.ZipFile(archive, "r") as zf:
            members = [
                info.filename
                for info in zf.infolist()
                if not info.is_dir()
                and not Path(info.filename).is_absolute()
                and ".." not in Path(info.filename).parts
            ]

        if not members:
            shutil.rmtree(staging_dir, ignore_errors=True)
            return None

        def _extract_member(member_name: str) -> None:
            is_xz = member_name.lower().endswith(".xz")
            rel_out = member_name[:-3] if is_xz else member_name
            out_path = staging_dir / Path(rel_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive, "r") as zf, zf.open(member_name, "r") as src:
                if is_xz:
                    with lzma.LZMAFile(src, mode="rb") as xz_in, out_path.open("wb") as dst:
                        shutil.copyfileobj(xz_in, dst, length=1024 * 1024)
                else:
                    with out_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=1024 * 1024)

        workers = min(max(os.cpu_count() or 4, 2), 8, len(members))
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_extract_member, m) for m in members]
            for fut in futures:
                fut.result()

        (staging_dir / ".ready").write_text(fingerprint, encoding="utf-8")
        try:
            os.replace(staging_dir, target_dir)
        except OSError:
            if ready_marker.is_file():
                shutil.rmtree(staging_dir, ignore_errors=True)
            else:
                shutil.rmtree(target_dir, ignore_errors=True)
                os.replace(staging_dir, target_dir)

        # Prune stale CUDA cache versions so upgrades do not leave orphaned gigabytes behind.
        with contextlib.suppress(OSError):
            for entry in cache_base.iterdir():
                if entry.is_dir() and entry.name != fingerprint and not entry.name.startswith(".extracting-"):
                    shutil.rmtree(entry, ignore_errors=True)

        return target_dir
    except Exception:
        return None


def _candidate_nvidia_roots() -> list[Path]:
    roots: list[Path] = []
    explicit_cuda_dir = os.environ.get("PORTRAIT_CRAFT_CUDA_DIR", "").strip()
    if explicit_cuda_dir:
        explicit_path = Path(explicit_cuda_dir)
        if explicit_path.is_dir():
            roots.append(explicit_path)

    if getattr(sys, "frozen", False) and sys.executable:
        with contextlib.suppress(OSError):
            exe_dir = Path(sys.executable).resolve().parent
            for rel in ("nvidia", "resources/nvidia"):
                cand = exe_dir / rel
                if cand.is_dir():
                    roots.append(cand)

    for archive in _candidate_cuda_archives():
        extracted = _ensure_cuda_archive_extracted(archive)
        if extracted is not None and extracted.is_dir():
            roots.append(extracted)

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
                has_direct_libs = any(
                    item.is_file()
                    and (item.suffix.lower() == ".dll" or ".so" in item.name.lower())
                    for item in nv_root.iterdir()
                )
                if has_direct_libs:
                    dll_dirs.append(nv_root)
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
