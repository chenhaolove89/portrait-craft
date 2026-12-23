"""Zero-config NVIDIA CUDA 12 / cuDNN 9 runtime DLL preloader for Windows & Linux.

Enables `onnxruntime-gpu` (`CUDAExecutionProvider` / `TensorrtExecutionProvider`) to run
out-of-the-box on end-user machines that only have an NVIDIA display driver (`nvcuda.dll`)
installed without a system-wide CUDA Toolkit (`CUDA_PATH`), by discovering bundled
`nvidia-*-cu12` wheel directories in `site-packages` or PyInstaller `sys._MEIPASS`.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import ctypes
import hashlib
import importlib.util
import lzma
import os
import shutil
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any

_LOCK = threading.Lock()
_EXTRACT_LOCK = threading.Lock()
_PRELOADED = False
_BG_WARMUP_STARTED = False
_DLL_DIR_HANDLES: list[Any] = []
_DISCOVERED_DIRS: list[str] = []


def _log_cuda(message: str) -> None:
    stream = sys.stderr or sys.stdout
    if stream is not None:
        with contextlib.suppress(Exception):
            stream.write(f"[cuda_loader] {message}\n")
            stream.flush()


def _has_nvidia_gpu_driver() -> bool:
    """Fast (<1 ms, zero subprocess) check for an installed NVIDIA GPU driver."""
    if os.environ.get("PORTRAIT_CRAFT_CUDA_ARCHIVE", "").strip():
        return True
    if os.name == "nt":
        system_root = os.environ.get("SYSTEMROOT") or r"C:\Windows"
        if (Path(system_root) / "System32" / "nvcuda.dll").is_file():
            return True
        try:
            ctypes.WinDLL("nvcuda.dll")
            return True
        except OSError:
            return False
    if Path("/dev/nvidiactl").exists() or Path("/dev/nvidia0").exists():
        return True
    try:
        ctypes.CDLL("libcuda.so.1")
        return True
    except OSError:
        return False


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
            for base in (exe_dir, exe_dir.parent):
                for rel in ("cuda-runtime.zip", "resources/cuda-runtime.zip"):
                    cand = base / rel
                    if cand.is_file() and cand not in archives:
                        archives.append(cand)
    return archives


def _find_extracted_cuda_cache(archive: Path) -> Path | None:
    """Return an already-extracted CUDA cache dir if `.ready` is present (never extracts)."""
    try:
        fingerprint = _archive_fingerprint(archive)
        target_dir = _cuda_cache_base_dir() / fingerprint
        if (target_dir / ".ready").is_file():
            return target_dir
    except Exception:
        pass
    return None


def _cleanup_stale_staging_dirs(cache_base: Path, *, keep_name: str | None = None) -> None:
    """Best-effort cleanup of interrupted `.extracting-*` directories from killed launches."""
    now = time.time()
    with contextlib.suppress(OSError):
        for entry in cache_base.iterdir():
            if not entry.is_dir() or not entry.name.startswith(".extracting-"):
                continue
            if keep_name and entry.name == keep_name:
                continue
            with contextlib.suppress(OSError):
                age_sec = now - entry.stat().st_mtime
                if age_sec > 30:
                    shutil.rmtree(entry, ignore_errors=True)


def _promote_staging_dir(staging_dir: Path, target_dir: Path, fingerprint: str) -> Path:
    """Promote staging_dir into target_dir resiliently even when Windows Defender holds handles."""
    ready_marker = target_dir / ".ready"
    staging_ready = staging_dir / ".ready"
    staging_ready.write_text(fingerprint, encoding="utf-8")

    # Retry atomic directory rename to survive brief Windows Defender real-time scan locks.
    last_err: OSError | None = None
    for attempt in range(8):
        try:
            os.replace(staging_dir, target_dir)
            return target_dir
        except OSError as exc:
            last_err = exc
            if ready_marker.is_file():
                shutil.rmtree(staging_dir, ignore_errors=True)
                return target_dir
            if target_dir.exists() and not ready_marker.is_file():
                shutil.rmtree(target_dir, ignore_errors=True)
            time.sleep(min(0.25 * (attempt + 1), 1.0))

    # Fallback when Windows Defender still locks the staging directory handle: copy files
    # individually into target_dir and write `.ready` last so extraction work is never lost.
    _log_cuda(
        f"os.replace({staging_dir.name} -> {target_dir.name}) blocked ({last_err}); "
        "falling back to per-file promotion"
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    for src in staging_dir.rglob("*"):
        rel = src.relative_to(staging_dir)
        if rel.name == ".ready":
            continue
        dst = target_dir / rel
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
                try:
                    os.replace(src, dst)
                except OSError:
                    shutil.copy2(src, dst)
    ready_marker.write_text(fingerprint, encoding="utf-8")
    shutil.rmtree(staging_dir, ignore_errors=True)
    return target_dir


def _ensure_cuda_archive_extracted(archive: Path) -> Path | None:
    """Stream-extract a bundled cuda-runtime.zip once into a writable per-user cache dir."""
    with _EXTRACT_LOCK:
        try:
            fingerprint = _archive_fingerprint(archive)
            cache_base = _cuda_cache_base_dir()
            target_dir = cache_base / fingerprint
            ready_marker = target_dir / ".ready"
            if ready_marker.is_file():
                return target_dir

            cache_base.mkdir(parents=True, exist_ok=True)
            staging_name = f".extracting-{fingerprint}-{os.getpid()}"
            _cleanup_stale_staging_dirs(cache_base, keep_name=staging_name)
            staging_dir = cache_base / staging_name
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

            t0 = time.perf_counter()
            _log_cuda(f"extracting {len(members)} CUDA DLLs from {archive.name} into {target_dir}")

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

            final_dir = _promote_staging_dir(staging_dir, target_dir, fingerprint)
            dt = time.perf_counter() - t0
            _log_cuda(f"CUDA runtime ready at {final_dir} ({dt:.1f}s)")

            # Prune stale CUDA cache versions so upgrades do not leave orphaned gigabytes behind.
            with contextlib.suppress(OSError):
                for entry in cache_base.iterdir():
                    if (
                        entry.is_dir()
                        and entry.name != fingerprint
                        and not entry.name.startswith(".extracting-")
                    ):
                        shutil.rmtree(entry, ignore_errors=True)

            return final_dir
        except Exception as exc:
            _log_cuda(f"CUDA archive extraction failed: {exc}")
            return None


def _candidate_nvidia_roots(*, extract_archive: bool = True) -> tuple[list[Path], bool]:
    """Discover CUDA DLL roots. Returns `(roots, deferred_archive)`."""
    roots: list[Path] = []
    deferred_archive = False
    explicit_cuda_dir = os.environ.get("PORTRAIT_CRAFT_CUDA_DIR", "").strip()
    if explicit_cuda_dir:
        explicit_path = Path(explicit_cuda_dir)
        if explicit_path.is_dir():
            roots.append(explicit_path)

    if getattr(sys, "frozen", False) and sys.executable:
        with contextlib.suppress(OSError):
            exe_dir = Path(sys.executable).resolve().parent
            for base in (exe_dir, exe_dir.parent):
                for rel in ("nvidia", "resources/nvidia"):
                    cand = base / rel
                    if cand.is_dir():
                        roots.append(cand)

    archives = _candidate_cuda_archives()
    if archives and _has_nvidia_gpu_driver():
        for archive in archives:
            cached = _find_extracted_cuda_cache(archive)
            if cached is not None and cached.is_dir():
                roots.append(cached)
            elif extract_archive:
                extracted = _ensure_cuda_archive_extracted(archive)
                if extracted is not None and extracted.is_dir():
                    roots.append(extracted)
            else:
                deferred_archive = True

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
    return unique, deferred_archive


def preload_nvidia_cuda_runtime(*, extract_archive: bool = True) -> list[str]:
    """Discover and register bundled NVIDIA CUDA/cuDNN wheel DLL directories.

    Pass `extract_archive=False` during startup hardware probing so cold launches never block
    HTTP server binding on multi-gigabyte LZMA decompression; already-extracted caches are still
    registered immediately, and full extraction happens either in the background warmup thread or
    on-demand before the first CUDA ONNX session opens.
    """
    global _PRELOADED
    if _PRELOADED:
        return list(_DISCOVERED_DIRS)

    with _LOCK:
        if _PRELOADED:
            return list(_DISCOVERED_DIRS)

        nv_roots, deferred_archive = _candidate_nvidia_roots(extract_archive=extract_archive)
        dll_dirs: list[Path] = []
        for nv_root in nv_roots:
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
                if d_str not in _DISCOVERED_DIRS:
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

        if not deferred_archive:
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


def start_cuda_runtime_background_warmup(*, delay_seconds: float = 1.5) -> bool:
    """Extract & register bundled CUDA DLLs asynchronously so sidecar HTTP port opens immediately."""
    global _BG_WARMUP_STARTED
    if _PRELOADED or _BG_WARMUP_STARTED:
        return False
    archives = _candidate_cuda_archives()
    if not archives or not _has_nvidia_gpu_driver():
        return False
    if all(_find_extracted_cuda_cache(a) is not None for a in archives):
        preload_nvidia_cuda_runtime(extract_archive=False)
        return False

    _BG_WARMUP_STARTED = True

    def _worker() -> None:
        if delay_seconds > 0:
            time.sleep(delay_seconds)
        try:
            preload_nvidia_cuda_runtime(extract_archive=True)
        except Exception as exc:
            _log_cuda(f"background CUDA warmup failed: {exc}")

    threading.Thread(target=_worker, name="pc-cuda-warmup", daemon=True).start()
    return True
