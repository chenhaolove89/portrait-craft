"""Apple Silicon LUT dispatch. The NumPy implementation remains the numerical reference."""

from __future__ import annotations

import ctypes
import logging
import os
import platform
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from portrait_craft.core.luts import CubeLUT, _apply_lut_cpu

_lock = threading.Lock()
_kernel: Any = None
_failure: str | None = None
_library_name = "libPortraitCraftMetal.dylib"


def _dispatch(
    kernel: Any, source: NDArray[np.float32], lut: CubeLUT, strength: float,
) -> tuple[NDArray[np.float32], float]:
    # Only pass validated buffers over the C ABI. A partial result never escapes on error.
    if source.ndim != 3 or source.shape[2] != 3 or source.dtype != np.float32:
        raise ValueError("Expected an H×W×3 float32 image")
    size = int(lut.size)
    if size < 2 or size > 64 or lut.table.size != size**3 * 3:
        raise ValueError("Invalid Metal LUT dimensions")
    low = np.asarray(lut.domain_min, dtype=np.float32)
    scale = (size - 1) / (np.asarray(lut.domain_max, dtype=np.float32) - low)
    params = np.array([*low, *scale, strength], np.float32)
    if params.shape != (7,) or not np.all(np.isfinite(params)):
        raise ValueError("Invalid Metal LUT parameters")
    table = np.ascontiguousarray(lut.table, dtype=np.float32)
    pixels = np.ascontiguousarray(source)
    result = np.empty_like(pixels)
    elapsed = ctypes.c_double()
    status = kernel(
        pixels.ctypes.data, table.ctypes.data, result.ctypes.data, params.ctypes.data,
        size, pixels.size // 3, ctypes.byref(elapsed),
    )
    if status != 0 or not np.isfinite(result).all():
        raise RuntimeError(f"Metal LUT failed (status {status})")
    return result, elapsed.value


def _verify_kernel(kernel: Any) -> None:
    rng = np.random.default_rng(572)
    sample = rng.random((23, 37, 3), dtype=np.float32)
    sample[0, :3] = [[0, 0, 0], [1, 1, 1], [0, 0.5, 1]]
    lut = CubeLUT(7, rng.random((7, 7, 7, 3), dtype=np.float32), (0, 0.1, 0), (0.93, 0.8, 1))
    actual, _ = _dispatch(kernel, sample, lut, 0.73)
    expected = _apply_lut_cpu(sample, lut, 0.73)
    if not np.allclose(actual, expected, atol=2e-6, rtol=0):
        raise RuntimeError("Metal LUT failed the CPU parity check")


def _native_library() -> ctypes.CDLL:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise RuntimeError("Apple Silicon is required")
    here = Path(__file__).resolve()
    if getattr(sys, "frozen", False):
        library = here.with_name(_library_name)
    else:
        library = here.parents[3] / "build" / "apple-metal" / _library_name
    return ctypes.CDLL(str(library))


def task_gpu_counter() -> int | None:
    """Read macOS's per-process GPU counter. Zero can also mean unsupported."""
    try:
        query = _native_library().pc_task_gpu_counter
        query.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        query.restype = ctypes.c_int
        value = ctypes.c_uint64()
        if query(ctypes.byref(value)) == 0:
            return value.value
    except (OSError, AttributeError, RuntimeError):
        pass
    return None


def memory_info() -> tuple[int, int, int] | None:
    """Return reclaimable RAM, task physical footprint and its lifetime peak (MiB)."""
    try:
        query = _native_library().pc_memory_info
        query.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 3
        query.restype = ctypes.c_int
        available, footprint, peak = (ctypes.c_uint64() for _ in range(3))
        if query(ctypes.byref(available), ctypes.byref(footprint), ctypes.byref(peak)) == 0:
            return available.value >> 20, footprint.value >> 20, peak.value >> 20
    except (OSError, AttributeError, RuntimeError):
        pass
    return None


def device_info() -> tuple[int, int, bool] | None:
    """Return Metal's recommended working set and process allocations (MiB), plus BF16."""
    try:
        query = _native_library().pc_metal_device_info
        query.argtypes = [ctypes.POINTER(ctypes.c_uint64)] * 2 + [ctypes.POINTER(ctypes.c_int)]
        query.restype = ctypes.c_int
        recommended = ctypes.c_uint64()
        allocated = ctypes.c_uint64()
        bf16 = ctypes.c_int()
        if query(ctypes.byref(recommended), ctypes.byref(allocated), ctypes.byref(bf16)) != 0:
            return None
        return recommended.value >> 20, allocated.value >> 20, bool(bf16.value)
    except (OSError, AttributeError, RuntimeError):
        return None


def _load_kernel() -> Any:
    kernel = _native_library().pc_metal_lut
    kernel.argtypes = [ctypes.c_void_p] * 4 + [
        ctypes.c_uint32, ctypes.c_size_t, ctypes.POINTER(ctypes.c_double),
    ]
    kernel.restype = ctypes.c_int
    _verify_kernel(kernel)
    return kernel


def metal_lut(
    source: NDArray[np.float32], lut: CubeLUT, strength: float,
) -> tuple[NDArray[np.float32], float]:
    """Run on Metal or raise. Return pixels and command-buffer GPU time in milliseconds."""
    global _kernel, _failure
    with _lock:
        if _failure is not None:
            raise RuntimeError(_failure)
        try:
            if _kernel is None:
                _kernel = _load_kernel()
            return _dispatch(_kernel, source, lut, strength)
        except (OSError, RuntimeError, AttributeError) as exc:
            _failure = str(exc)
            logging.getLogger(__name__).warning("Metal LUT disabled, using CPU: %s", exc)
            raise


def try_metal_lut(
    source: NDArray[np.float32], lut: CubeLUT, strength: float,
) -> NDArray[np.float32] | None:
    if _failure is not None or os.environ.get("PORTRAIT_CRAFT_METAL_LUT") == "0":
        return None
    try:
        return metal_lut(source, lut, strength)[0]
    except (OSError, RuntimeError, AttributeError, ValueError, MemoryError):
        return None
