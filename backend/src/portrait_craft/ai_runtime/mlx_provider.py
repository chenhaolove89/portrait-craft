"""MLX plugin registration and thread-affine Apple Silicon inference sessions."""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import os
import sys
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from portrait_craft.ai_runtime.coreml import COREML, CPU, is_apple_silicon

MLX = "MLXExecutionProvider"
_lock = threading.Lock()
_registered = False

# Names correspond to immutable weights in the model catalog. The pool routes the
# two-file SAM bundle together. CPU stays available on setup or execution failure.
_METAL_MODELS = frozenset({
    "rtmpose-m-wholebody",
    "sam2-1-hiera-tiny",
    "lama-inpaint-large",
    "upernet-convnext-tiny-ade20k",
    "insightface-antelopev2-glintr100",
    "siglip2-base-vision-fp16",
    "fairface-age-vit-fp16",
    "vitpose-base-fp16",
    "segformer-b5-face-parsing-fp16",
    "codeformer-fp16",
    "codeformer-fp32",
    "scunet-psnr-denoise",
    "depth-anything-v3-mono-large-q4f16",
    "depth-anything-v3-mono-large-fp16",
    "metric3d-v2-vits-normal-fp16",
    "metric3d-v2-vitl-normal-fp16",
    "siglip2-large-vision-fp16",
    "siglip2-so400m-vision-fp16",
    "nafnet-sidd-width64",
    "birefnet-portrait-fp16",
    "birefnet-hr-matting",
})
_PROMOTE = frozenset({
    "segformer_b5_face_parsing_fp16.onnx", "metric3d_v2_vits_fp16.onnx",
    "metric3d_v2_vitl_fp16.onnx", "siglip2_so400m_384_vision_fp16.onnx",
    "siglip2_large_384_vision_fp16.onnx",
    "fairface_age_vit_fp16.onnx", "fairface_gender_vit_fp16.onnx", "vitpose_base_simple_fp16.onnx",
})
_PRESERVE_CASTS = frozenset({"codeformer_fp16.onnx"})
_COMPACT_MATTE = frozenset({"birefnet_portrait_fp16.onnx", "birefnet_hr_matting.onnx"})
_DEPTH = frozenset({"da3_mono_large_q4f16.onnx", "da3_mono_large_fp16.onnx"})
_DENOISE_DIMS = {
    "scunet_psnr.onnx": ("unk__0", "unk__1", "unk__2", "unk__3"),
    # The upstream export labels axes 2 and 3 as width, height, in that order.
    "nafnet_sidd_width64.onnx": ("batch", 3, "width", "height"),
}
_REWRITE = _PROMOTE | _PRESERVE_CASTS | _COMPACT_MATTE
_CPU_MODELS = frozenset({
    "yunet-face-detector", "schp-atr-18-int8",
})
# The editor supplies one fixed-size input per request. Binding known dimensions
# before partitioning avoids hundreds of CPU/MLX transfers per face or selection.
_FIXED_INPUTS = {
    "segformer_b5_face_parsing_fp16.onnx": {"batch_size": 1, "num_channels": 3, "height": 512, "width": 512},
    "siglip2_large_384_vision_fp16.onnx": {"batch_size": 1, "num_channels": 3, "height": 384, "width": 384},
    "siglip2_so400m_384_vision_fp16.onnx": {"batch_size": 1, "num_channels": 3, "height": 384, "width": 384},
    "lama_fp32.onnx": {"batch": 1},
    "codeformer_fp16.onnx": {"batch": 1},
    "codeformer_fp32.onnx": {"batch": 1},
    "metric3d_v2_vits_fp16.onnx": {"batch_size": 1, "height": 518, "width": 518},
    "metric3d_v2_vitl_fp16.onnx": {"batch_size": 1, "height": 518, "width": 518},
}


_METAL_MICRO_MODELS = frozenset({
    "pc_skin_unet_v2.onnx", "pc_eyeglass_deglare_v1.onnx", "pc_face_restore_unet_v1.onnx",
})


def micro_provider(path: Path) -> str | None:
    """Return a measured route only for shipped micro models on the native platform."""
    if not is_apple_silicon() or path.resolve().parent != Path(__file__).resolve().parents[1] / "models":
        return None
    mode = os.environ.get("PORTRAIT_CRAFT_APPLE_BACKEND", "auto").lower()
    if mode == "coreml":
        return None
    if mode == "cpu":
        return CPU
    if mode == "mlx" or path.name in _METAL_MICRO_MODELS:
        return MLX
    return CPU


def apple_providers(model_id: str, providers: Sequence[str]) -> Sequence[str]:
    """Use measured routes only for local Apple requests. Always honor explicit CPU."""
    if not providers or providers[0] != COREML:
        return providers
    mode = os.environ.get("PORTRAIT_CRAFT_APPLE_BACKEND", "auto").lower()
    if mode == "cpu":
        return (CPU,)
    if mode == "coreml":
        return providers
    if model_id in _METAL_MODELS:
        return (MLX, CPU)
    if model_id in _CPU_MODELS:
        return (CPU,)
    return providers


@lru_cache(maxsize=1)
def _catalog_weights() -> dict[str, tuple[int, str]]:
    from portrait_craft.ai_runtime.manifest import (
        load_builtin_manifest,
        load_extended_onnx_manifest,
    )

    catalog = load_builtin_manifest().merged(load_extended_onnx_manifest())
    return {
        item.filename: (item.size_bytes, item.sha256)
        for model in catalog.models if model.runtime == "onnx"
        for item in (model, *model.auxiliary_files)
    }


@lru_cache(maxsize=48)
def _known_weight(path: Path, stamp: tuple[int, int, int, int]) -> bool:
    expected = _catalog_weights().get(path.name)
    if expected is None or stamp[0] != expected[0]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected[1]


def _verify_weight(path: Path) -> None:
    """A renamed or locally replaced model is not eligible for catalog graph edits."""
    stat = path.stat()
    stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino)
    if not _known_weight(path, stamp):
        raise ValueError("Apple graph preparation requires original model center weights")


@lru_cache(maxsize=1)
def _bind_embedded_metal(plugin: Path) -> Any:
    """Keep MLX-C loaded and point it at the shader library inside the extracted engine.

    The main bundle belongs to the desktop app and PyInstaller can alias dylibs at
    the extraction root. Neither is a reliable location to discover mlx.metallib.
    """
    folder = plugin.resolve(strict=True).parent
    shaders = folder / "mlx.metallib"
    with shaders.open("rb") as handle:
        if handle.read(4) != b"MTLB":
            raise RuntimeError("Invalid bundled MLX shader library")
    lib = ctypes.CDLL(str(folder / "libmlxc.dylib"))
    set_path = lib.mlx_metal_set_metallib_path
    set_path.argtypes = [ctypes.c_char_p]
    set_path.restype = ctypes.c_int
    if set_path(os.fsencode(shaders)) != 0:
        raise RuntimeError("Failed to select the packaged MLX shader library")
    return lib


_BASE_CACHE_MB = 128
_LARGE_CACHE_MB = 512
_CACHE_TILES = {"scunet_psnr.onnx": 384, "nafnet_sidd_width64.onnx": 512}


def denoiser_precision(filename: str, shape: tuple[int, ...]) -> str:
    if shape not in ((1, 3, 256, 256), (1, 3, 384, 384), (1, 3, 512, 512)):
        return "fp32"
    return {"scunet_psnr.onnx": "fp16", "nafnet_sidd_width64.onnx": "block"}.get(filename, "fp32")


def _tile_cache_mb(filename: str, shape: tuple[int, ...]) -> int:
    """Expand the free-buffer cache only for measured workloads with live headroom."""
    edge = _CACHE_TILES.get(filename)
    if not edge or shape != (1, 3, edge, edge):
        return _BASE_CACHE_MB
    from portrait_craft.core.metal_lut import device_info, memory_info

    ram, gpu = memory_info(), device_info()
    # A 512 px tile peaked at about 3 GiB in isolation. Keep at least
    # another 512 MiB free and use the small cache if either probe fails.
    if not ram or not gpu or min(ram[0], gpu[0] - gpu[1]) < 3584:
        return _BASE_CACHE_MB
    return _LARGE_CACHE_MB


def _trim_tile_cache() -> None:
    """MLX's allocator is process-wide. Drop unused blocks on the original inference thread."""
    import onnxruntime_ep_mlx

    with _lock:
        folder = Path(onnxruntime_ep_mlx.library_path()).resolve(strict=True).parent
        lib = ctypes.CDLL(str(folder / "libmlxc.dylib"))
        reset = lib.mlx_set_cache_limit
        reset.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.c_size_t]
        reset.restype = ctypes.c_int
        discard = lib.mlx_clear_cache
        discard.argtypes = []
        discard.restype = ctypes.c_int
        previous = ctypes.c_size_t()
        if reset(ctypes.byref(previous), _BASE_CACHE_MB << 20) != 0 or discard() != 0:
            raise RuntimeError("Unable to release the MLX tile cache")


def configure_mlx(opts: Any, *, cache_mb: int = _BASE_CACHE_MB) -> None:
    global _registered
    if not is_apple_silicon():
        raise RuntimeError("MLX inference requires Apple Silicon")
    with _lock:
        if not _registered:
            import onnxruntime_ep_mlx

            if getattr(sys, "frozen", False):
                _bind_embedded_metal(Path(onnxruntime_ep_mlx.library_path()))
            onnxruntime_ep_mlx.register_execution_provider_library()
            _registered = True
    # This allocator setting is process-wide. Do not pin unified memory for a model.
    opts.add_session_config_entry("ep.mlx.cache_limit_bytes", str(cache_mb << 20))
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False


class AppleSession:
    """Load, run and release each MLX session on one thread, including after a UI thread change."""

    def __init__(self, path: Path, *, profile: bool = False) -> None:
        # Only the explicit diagnostic enables profiling and stores aggregate counts.
        self._profile = profile
        self.kernel_calls: dict[str, int] = {}
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pc-metal")
        self._lock = threading.Lock()
        self._closed = False
        self._expanded_cache = False
        self.tile_precision = "fp32"
        self.precision_fallback: str | None = None
        self.last_tile: dict[str, Any] | None = None
        self._session: Any = None
        self._work: tempfile.TemporaryDirectory[str] | None = None
        self._path = path
        self._bound_shape: tuple[int, ...] = ()
        self._specialize_crop = path.name in _METAL_MICRO_MODELS
        self._dynamic = path.name in _DENOISE_DIMS or path.name in _DEPTH
        if self._dynamic:
            # Keep the editor's original metadata across calls. The aligned last tile may
            # be smaller than 256 px, and DA3 selects a smaller branch during OOM retry.
            is_depth = path.name in _DEPTH
            dtype = "tensor(float16)" if is_depth else "tensor(float)"
            shape = [1, 3, "height", "width"] if is_depth else list(_DENOISE_DIMS[path.name])
            self._inputs = [SimpleNamespace(name="input", shape=shape, type=dtype)]
            self._outputs = [SimpleNamespace(
                name="depth" if is_depth else "output", type=dtype,
                shape=[1, 1 if is_depth else 3, *shape[-2:]],
            )]
            return
        try:
            self._executor.submit(self._load, path).result()
        except Exception:
            self.close()
            raise

    def _load(self, path: Path, shape: tuple[int, ...] = ()) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        if path.name in _REWRITE or path.name in _FIXED_INPUTS or self._dynamic:
            _verify_weight(path)
        if path.name in _DENOISE_DIMS:
            cache_mb = _tile_cache_mb(path.name, shape)
            configure_mlx(opts, cache_mb=cache_mb)
            self._expanded_cache = cache_mb > _BASE_CACHE_MB
        else:
            configure_mlx(opts)
        for name, value in _FIXED_INPUTS.get(path.name, {}).items():
            opts.add_free_dimension_override_by_name(name, value)
        if self._specialize_crop and shape:
            for dim, value in (("batch", 1), ("height", shape[2]), ("width", shape[3])):
                opts.add_free_dimension_override_by_name(dim, value)
        if path.name in _DEPTH:
            # Resolving the original DA3 selector lets ORT eliminate inactive branches
            # and keeps Q4 weights packed.
            opts.add_free_dimension_override_by_name("height", shape[2])
            opts.add_free_dimension_override_by_name("width", shape[3])
        if path.name in _DENOISE_DIMS:
            for dim, value in zip(_DENOISE_DIMS[path.name], shape, strict=True):
                if isinstance(dim, str):
                    opts.add_free_dimension_override_by_name(dim, value)
        if path.name in _DENOISE_DIMS and not self.precision_fallback:
            self.tile_precision = denoiser_precision(path.name, shape)
        reduced = self.tile_precision != "fp32"
        if self._profile or path.name in _REWRITE or reduced:
            self._work = tempfile.TemporaryDirectory(prefix="pc-metal-")
        if self._profile:
            assert self._work is not None
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(self._work.name) / "calls")
        if path.name in _REWRITE or reduced:
            from portrait_craft.ai_runtime import apple_precision

            assert self._work is not None
            target = Path(self._work.name) / "working.onnx"
            if reduced:
                apple_precision.prepare_denoiser(path, target, self.tile_precision)
            elif path.name in _PRESERVE_CASTS:
                apple_precision.preserve_cpu_rounding(path, target)
            elif path.name in _COMPACT_MATTE:
                apple_precision.optimize_matte(path, target)
            else:
                apple_precision.promote_fp16(path, target)
                from portrait_craft.ai_runtime import apple_normals

                if path.name in apple_normals.RESIZES:
                    apple_normals.consolidate_resizes(path, target)
            path = target
        try:
            session = ort.InferenceSession(str(path), sess_options=opts, providers=[MLX, CPU])
        except Exception as exc:
            from portrait_craft.ai_runtime.pool import is_oom_error

            if is_oom_error(exc):
                raise
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            session = ort.InferenceSession(str(path), sess_options=opts, providers=[MLX, CPU])
        session.disable_fallback()
        if session.get_providers()[:1] != [MLX]:
            raise RuntimeError("MLX registration failed; retry with an explicit CPU session")
        if not self._dynamic and not shape:
            self._inputs = session.get_inputs()
            self._outputs = session.get_outputs()
        elif tuple(session.get_inputs()[0].shape) != shape:
            raise RuntimeError("Apple session did not bind the requested shape")
        self._bound_shape = shape
        self._session = session

    def get_inputs(self) -> list:
        return list(self._inputs)

    def get_outputs(self) -> list:
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        return [MLX, CPU]

    def _run(self, outputs: list[str] | None, feeds: dict) -> list[Any]:
        from portrait_craft.ai_runtime.pool import is_oom_error

        try:
            return self._execute(outputs, feeds)
        except Exception as exc:
            # Only retry a failed compact denoiser. Memory errors must shrink
            # the tile, never allocate a larger graph under memory pressure.
            if self.tile_precision == "fp32" or self.precision_fallback or is_oom_error(exc):
                raise
            self.precision_fallback = type(exc).__name__
        # Drop any exception traceback and the compact graph before reopening
        # the original verified file on the same MLX thread. Retry just once.
        self._release()
        self.kernel_calls = {}
        return self._execute(outputs, feeds)

    def _execute(self, outputs: list[str] | None, feeds: dict) -> list[Any]:
        from portrait_craft.ai_runtime.pool import NonFiniteOutputError

        if self._specialize_crop:
            # 512 px is a frequent face crop. Specialization was faster here, but not
            # on smaller crops. Preserve the input as supplied, including non-square
            # shapes, and keep only one session on the original inference thread.
            requested = tuple(feeds["input"].shape)
            crop = requested if requested == (1, 4, 512, 512) else ()
            if self._session is None or self._bound_shape != crop:
                self._release()
                self.kernel_calls = {}
                self._load(self._path, crop)
        if self._dynamic:
            shape = tuple(feeds["input"].shape)
            if len(shape) != 4 or shape[:2] != (1, 3) or min(shape[2:]) < 1:
                raise ValueError("Expected a single RGB tile")
            if self._path.name in _DEPTH and (shape[2] != shape[3] or shape[2] not in (252, 364, 518, 728, 1036)):
                raise ValueError("Unsupported DA3 input size")
            if self._session is None or shape != self._bound_shape:
                self._release()
                self.kernel_calls = {}
                self._load(self._path, shape)
        values = self._session.run(outputs, feeds)
        if self._profile and not self.kernel_calls:
            import json

            from portrait_craft.ai_runtime.apple_benchmark import _execution_counts

            profile = Path(self._session.end_profiling())
            self.kernel_calls = _execution_counts(json.loads(profile.read_text(encoding="utf8")))
            if not self.kernel_calls.get(MLX):
                raise RuntimeError("MLX was registered but no MLX kernel was executed")
        if not values or not all(np.isfinite(value).all() for value in values):
            raise NonFiniteOutputError("Invalid MLX inference output")
        if self.tile_precision != "fp32":
            if len(values) != 1 or values[0].shape != self._bound_shape or values[0].dtype != np.float32:
                raise ValueError("Invalid reduced-precision tile")
            if self._path.name == "scunet_psnr.onnx" and (values[0].min() < -0.5 or values[0].max() > 1.5):
                raise ValueError("SCUNet output is outside the expected RGB range")
        if self._path.name in _DENOISE_DIMS:
            # Publish shape and precision only after a successful dispatch.
            # Replace the whole snapshot so status polling never waits for a tile.
            self.last_tile = {
                "calls": 1 + (self.last_tile["calls"] if self.last_tile else 0),
                "shape": list(self._bound_shape),
                "precision": self.tile_precision,
            }
        return values

    def run(self, outputs: list[str] | None, feeds: dict) -> list[Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("MLX session is closed")
            return self._executor.submit(self._run, outputs, feeds).result()

    def _release(self) -> None:
        self._session = None
        self.tile_precision = "fp32"
        self.last_tile = None
        if self._expanded_cache:
            self._expanded_cache = False
            _trim_tile_cache()
        if self._work is not None:
            with contextlib.suppress(OSError):
                self._work.cleanup()
            self._work = None

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._executor.submit(self._release).result()
            finally:
                self._executor.shutdown(wait=True)
