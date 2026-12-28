"""MLX plugin registration and thread-affine Apple Silicon inference sessions."""

from __future__ import annotations

import contextlib
import os
import tempfile
import threading
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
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
})
_PROMOTE = frozenset({
    "segformer_b5_face_parsing_fp16.onnx", "codeformer_fp16.onnx",
    "fairface_age_vit_fp16.onnx", "fairface_gender_vit_fp16.onnx", "vitpose_base_simple_fp16.onnx",
})
_CPU_MODELS = frozenset({
    "yunet-face-detector", "schp-atr-18-int8", "scunet-psnr-denoise",
    "metric3d-v2-vits-normal-fp16",
})
# The editor always supplies a single 512 px crop. Resolving these symbolic
# dimensions before partitioning avoids hundreds of CPU/MLX transfers per face.
_FIXED_INPUTS = {
    "segformer_b5_face_parsing_fp16.onnx": {"batch_size": 1, "num_channels": 3, "height": 512, "width": 512},
    "codeformer_fp16.onnx": {"batch": 1},
    "codeformer_fp32.onnx": {"batch": 1},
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


def configure_mlx(opts: Any) -> None:
    global _registered
    if not is_apple_silicon():
        raise RuntimeError("MLX inference requires Apple Silicon")
    with _lock:
        if not _registered:
            import onnxruntime_ep_mlx

            onnxruntime_ep_mlx.register_execution_provider_library()
            _registered = True
    # This allocator setting is process-wide. Do not pin unified memory for a model.
    opts.add_session_config_entry("ep.mlx.cache_limit_bytes", str(128 << 20))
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
        self._session: Any = None
        self._work: tempfile.TemporaryDirectory[str] | None = None
        try:
            self._executor.submit(self._load, path).result()
        except Exception:
            self.close()
            raise

    def _load(self, path: Path) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        configure_mlx(opts)
        for name, value in _FIXED_INPUTS.get(path.name, {}).items():
            opts.add_free_dimension_override_by_name(name, value)
        if self._profile or path.name in _PROMOTE:
            self._work = tempfile.TemporaryDirectory(prefix="pc-metal-")
        if self._profile:
            assert self._work is not None
            opts.enable_profiling = True
            opts.profile_file_prefix = str(Path(self._work.name) / "calls")
        if path.name in _PROMOTE:
            from portrait_craft.ai_runtime.apple_precision import promote_fp16

            assert self._work is not None
            target = Path(self._work.name) / "working.onnx"
            promote_fp16(path, target)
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
        self._inputs = session.get_inputs()
        self._outputs = session.get_outputs()
        self._session = session

    def get_inputs(self) -> list:
        return list(self._inputs)

    def get_outputs(self) -> list:
        return list(self._outputs)

    def get_providers(self) -> list[str]:
        return [MLX, CPU]

    def _run(self, outputs: list[str] | None, feeds: dict) -> list[Any]:
        from portrait_craft.ai_runtime.pool import NonFiniteOutputError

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
        return values

    def run(self, outputs: list[str] | None, feeds: dict) -> list[Any]:
        with self._lock:
            if self._closed:
                raise RuntimeError("MLX session is closed")
            return self._executor.submit(self._run, outputs, feeds).result()

    def _release(self) -> None:
        self._session = None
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
