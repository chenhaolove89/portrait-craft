"""Core ML configuration shared by the model pool and standalone image models."""

from __future__ import annotations

import hashlib
import logging
import os
import platform
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any

import numpy as np

COREML = "CoreMLExecutionProvider"
CPU = "CPUExecutionProvider"
UNITS = ("ALL", "CPUAndGPU", "CPUAndNeuralEngine", "CPUOnly")
_log = logging.getLogger(__name__)


def is_apple_silicon() -> bool:
    return sys.platform == "darwin" and platform.machine().lower() in {"arm64", "aarch64"}


def coreml_provider(
    model: Path,
    *,
    units: str | None = None,
    profile: bool = False,
    cache_root: Path | None = None,
    model_bytes: bytes | None = None,
) -> tuple[str, dict[str, str]]:
    """Use MLProgram for static and variable-size crops. Keep all compute units by default."""
    if units is None:
        units = os.environ.get("PORTRAIT_CRAFT_COREML_UNITS", "ALL").strip()
        if units not in UNITS:
            _log.warning("Unknown Core ML compute units %r, using ALL", units)
            units = "ALL"
    if units not in UNITS:
        raise ValueError(f"Expected one of {UNITS} for PORTRAIT_CRAFT_COREML_UNITS")
    options = {"ModelFormat": "MLProgram", "MLComputeUnits": units}
    if profile:
        options["ProfileComputePlan"] = "1"

    # ORT hashes paths, so replacing weights in place otherwise reuses stale compiled graphs.
    if cache_root is None:
        base = Path(os.environ.get("PORTRAIT_CRAFT_DATA_DIR") or Path(tempfile.gettempdir()) / "portrait-craft")
        cache_root = base / "coreml_cache"
    try:
        stamp = hashlib.sha256(model_bytes or b"")
        if model_bytes is None:
            for path in (model, Path(f"{model}.data"), Path(f"{model}_data")):
                if path == model or path.is_file():
                    stat = path.stat()
                    stamp.update(f"{path.resolve()}:{stat.st_ino}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        directory = cache_root / stamp.hexdigest()[:24]
        directory.mkdir(parents=True, exist_ok=True)
        options["ModelCacheDirectory"] = str(directory)
    except OSError:
        # Compilation without a persistent cache still works on a read-only volume.
        pass
    return COREML, options


def micro_coreml(
    opts: Any, model: Path, *, units: str | None = None, profile: bool = False,
    cache_root: Path | None = None, crop: tuple[int, int] | None = None,
) -> tuple[str | bytes, tuple[str, dict[str, str]]]:
    """Specialize image models to one image. The intent router batches up to eight clauses."""
    if model.name != "pc_intent_router_v1.onnx":
        opts.add_free_dimension_override_by_name("batch", 1)
    # The bundled, self-contained graphs are small. Byte loading keeps their cache stable
    # across PyInstaller's random extraction paths. External graphs retain their own paths.
    bundled = model.resolve().parent == Path(__file__).resolve().parents[1] / "models"
    data = model.read_bytes() if bundled else None
    provider = coreml_provider(
        model, units=units, profile=profile, cache_root=cache_root, model_bytes=data,
    )
    if crop is not None:
        height, width = crop
        opts.add_free_dimension_override_by_name("height", height)
        opts.add_free_dimension_override_by_name("width", width)
        # The same graph has incompatible compiled programs for different shape overrides.
        if directory := provider[1].get("ModelCacheDirectory"):
            provider[1]["ModelCacheDirectory"] = str(Path(directory) / f"{height}x{width}")
    return (data if data is not None else str(model)), provider


class _CropSession:
    """Keep one specialized graph per model, always preserving the original crop and padding."""

    def __init__(self, ort: Any, path: Path, dynamic: Any) -> None:
        self._ort = ort
        self._path = path
        self._dynamic = dynamic
        self._lock = threading.Lock()
        self._crop: tuple[int, int] | None = None
        self._fixed: Any = None

    def get_inputs(self) -> Any:
        return self._dynamic.get_inputs()

    def get_providers(self) -> Any:
        return self._dynamic.get_providers()

    def run(self, outputs: Any, feeds: dict[str, np.ndarray]) -> Any:
        height, width = next(iter(feeds.values())).shape[-2:]
        # Bound both process and disk use. Arbitrary portrait crops stay dynamic.
        if height == width and height in (128, 256, 384, 512):
            with self._lock:
                try:
                    if self._crop is None:
                        self._crop = (height, width)
                        opts = self._ort.SessionOptions()
                        opts.log_severity_level = 3
                        source, ep = micro_coreml(opts, self._path, crop=self._crop)
                        fixed = self._ort.InferenceSession(source, sess_options=opts, providers=[ep, CPU])
                        if fixed.get_providers()[0] == COREML:
                            self._fixed = fixed
                    if self._crop == (height, width) and self._fixed is not None:
                        values = self._fixed.run(outputs, feeds)
                        if all(np.isfinite(value).all() for value in values):
                            return values
                        self._fixed = None
                except Exception as exc:
                    self._fixed = None
                    _log.warning("Cannot specialize %s for %s: %s", self._path.name, self._crop, exc)
        return self._dynamic.run(outputs, feeds)


def maybe_specialize_crops(ort: Any, path: Path, session: Any) -> Any:
    """Enable the additional graph only when explicitly testing on Apple Silicon."""
    if os.getenv("PORTRAIT_CRAFT_COREML_EXACT_CROPS") == "1":
        inputs = session.get_inputs()
        if len(inputs) == 1 and list(inputs[0].shape[-2:]) == ["height", "width"]:
            return _CropSession(ort, path, session)
    return session


class _RecoveringImageSession:
    """Retry optional external models on CPU if Core ML rejects a shape or emits NaNs."""

    def __init__(self, ort: Any, path: Path, opts: Any) -> None:
        self._ort = ort
        self._path = str(path)
        self._opts = opts
        self._lock = threading.Lock()
        try:
            self._session = ort.InferenceSession(
                self._path, sess_options=opts, providers=[coreml_provider(path), CPU],
            )
        except Exception as exc:
            _log.warning("Core ML load failed for %s, retrying on CPU: %s", path.name, exc)
            self._session = self._cpu_session()

    def _cpu_session(self) -> Any:
        return self._ort.InferenceSession(self._path, sess_options=self._opts, providers=[CPU])

    def __getattr__(self, name: str) -> Any:
        return getattr(self._session, name)

    def run(self, outputs: Any, feeds: Any) -> list[Any]:
        with self._lock:
            if self._session.get_providers()[0] == COREML:
                try:
                    result = self._session.run(outputs, feeds)
                    if all(np.isfinite(value).all() for value in result):
                        return result
                    _log.warning("Non-finite Core ML output for %s, retrying on CPU", Path(self._path).name)
                except Exception as exc:
                    _log.warning("Core ML run failed for %s, retrying on CPU: %s", Path(self._path).name, exc)
                self._session = self._cpu_session()
            return self._session.run(outputs, feeds)


def image_session(ort: Any, path: Path, *, opts: Any = None) -> Any:
    """Optional LaMa, matting and OCR hooks retain their prior CUDA/CPU order elsewhere."""
    available = ort.get_available_providers()
    if COREML in available and is_apple_silicon():
        return _RecoveringImageSession(ort, path, opts)
    providers = [ep for ep in ("CUDAExecutionProvider", CPU) if ep in available]
    if opts is None:
        return ort.InferenceSession(str(path), providers=providers or None)
    return ort.InferenceSession(str(path), sess_options=opts, providers=providers or [CPU])
