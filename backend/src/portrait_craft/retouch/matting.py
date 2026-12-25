"""Optional local ONNX high-resolution portrait matting hook (BiRefNet / MODNet)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


class OptionalOnnxMattingSegmenter:
    """Loads an external BiRefNet or MODNet ONNX model from `birefnet_matting.json` if present."""

    def __init__(self, manifest_path: Path | None = None) -> None:
        self.manifest_path = manifest_path
        self._session: Any | None = None
        self._input_size: int = 1024
        self._normalize: str = "imagenet"
        self._lock = threading.Lock()
        self._checked = False
        self._available = False

    def _load_manifest(self) -> Path | None:
        if self.manifest_path is None or not self.manifest_path.is_file():
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        model_rel = data.get("model_path")
        if not isinstance(model_rel, str) or not model_rel:
            return None
        candidate = Path(model_rel)
        if not candidate.is_absolute():
            candidate = (self.manifest_path.parent / candidate).resolve()
        if not candidate.is_file():
            return None
        size = data.get("input_size", 1024)
        if isinstance(size, int) and 256 <= size <= 2048:
            self._input_size = size
        norm = data.get("normalize", "imagenet")
        if isinstance(norm, str) and norm in {"imagenet", "unit", "minus_one"}:
            self._normalize = norm
        return candidate

    @property
    def available(self) -> bool:
        with self._lock:
            if self._checked:
                return self._available
            self._checked = True
            model_path = self._load_manifest()
            if model_path is None:
                return False
            try:
                import onnxruntime as ort  # type: ignore[import-not-found]

                providers = ort.get_available_providers()
                selected = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in providers]
                self._session = ort.InferenceSession(str(model_path), providers=selected or None)
                self._available = True
            except Exception:
                self._session = None
                self._available = False
            return self._available

    def matte(self, image: RGBImage) -> NDArray[np.float32] | None:
        """Predict a 0..1 foreground matte when ONNX matting is active; else return None."""
        if not self.available or self._session is None:
            return None
        height, width = image.shape[:2]
        size = self._input_size
        resized = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
        tensor = resized.astype(np.float32).transpose(2, 0, 1)[None, ...] / 255.0
        if self._normalize == "imagenet":
            tensor = (tensor - _IMAGENET_MEAN) / _IMAGENET_STD
        elif self._normalize == "minus_one":
            tensor = tensor * 2.0 - 1.0
        input_name = self._session.get_inputs()[0].name
        with self._lock:
            raw = self._session.run(None, {input_name: tensor})[-1]
        pred = np.asarray(raw, dtype=np.float32).squeeze()
        if pred.size == 0 or not np.all(np.isfinite(pred)):
            return None
        if float(pred.min()) < 0.0 or float(pred.max()) > 1.0:
            pred = 1.0 / (1.0 + np.exp(-np.clip(pred, -20.0, 20.0)))
        resized_alpha = cv2.resize(np.clip(pred, 0.0, 1.0), (width, height), interpolation=cv2.INTER_LINEAR)
        return np.ascontiguousarray(np.clip(resized_alpha, 0.0, 1.0), dtype=np.float32)
