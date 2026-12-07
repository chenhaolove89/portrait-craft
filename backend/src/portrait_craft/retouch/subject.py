"""Soft local person masks with optional ONNX high-res matting hook (BiRefNet/MODNet)."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
from mediapipe.python.solution_base import SolutionBase
from mediapipe.python.solutions import selfie_segmentation
from numpy.typing import NDArray

from portrait_craft.retouch.face import RGBImage
from portrait_craft.retouch.matting import OptionalOnnxMattingSegmenter
from portrait_craft.retouch.mediapipe_runtime import load_solution


class MediaPipeSubjectMasker:
    """Keep the bundled person-segmentation graph ready, delegating to ONNX matting when present."""

    def __init__(self, *, onnx_manifest: Path | None = None) -> None:
        self._graph: SolutionBase | None = None
        self._lock = threading.Lock()
        self._onnx_matting = OptionalOnnxMattingSegmenter(onnx_manifest)

    @property
    def backend_name(self) -> str:
        return "onnx-matting" if self._onnx_matting.available else "mediapipe-selfie-guided"

    def matte(self, image: RGBImage) -> NDArray[np.float32]:
        onnx_matte = self._onnx_matting.matte(image)
        if onnx_matte is not None:
            return onnx_matte
        height, width = image.shape[:2]
        scale = min(1.0, 768 / max(height, width))
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        thumbnail = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        with self._lock:
            if self._graph is None:
                self._graph = load_solution(
                    selfie_segmentation._BINARYPB_FILE_PATH,
                    side_inputs={"model_selection": 0},
                    outputs=["segmentation_mask"],
                )
            confidence = self._graph.process(thumbnail).segmentation_mask

        if confidence is None:
            return np.zeros((height, width), dtype=np.float32)

        alpha = np.clip((confidence - 0.14) / 0.61, 0.0, 1.0)
        guide = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        refined = cv2.ximgproc.guidedFilter(guide, alpha, 5, 0.002)
        return cv2.resize(np.clip(refined, 0.0, 1.0), (width, height), interpolation=cv2.INTER_LINEAR)

    def close(self) -> None:
        with self._lock:
            if self._graph is not None:
                self._graph.close()
                self._graph = None
